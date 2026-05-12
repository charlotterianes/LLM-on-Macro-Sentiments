"""
sentiment_sources.py
Pluggable informal sentiment sources with variable weighting.

Sources:
  - Polymarket        (prediction market probabilities)
  - LinkedIn          (CIO/PM/CEO posts — manual paste or RapidAPI)
  - Twitter/X         (FinTwit macro accounts — requires paid API)
  - Reddit            (subreddits — free via PRAW)
  - Stocktwits        (retail ticker sentiment — contrarian signal)
  - NewsAPI           (aggregated financial headlines)

Toggle sources and adjust weights in config.py SENTIMENT_SOURCES.
"""

import json
import re
import urllib.request
import urllib.parse
from dataclasses import dataclass, field
from typing import Optional

import anthropic
from config import (
    API_KEYS, LLM_MODEL, SENTIMENT_SOURCES, REDDIT_SOURCES,
    LINKEDIN_NOTABLE_ACCOUNTS, TWITTER_MACRO_ACCOUNTS,
)


@dataclass
class SourceSentimentResult:
    source: str
    raw_weight: float         # configured weight before normalisation
    enabled: bool
    sentiment_score: float    # -1.0 to 1.0
    confidence: float         # 0-1
    signal_count: int         # how many items processed
    top_themes: list          # top themes extracted
    contrarian: bool = False  # if True, flip the sign before aggregating
    notes: str = ""


@dataclass
class InformalSentimentComposite:
    composite_score: float    # -1 to +1
    confidence: float
    source_breakdown: dict    # source → SourceSentimentResult
    top_themes: list
    contrarian_signals: list  # sources flipped as contrarian
    weight_map: dict          # actual weights used after normalisation


# ─────────────────────────────────────────────────────────────────────────────
# LLM SENTIMENT EXTRACTION (shared across sources)
# ─────────────────────────────────────────────────────────────────────────────

SENTIMENT_EXTRACTION_PROMPT = """You are a macro sentiment analyst.

Analyse the following {source_type} content for macro market sentiment.
Context: These are posts/articles from {source_description}.

CONTENT:
---
{content}
---

Extract the macro sentiment signal. Return JSON:
{{
  "sentiment_score": <float -1.0 to 1.0, where +1 = very bullish macro, -1 = very bearish>,
  "confidence": <float 0-1, based on how explicitly macro-relevant the content is>,
  "top_themes": <list of up to 5 short theme strings>,
  "asset_class_signals": {{
    "equities": <float -1 to 1 or null if not mentioned>,
    "rates": <float -1 to 1 or null>,
    "fx_usd": <float -1 to 1 or null>,
    "credit": <float -1 to 1 or null>,
    "commodities": <float -1 to 1 or null>
  }},
  "notable_quotes": <list of up to 3 paraphrased key statements>,
  "reasoning": "<2 sentence summary>"
}}

Return ONLY valid JSON."""


class SentimentExtractor:
    def __init__(self):
        self.client = anthropic.Anthropic()

    def extract(self, content: str, source_type: str, source_description: str) -> dict:
        if not content.strip():
            return {"sentiment_score": 0.0, "confidence": 0.0, "top_themes": [], "reasoning": "No content"}

        prompt = SENTIMENT_EXTRACTION_PROMPT.format(
            source_type=source_type,
            source_description=source_description,
            content=content[:6000],
        )
        resp = self.client.messages.create(
            model=LLM_MODEL,
            max_tokens=700,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE CONNECTORS
# ─────────────────────────────────────────────────────────────────────────────

class PolymarketSentimentSource:
    """Wraps polymarket_client output as a sentiment source."""

    def run(self, macro_prior) -> SourceSentimentResult:
        cfg = SENTIMENT_SOURCES["polymarket"]

        # Convert macro prior to sentiment score
        # Soft landing + low risk off = bullish; recession + high risk off = bearish
        score = (
            (macro_prior.soft_landing - 0.5) * 2 * 0.40
            + (1 - macro_prior.risk_off_score - 0.5) * 2 * 0.35
            + (macro_prior.fed_cut_3m - 0.5) * 2 * 0.25
        )
        score = max(-1.0, min(1.0, score))

        themes = []
        if macro_prior.us_recession_12m > 0.45:
            themes.append(f"recession_risk_{macro_prior.us_recession_12m:.0%}")
        if macro_prior.fed_cut_3m > 0.6:
            themes.append(f"fed_cut_likely_{macro_prior.fed_cut_3m:.0%}")
        if macro_prior.inflation_resurgence > 0.5:
            themes.append(f"inflation_resurgence_{macro_prior.inflation_resurgence:.0%}")
        if macro_prior.geopolitical_risk > 0.45:
            themes.append(f"geo_risk_{macro_prior.geopolitical_risk:.0%}")
        if macro_prior.boj_hike_next > 0.55:
            themes.append(f"boj_hike_{macro_prior.boj_hike_next:.0%}")

        return SourceSentimentResult(
            source="polymarket",
            raw_weight=cfg.weight,
            enabled=cfg.enabled,
            sentiment_score=round(score, 4),
            confidence=macro_prior.avg_conviction,
            signal_count=len(macro_prior.raw_signals),
            top_themes=themes,
            notes="Prediction market calibrated probabilities — highest credibility",
        )


class LinkedInSentimentSource:
    """
    LinkedIn sentiment from influential macro voices.

    IMPORTANT: LinkedIn prohibits automated scraping (ToS Section 8.2).
    Options:
      (a) Manual: paste posts as strings in manual_posts parameter
      (b) RapidAPI LinkedIn endpoints (~$10/mo): https://rapidapi.com/search/linkedin
      (c) Phantombuster (grey area automation — use at own risk)

    This class accepts manually curated post text. In production,
    wire up your chosen data source here.
    """

    def __init__(self, manual_posts: list[str] = None):
        self.manual_posts = manual_posts or []
        self.extractor = SentimentExtractor()

    def run(self) -> SourceSentimentResult:
        cfg = SENTIMENT_SOURCES["linkedin"]
        if not cfg.enabled:
            return SourceSentimentResult("linkedin", cfg.weight, False, 0.0, 0.0, 0, [])

        if not self.manual_posts:
            print("  [LINKEDIN] No posts provided. Pass manual_posts to LinkedInSentimentSource.")
            return SourceSentimentResult("linkedin", cfg.weight, True, 0.0, 0.1, 0, [],
                                          notes="No posts provided — add manual_posts or wire RapidAPI")

        combined = "\n\n---\n\n".join(self.manual_posts)
        account_names = [a["name"] for a in LINKEDIN_NOTABLE_ACCOUNTS[:5]]
        source_desc = f"LinkedIn posts from macro influencers: {', '.join(account_names)} and others"

        result = self.extractor.extract(combined, "LinkedIn posts", source_desc)
        print(f"  [LINKEDIN] score={result.get('sentiment_score', 0):+.3f}  conf={result.get('confidence', 0):.2f}  n={len(self.manual_posts)} posts")

        return SourceSentimentResult(
            source="linkedin",
            raw_weight=cfg.weight,
            enabled=True,
            sentiment_score=result.get("sentiment_score", 0.0),
            confidence=result.get("confidence", 0.5),
            signal_count=len(self.manual_posts),
            top_themes=result.get("top_themes", []),
            notes=result.get("reasoning", ""),
        )


class TwitterSentimentSource:
    """
    Twitter/X macro sentiment from followed accounts.
    Requires: Twitter API v2 Bearer Token ($100/mo Basic tier).
    Docs: https://developer.twitter.com/en/docs/twitter-api
    """

    def __init__(self):
        self.bearer_token = API_KEYS.get("TWITTER_BEARER_TOKEN", "")
        self.extractor = SentimentExtractor()

    def _search_tweets(self, query: str, max_results: int = 20) -> list[str]:
        if not self.bearer_token:
            return []

        encoded_query = urllib.parse.quote(query)
        url = f"https://api.twitter.com/2/tweets/search/recent?query={encoded_query}&max_results={max_results}&tweet.fields=text,author_id,created_at"

        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {self.bearer_token}",
            "User-Agent": "macro-signal-bot/1.0",
        })
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                return [t["text"] for t in data.get("data", [])]
        except Exception as e:
            print(f"  [TWITTER] API error: {e}")
            return []

    def run(self) -> SourceSentimentResult:
        cfg = SENTIMENT_SOURCES["twitter_x"]
        if not cfg.enabled:
            return SourceSentimentResult("twitter_x", cfg.weight, False, 0.0, 0.0, 0, [])

        if not self.bearer_token:
            print("  [TWITTER] No bearer token. Set TWITTER_BEARER_TOKEN env var.")
            return SourceSentimentResult("twitter_x", cfg.weight, True, 0.0, 0.0, 0, [],
                                          notes="Missing TWITTER_BEARER_TOKEN")

        # Build query from followed macro accounts
        account_query = " OR ".join(f"from:{acc.lstrip('@')}" for acc in TWITTER_MACRO_ACCOUNTS[:8])
        macro_query = f"({account_query}) (macro OR rates OR inflation OR Fed OR ECB OR recession) -is:retweet lang:en"

        tweets = self._search_tweets(macro_query, max_results=25)
        if not tweets:
            return SourceSentimentResult("twitter_x", cfg.weight, True, 0.0, 0.1, 0, [],
                                          notes="No tweets returned")

        combined = "\n".join(tweets)
        source_desc = f"Tweets from macro-focused accounts: {', '.join(TWITTER_MACRO_ACCOUNTS[:5])}"

        result = self.extractor.extract(combined, "tweets", source_desc)
        print(f"  [TWITTER] score={result.get('sentiment_score', 0):+.3f}  conf={result.get('confidence', 0):.2f}  n={len(tweets)} tweets")

        return SourceSentimentResult(
            source="twitter_x",
            raw_weight=cfg.weight,
            enabled=True,
            sentiment_score=result.get("sentiment_score", 0.0),
            confidence=result.get("confidence", 0.5),
            signal_count=len(tweets),
            top_themes=result.get("top_themes", []),
            notes=result.get("reasoning", ""),
        )


class RedditSentimentSource:
    """
    Reddit sentiment via PRAW (Python Reddit API Wrapper).
    Free. Requires: REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET.
    Docs: https://praw.readthedocs.io

    Subreddits are tiered by quality. WSB/Superstonk used as contrarian indicator.
    """

    def __init__(self):
        self.client_id     = API_KEYS.get("REDDIT_CLIENT_ID", "")
        self.client_secret = API_KEYS.get("REDDIT_CLIENT_SECRET", "")
        self.user_agent    = API_KEYS.get("REDDIT_USER_AGENT", "macro-signal-bot/1.0")
        self.extractor     = SentimentExtractor()

    def _fetch_posts(self, subreddits: list[str], limit: int = 15) -> list[str]:
        """Fetch top posts using Reddit JSON API (no PRAW dependency needed)."""
        posts = []
        for sub in subreddits[:3]:  # cap to avoid rate limits
            url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit}"
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode())
                    for item in data.get("data", {}).get("children", []):
                        post = item.get("data", {})
                        title = post.get("title", "")
                        selftext = post.get("selftext", "")[:300]
                        if title:
                            posts.append(f"{title}. {selftext}".strip())
            except Exception as e:
                print(f"  [REDDIT] Error on r/{sub}: {e}")
        return posts

    def run(self) -> SourceSentimentResult:
        cfg = SENTIMENT_SOURCES["reddit"]
        if not cfg.enabled:
            return SourceSentimentResult("reddit", cfg.weight, False, 0.0, 0.0, 0, [])

        all_results = []
        weighted_score = 0.0
        total_weight = 0.0

        for tier, tier_cfg in REDDIT_SOURCES.items():
            posts = self._fetch_posts(tier_cfg["subreddits"], limit=10)
            if not posts:
                continue

            combined = "\n".join(posts[:20])
            subs_str = ", ".join(f"r/{s}" for s in tier_cfg["subreddits"])
            result = self.extractor.extract(combined, "Reddit posts", f"Subreddits: {subs_str}")

            score = result.get("sentiment_score", 0.0)
            mult  = tier_cfg["weight_multiplier"]

            # Contrarian flip for WSB etc
            if tier_cfg.get("contrarian"):
                score = -score
                print(f"  [REDDIT] {tier}: raw={result.get('sentiment_score', 0):+.3f} → contrarian flip → {score:+.3f}")
            else:
                print(f"  [REDDIT] {tier}: score={score:+.3f}  n={len(posts)} posts")

            weighted_score += score * mult
            total_weight   += mult
            all_results.extend(result.get("top_themes", []))

        final_score = weighted_score / total_weight if total_weight > 0 else 0.0

        return SourceSentimentResult(
            source="reddit",
            raw_weight=cfg.weight,
            enabled=True,
            sentiment_score=round(final_score, 4),
            confidence=0.4,   # Reddit inherently noisy
            signal_count=len(all_results),
            top_themes=list(set(all_results))[:5],
            contrarian=False,  # already handled per-tier above
            notes="Tiered quality weighting; WSB treated as contrarian",
        )


class StocktwitsSentimentSource:
    """
    Stocktwits public API — retail trader ticker sentiment.
    No auth needed for public streams. Treat as contrarian signal.
    """

    MACRO_TICKERS = ["SPY", "QQQ", "GLD", "TLT", "USO", "DXY"]

    def run(self) -> SourceSentimentResult:
        cfg = SENTIMENT_SOURCES["stocktwits"]
        if not cfg.enabled:
            return SourceSentimentResult("stocktwits", cfg.weight, False, 0.0, 0.0, 0, [])

        bull_count = bear_count = total = 0

        for ticker in self.MACRO_TICKERS:
            url = f"https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"
            req = urllib.request.Request(url, headers={"User-Agent": "macro-signal-bot/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode())
                    for msg in data.get("messages", []):
                        sentiment = msg.get("entities", {}).get("sentiment", {})
                        if sentiment:
                            basic = sentiment.get("basic", "")
                            if basic == "Bullish":
                                bull_count += 1
                            elif basic == "Bearish":
                                bear_count += 1
                            total += 1
            except Exception as e:
                print(f"  [STOCKTWITS] Error on {ticker}: {e}")

        if total == 0:
            return SourceSentimentResult("stocktwits", cfg.weight, True, 0.0, 0.1, 0, [],
                                          notes="No sentiment data returned")

        # Raw retail sentiment
        raw_score = (bull_count - bear_count) / total if total > 0 else 0.0
        # Flip as contrarian (retail long = smart money short)
        contrarian_score = -raw_score

        print(f"  [STOCKTWITS] bull={bull_count} bear={bear_count} → raw={raw_score:+.2f} → contrarian={contrarian_score:+.2f}")

        return SourceSentimentResult(
            source="stocktwits",
            raw_weight=cfg.weight,
            enabled=True,
            sentiment_score=round(contrarian_score, 4),
            confidence=0.3,
            signal_count=total,
            top_themes=["retail_bullish" if raw_score > 0 else "retail_bearish"],
            contrarian=True,
            notes=f"Retail {bull_count}B/{bear_count}Be — flipped as contrarian",
        )


class NewsAPISentimentSource:
    """
    NewsAPI.org — aggregated financial headlines across 70,000+ sources.
    Free: 100 req/day. Paid: $449/mo production.
    """

    def __init__(self):
        self.api_key   = API_KEYS.get("NEWSAPI_KEY", "")
        self.extractor = SentimentExtractor()

    MACRO_QUERIES = [
        "Federal Reserve interest rates",
        "ECB monetary policy",
        "global recession risk",
        "inflation CPI data",
        "China economy PBOC",
    ]

    def _fetch_headlines(self, query: str, n: int = 10) -> list[str]:
        if not self.api_key:
            return []
        encoded = urllib.parse.quote(query)
        url = f"https://newsapi.org/v2/everything?q={encoded}&sortBy=publishedAt&pageSize={n}&language=en&apiKey={self.api_key}"
        req = urllib.request.Request(url, headers={"User-Agent": "macro-signal-bot/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                return [f"{a.get('title','')}. {(a.get('description') or '')[:150]}"
                        for a in data.get("articles", [])]
        except Exception as e:
            print(f"  [NEWSAPI] Error: {e}")
            return []

    def run(self) -> SourceSentimentResult:
        cfg = SENTIMENT_SOURCES["newsapi"]
        if not cfg.enabled:
            return SourceSentimentResult("newsapi", cfg.weight, False, 0.0, 0.0, 0, [])

        if not self.api_key:
            print("  [NEWSAPI] No API key. Set NEWSAPI_KEY env var.")
            return SourceSentimentResult("newsapi", cfg.weight, True, 0.0, 0.0, 0, [],
                                          notes="Missing NEWSAPI_KEY")

        all_headlines = []
        for query in self.MACRO_QUERIES[:3]:   # stay within free tier
            all_headlines.extend(self._fetch_headlines(query, n=8))

        if not all_headlines:
            return SourceSentimentResult("newsapi", cfg.weight, True, 0.0, 0.0, 0, [])

        combined = "\n".join(all_headlines[:40])
        result = self.extractor.extract(combined, "news headlines", "Aggregated financial news from major publications")
        print(f"  [NEWSAPI] score={result.get('sentiment_score', 0):+.3f}  n={len(all_headlines)} headlines")

        return SourceSentimentResult(
            source="newsapi",
            raw_weight=cfg.weight,
            enabled=True,
            sentiment_score=result.get("sentiment_score", 0.0),
            confidence=result.get("confidence", 0.5),
            signal_count=len(all_headlines),
            top_themes=result.get("top_themes", []),
            notes=result.get("reasoning", ""),
        )


# ─────────────────────────────────────────────────────────────────────────────
# COMPOSITE AGGREGATOR
# ─────────────────────────────────────────────────────────────────────────────

class InformalSentimentAggregator:
    """
    Runs all enabled sources and produces a weighted composite.
    Weights are normalised across enabled sources only.
    """

    def aggregate(
        self,
        macro_prior,
        manual_linkedin_posts: list[str] = None,
    ) -> InformalSentimentComposite:

        results: dict[str, SourceSentimentResult] = {}

        # Run each source
        results["polymarket"] = PolymarketSentimentSource().run(macro_prior)
        results["linkedin"]   = LinkedInSentimentSource(manual_linkedin_posts or []).run()
        results["twitter_x"]  = TwitterSentimentSource().run()
        results["reddit"]     = RedditSentimentSource().run()
        results["stocktwits"] = StocktwitsSentimentSource().run()
        results["newsapi"]    = NewsAPISentimentSource().run()

        # Normalise weights across enabled sources
        enabled = {k: v for k, v in results.items() if v.enabled}
        total_weight = sum(v.raw_weight for v in enabled.values())

        if total_weight == 0:
            return InformalSentimentComposite(0.0, 0.0, results, [], [], {})

        # Confidence-weighted composite
        composite = 0.0
        weight_map = {}
        for k, v in enabled.items():
            norm_w = v.raw_weight / total_weight
            # Further weight by confidence
            effective_w = norm_w * v.confidence
            composite  += v.sentiment_score * effective_w
            weight_map[k] = round(norm_w, 4)

        # Re-normalise for confidence weighting
        total_eff = sum(
            (v.raw_weight / total_weight) * v.confidence
            for v in enabled.values()
        )
        composite = composite / total_eff if total_eff > 0 else 0.0
        composite = round(max(-1.0, min(1.0, composite)), 4)

        avg_conf = sum(v.confidence for v in enabled.values()) / len(enabled) if enabled else 0.0

        all_themes = []
        for v in enabled.values():
            all_themes.extend(v.top_themes)
        # Deduplicate and take top 8
        seen = set()
        unique_themes = [t for t in all_themes if not (t in seen or seen.add(t))][:8]

        contrarian = [k for k, v in enabled.items() if v.contrarian]

        print(f"\n  [INFORMAL COMPOSITE] score={composite:+.4f}  confidence={avg_conf:.2f}  sources={list(enabled.keys())}")

        return InformalSentimentComposite(
            composite_score=composite,
            confidence=round(avg_conf, 3),
            source_breakdown=results,
            top_themes=unique_themes,
            contrarian_signals=contrarian,
            weight_map=weight_map,
        )
