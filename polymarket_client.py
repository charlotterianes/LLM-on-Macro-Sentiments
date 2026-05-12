"""
polymarket_client.py
Pulls prediction market data from Polymarket's public API.
Converts market probabilities into Bayesian macro priors that
weight and modulate the CB and earnings signals.

Key insight: Polymarket prices aggregate dispersed information from
market participants with real money at stake — they are NOT sentiment,
they are calibrated probability estimates. Treat them as such.

API: Polymarket CLOB API (public, no auth required for reads)
Docs: https://docs.polymarket.com
"""

import json
import urllib.request
import urllib.parse
from dataclasses import dataclass, field
from typing import Optional


# ── Macro market taxonomy ──────────────────────────────────────────────────────
# These are slug patterns we search for. Polymarket slugs change; we fuzzy-match.
MACRO_MARKET_KEYWORDS = {
    # Rate decisions
    "fed_cut_q1":      ["fed", "rate cut", "march", "january"],
    "fed_cut_q2":      ["fed", "rate cut", "june", "may"],
    "fed_cut_q3":      ["fed", "rate cut", "september", "july"],
    "fed_cut_q4":      ["fed", "rate cut", "december", "november"],
    "ecb_cut":         ["ecb", "rate cut", "european central bank"],
    "boe_cut":         ["boe", "bank of england", "rate cut"],
    "boj_hike":        ["boj", "bank of japan", "rate hike", "yield curve"],
    # Macro outcomes
    "us_recession":    ["us recession", "united states recession", "american recession"],
    "us_gdp_negative": ["us gdp", "negative gdp", "gdp contraction"],
    "inflation_above_3": ["cpi", "inflation", "above 3", "exceed 3"],
    "soft_landing":    ["soft landing", "no recession"],
    # Geopolitical / risk
    "china_taiwan":    ["taiwan", "china invasion", "strait"],
    "oil_above_100":   ["oil", "crude", "above $100", "above 100"],
    "gold_above_3000": ["gold", "above $3000", "above 3000"],
    # Elections / political
    "us_election":     ["us election", "presidential", "2024 election", "2026"],
}

POLYMARKET_API_BASE = "https://clob.polymarket.com"
GAMMA_API_BASE = "https://gamma-api.polymarket.com"


@dataclass
class PolymarketSignal:
    market_id: str
    question: str
    category: str          # our taxonomy key
    yes_probability: float  # 0-1
    no_probability: float
    volume_usd: float      # total traded volume (credibility weight)
    liquidity_usd: float
    end_date: Optional[str] = None
    # Derived: how much this deviates from 50/50 (signal strength)
    conviction: float = 0.0

    def __post_init__(self):
        self.conviction = abs(self.yes_probability - 0.5) * 2  # 0=coin flip, 1=certain


@dataclass
class MacroPrior:
    """
    Aggregated Bayesian priors from Polymarket for use in signal weighting.
    All values are probabilities (0-1) unless noted.
    """
    fed_cut_next_meeting: float = 0.5
    fed_cut_3m: float = 0.5
    fed_cut_6m: float = 0.5
    ecb_cut_next: float = 0.5
    boj_hike_next: float = 0.5
    us_recession_12m: float = 0.3
    inflation_resurgence: float = 0.3
    soft_landing: float = 0.5
    geopolitical_risk: float = 0.3
    oil_spike: float = 0.3
    # Composite: risk-off score (high = markets pricing bad macro)
    risk_off_score: float = 0.3
    # Weighted average conviction across all markets (data quality proxy)
    avg_conviction: float = 0.5
    raw_signals: list = field(default_factory=list)


class PolymarketClient:
    def __init__(self, timeout: int = 15):
        self.timeout = timeout

    def _get(self, url: str) -> dict:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "macro-signal-system/1.0", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def fetch_active_markets(self, limit: int = 200) -> list[dict]:
        """Fetch active markets from Gamma API (richer metadata than CLOB)."""
        url = f"{GAMMA_API_BASE}/markets?active=true&closed=false&limit={limit}"
        try:
            data = self._get(url)
            return data if isinstance(data, list) else data.get("markets", [])
        except Exception as e:
            print(f"  [POLY] fetch_active_markets error: {e}")
            return []

    def _categorize_market(self, question: str) -> Optional[str]:
        """Match a market question to our macro taxonomy."""
        q_lower = question.lower()
        for category, keywords in MACRO_MARKET_KEYWORDS.items():
            if sum(1 for kw in keywords if kw in q_lower) >= 2:
                return category
        return None

    def _parse_probability(self, market: dict) -> tuple[float, float]:
        """Extract yes/no probabilities from market data."""
        # Gamma API returns outcomePrices as JSON string or list
        outcomes = market.get("outcomePrices") or market.get("outcome_prices", "[]")
        if isinstance(outcomes, str):
            try:
                outcomes = json.loads(outcomes)
            except Exception:
                outcomes = []
        if isinstance(outcomes, list) and len(outcomes) >= 2:
            try:
                yes_p = float(outcomes[0])
                no_p = float(outcomes[1])
                # Normalise if they don't sum to 1 (market data sometimes raw)
                total = yes_p + no_p
                if total > 0:
                    return yes_p / total, no_p / total
            except Exception:
                pass
        # Fallback
        yes_price = float(market.get("bestAsk") or market.get("lastTradePrice") or 0.5)
        return yes_price, 1.0 - yes_price

    def fetch_macro_signals(self) -> list[PolymarketSignal]:
        """Fetch all active markets and filter to macro-relevant ones."""
        markets = self.fetch_active_markets(limit=300)
        signals = []

        for m in markets:
            question = m.get("question", "") or m.get("title", "")
            if not question:
                continue

            category = self._categorize_market(question)
            if not category:
                continue

            yes_p, no_p = self._parse_probability(m)

            volume = float(m.get("volume", 0) or m.get("volumeNum", 0) or 0)
            liquidity = float(m.get("liquidity", 0) or m.get("liquidityNum", 0) or 0)

            # Skip very illiquid markets (low credibility)
            if volume < 5_000:
                continue

            sig = PolymarketSignal(
                market_id=str(m.get("id", "")),
                question=question,
                category=category,
                yes_probability=round(yes_p, 4),
                no_probability=round(no_p, 4),
                volume_usd=round(volume, 2),
                liquidity_usd=round(liquidity, 2),
                end_date=m.get("endDate") or m.get("end_date_iso"),
            )
            signals.append(sig)
            print(f"  [POLY] {category}: YES={yes_p:.1%}  vol=${volume:,.0f}  '{question[:60]}'")

        return signals

    def build_macro_prior(self, signals: list[PolymarketSignal]) -> MacroPrior:
        """
        Aggregate Polymarket signals into a MacroPrior struct.
        Volume-weighted averaging when multiple markets map to same category.
        """
        prior = MacroPrior(raw_signals=[s.__dict__ for s in signals])

        def vol_weighted_avg(category_signals: list[PolymarketSignal]) -> float:
            if not category_signals:
                return 0.5
            total_vol = sum(s.volume_usd for s in category_signals)
            if total_vol == 0:
                return sum(s.yes_probability for s in category_signals) / len(category_signals)
            return sum(s.yes_probability * s.volume_usd for s in category_signals) / total_vol

        # Group by category
        by_cat: dict[str, list[PolymarketSignal]] = {}
        for s in signals:
            by_cat.setdefault(s.category, []).append(s)

        # Fed rate cuts: take the most-near-term available
        fed_cuts = [s for k in ["fed_cut_q1", "fed_cut_q2", "fed_cut_q3", "fed_cut_q4"]
                    for s in by_cat.get(k, [])]
        if fed_cuts:
            # Nearest = most liquid (shortest duration, tightest spread)
            nearest = max(fed_cuts[:1], key=lambda s: s.volume_usd, default=None)
            prior.fed_cut_next_meeting = nearest.yes_probability if nearest else 0.5
            # 3m and 6m: use first two quarters available
            quarters = [k for k in ["fed_cut_q1", "fed_cut_q2", "fed_cut_q3", "fed_cut_q4"]
                        if k in by_cat]
            if len(quarters) >= 1:
                prior.fed_cut_3m = vol_weighted_avg(by_cat[quarters[0]])
            if len(quarters) >= 2:
                prior.fed_cut_6m = vol_weighted_avg(by_cat[quarters[0]] + by_cat[quarters[1]])

        if "ecb_cut" in by_cat:
            prior.ecb_cut_next = vol_weighted_avg(by_cat["ecb_cut"])
        if "boj_hike" in by_cat:
            prior.boj_hike_next = vol_weighted_avg(by_cat["boj_hike"])
        if "us_recession" in by_cat:
            prior.us_recession_12m = vol_weighted_avg(by_cat["us_recession"])
        if "inflation_above_3" in by_cat:
            prior.inflation_resurgence = vol_weighted_avg(by_cat["inflation_above_3"])
        if "soft_landing" in by_cat:
            prior.soft_landing = vol_weighted_avg(by_cat["soft_landing"])
        if "oil_above_100" in by_cat:
            prior.oil_spike = vol_weighted_avg(by_cat["oil_above_100"])

        # Geopolitical risk: average of relevant geo markets
        geo_sigs = by_cat.get("china_taiwan", [])
        if geo_sigs:
            prior.geopolitical_risk = vol_weighted_avg(geo_sigs)

        # Composite risk-off score:
        # High recession prob + high inflation + high geo risk + low soft landing = risk-off
        prior.risk_off_score = round(
            0.40 * prior.us_recession_12m
            + 0.20 * prior.inflation_resurgence
            + 0.20 * prior.geopolitical_risk
            + 0.20 * (1.0 - prior.soft_landing),
            4
        )

        # Average conviction (data quality)
        if signals:
            prior.avg_conviction = round(
                sum(s.conviction for s in signals) / len(signals), 4
            )

        return prior
