"""
config.py
Single source of truth for all API keys, data source toggles,
and signal weighting parameters.

TO CONFIGURE: set environment variables, or edit the DEFAULTS below.
See README.md for where each API key comes from.
"""

import os
from dataclasses import dataclass, field


# ═══════════════════════════════════════════════════════════════════════════════
# API KEYS
# Set these as environment variables (recommended) or edit defaults here.
# ═══════════════════════════════════════════════════════════════════════════════

API_KEYS = {
    # ── Core LLM ──────────────────────────────────────────────────────────────
    # Source: https://console.anthropic.com → API Keys
    "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY", ""),

    # ── Market Data ───────────────────────────────────────────────────────────
    # Bloomberg Terminal API (requires active Terminal licence + local install)
    # Source: Contact Bloomberg sales → request BLPAPI access
    "BLOOMBERG_API_KEY": os.getenv("BLOOMBERG_API_KEY", ""),

    # Refinitiv/LSEG Workspace (formerly Eikon)
    # Source: https://developers.lseg.com → create app → copy App Key
    "REFINITIV_APP_KEY": os.getenv("REFINITIV_APP_KEY", ""),

    # ── News & Informal Sentiment ─────────────────────────────────────────────
    # Reddit API — free tier sufficient
    # Source: https://www.reddit.com/prefs/apps → "create another app" (script type)
    "REDDIT_CLIENT_ID":     os.getenv("REDDIT_CLIENT_ID", ""),
    "REDDIT_CLIENT_SECRET": os.getenv("REDDIT_CLIENT_SECRET", ""),
    "REDDIT_USER_AGENT":    os.getenv("REDDIT_USER_AGENT", "macro-signal-bot/1.0"),

    # Twitter/X API v2 — Basic tier ($100/mo) needed for search
    # Source: https://developer.twitter.com → Projects & Apps → Keys and Tokens
    "TWITTER_BEARER_TOKEN": os.getenv("TWITTER_BEARER_TOKEN", ""),

    # NewsAPI — free tier: 100 req/day, paid: unlimited
    # Source: https://newsapi.org → Register → copy API key
    "NEWSAPI_KEY": os.getenv("NEWSAPI_KEY", ""),

    # FRED (Federal Reserve Economic Data) — free, no quota
    # Source: https://fred.stlouisfed.org/docs/api/api_key.html → register free
    "FRED_API_KEY": os.getenv("FRED_API_KEY", ""),

    # Alpha Vantage — free: 25 req/day, premium: unlimited
    # Source: https://www.alphavantage.co/support/#api-key → free registration
    "ALPHA_VANTAGE_KEY": os.getenv("ALPHA_VANTAGE_KEY", ""),

    # Stocktwits — free public API, no key needed for public streams
    # Premium API: https://api.stocktwits.com → contact for access
    "STOCKTWITS_API_KEY": os.getenv("STOCKTWITS_API_KEY", ""),

    # Unusual Whales (options flow) — paid, ~$50/mo
    # Source: https://unusualwhales.com/api → subscribe → copy token
    "UNUSUAL_WHALES_TOKEN": os.getenv("UNUSUAL_WHALES_TOKEN", ""),
}

LLM_MODEL = "claude-sonnet-4-20250514"


# ═══════════════════════════════════════════════════════════════════════════════
# SENTIMENT SOURCE TOGGLES
# Set enabled=True/False to activate/deactivate each source.
# Weights must be manually balanced — they are relative, not auto-normalised.
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SourceConfig:
    enabled: bool
    weight: float          # relative weight in informal sentiment composite
    description: str


SENTIMENT_SOURCES: dict[str, SourceConfig] = {
    # ── Primary structured sources (always on, not toggled here) ──
    # central_bank:  45% of final signal (see SIGNAL_WEIGHTS below)
    # earnings:      35%
    # These are handled in main.py, not here.

    # ── Informal sentiment sources (toggled here) ──────────────────────────────
    "polymarket": SourceConfig(
        enabled=True,
        weight=0.35,
        description="Prediction market implied probabilities — highest credibility of informal sources",
    ),
    "linkedin": SourceConfig(
        enabled=False,       # NOTE: LinkedIn scraping violates ToS. Use manual paste or RapidAPI.
        weight=0.25,
        description="Posts from CIOs/PMs/CEOs of major asset managers and banks",
    ),
    "twitter_x": SourceConfig(
        enabled=False,       # Requires paid Twitter API ($100/mo Basic tier)
        weight=0.20,
        description="Macro commentary from followed accounts (FinTwit, economist handles)",
    ),
    "reddit": SourceConfig(
        enabled=False,       # Requires REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET
        weight=0.10,
        description="r/investing, r/wallstreetbets, r/economics, r/MacroEconomics — lower credibility",
    ),
    "stocktwits": SourceConfig(
        enabled=False,
        weight=0.05,
        description="Retail trader sentiment on specific tickers — contrarian signal",
    ),
    "newsapi": SourceConfig(
        enabled=False,       # Requires NEWSAPI_KEY
        weight=0.05,
        description="Aggregated financial news headlines across 70,000+ sources",
    ),
}

# ── Weight overrides (call set_sentiment_weight() at runtime) ─────────────────
def set_sentiment_weight(source: str, weight: float):
    """Adjust weight of a sentiment source at runtime."""
    if source not in SENTIMENT_SOURCES:
        raise ValueError(f"Unknown source: {source}. Valid: {list(SENTIMENT_SOURCES.keys())}")
    SENTIMENT_SOURCES[source].weight = weight
    print(f"  [CONFIG] {source} weight set to {weight:.2f}")

def toggle_source(source: str, enabled: bool):
    """Enable or disable a sentiment source at runtime."""
    if source not in SENTIMENT_SOURCES:
        raise ValueError(f"Unknown source: {source}")
    SENTIMENT_SOURCES[source].enabled = enabled
    print(f"  [CONFIG] {source} {'enabled' if enabled else 'disabled'}")


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL WEIGHTS
# How the three main signal layers combine into the final portfolio view.
# Must sum to 1.0.
# ═══════════════════════════════════════════════════════════════════════════════

SIGNAL_WEIGHTS = {
    "central_bank": 0.40,
    "earnings":     0.30,
    "informal_sentiment": 0.30,   # split across enabled sources per SENTIMENT_SOURCES weights
}

# Informal sentiment composite weight within the informal layer.
# Polymarket (most credible) anchors; others modulate.
INFORMAL_SENTIMENT_WEIGHTS = {
    "polymarket":  0.35,
    "linkedin":    0.25,
    "twitter_x":   0.20,
    "reddit":      0.10,
    "stocktwits":  0.05,
    "newsapi":     0.05,
}


# ═══════════════════════════════════════════════════════════════════════════════
# LANGUAGE SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════

# Languages we natively support (Claude handles these without external translation)
SUPPORTED_LANGUAGES = {
    "en": "English",
    "zh": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "de": "German",
    "ja": "Japanese",
    "fr": "French",
    "ko": "Korean",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "ar": "Arabic",
    "hi": "Hindi",
}

# Map each CB to its primary communication language(s)
CB_PRIMARY_LANGUAGES = {
    "FED":  ["en"],
    "ECB":  ["en", "de", "fr"],      # ECB communicates in EN but Bundesbank in DE
    "PBOC": ["zh"],
    "BOJ":  ["ja", "en"],
    "BOE":  ["en"],
    "RBA":  ["en"],
    "BOC":  ["en", "fr"],
    "SNB":  ["de", "fr", "it", "en"],
    "RBI":  ["en"],
    "RBNZ": ["en"],
}


# ═══════════════════════════════════════════════════════════════════════════════
# DATA SOURCE REGISTRY
# Maps each data type to its primary and fallback sources.
# Edit "active" to switch sources.
# ═══════════════════════════════════════════════════════════════════════════════

DATA_SOURCES = {
    "cb_statements": {
        "active": "scraper",    # options: "bloomberg", "refinitiv", "scraper"
        "bloomberg": {
            "requires": "BLOOMBERG_API_KEY",
            "service": "//blp/news",
            "notes": "Bloomberg Terminal must be running on the same machine",
        },
        "refinitiv": {
            "requires": "REFINITIV_APP_KEY",
            "sdk": "refinitiv-data",
            "notes": "pip install refinitiv-data; LSEG Workspace licence required",
        },
        "scraper": {
            "requires": None,
            "notes": "Free; scrapes CB websites directly; no real-time",
            "urls": {
                "FED":  "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
                "ECB":  "https://www.ecb.europa.eu/press/govcdec/mopo/html/index.en.html",
                "BOJ":  "https://www.boj.or.jp/en/mopo/mpmdeci/",
                "BOE":  "https://www.bankofengland.co.uk/monetary-policy-summary-and-minutes",
                "PBOC": "https://www.pbc.gov.cn/en/3688229/3688335/",
                "RBA":  "https://www.rba.gov.au/monetary-policy/rba-board-minutes/",
                "BOC":  "https://www.bankofcanada.ca/core-functions/monetary-policy/key-interest-rate/",
                "SNB":  "https://www.snb.ch/en/the-snb/mandates-goals/monetary-policy",
                "RBI":  "https://rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx",
                "RBNZ": "https://www.rbnz.govt.nz/monetary-policy/official-cash-rate-decisions",
            },
        },
    },
    "earnings_transcripts": {
        "active": "refinitiv",  # options: "refinitiv", "motley_fool", "seekingalpha", "manual"
        "refinitiv": {
            "requires": "REFINITIV_APP_KEY",
            "product": "StreetEvents",
            "notes": "Best quality; structured transcripts with speaker labels",
        },
        "seekingalpha": {
            "requires": None,
            "notes": "Free tier: limited; premium $239/yr; transcripts within hours of call",
            "url": "https://seekingalpha.com/earnings/earnings-call-transcripts",
        },
        "manual": {
            "requires": None,
            "notes": "Paste transcript text directly into SAMPLE_EARNINGS_TRANSCRIPTS in main.py",
        },
    },
    "macro_data": {
        "FRED": {
            "requires": "FRED_API_KEY",
            "url": "https://api.stlouisfed.org/fred/series/observations",
            "free": True,
            "series": {
                "CPI":           "CPIAUCSL",
                "Core_PCE":      "PCEPILFE",
                "Unemployment":  "UNRATE",
                "NFP":           "PAYEMS",     # Non-farm payrolls
                "GDP":           "GDP",
                "Fed_Funds":     "FEDFUNDS",
                "10Y_Treasury":  "DGS10",
                "2Y_Treasury":   "DGS2",
                "SOFR":          "SOFR",
                "VIX":           "VIXCLS",
                "DXY":           "DTWEXBGS",
                "Oil_WTI":       "DCOILWTICO",
            },
        },
        "BLS": {
            "requires": None,  # Free, no key needed
            "url": "https://api.bls.gov/publicAPI/v2/timeseries/data/",
            "free": True,
            "notes": "US Bureau of Labor Statistics — CPI, PPI, employment data",
            "series": {
                "CPI_All_Urban":  "CUUR0000SA0",
                "PPI_Final":      "WPSFD4",
                "Job_Openings":   "JTS000000000000000JOL",
            },
        },
        "IMF": {
            "requires": None,
            "url": "https://www.imf.org/external/datamapper/api/v1/",
            "free": True,
            "notes": "IMF Data Mapper — GDP growth, inflation, current account by country",
        },
        "WorldBank": {
            "requires": None,
            "url": "https://api.worldbank.org/v2/",
            "free": True,
            "notes": "World Bank Open Data — development indicators",
        },
    },
    "news": {
        "newsapi": {
            "requires": "NEWSAPI_KEY",
            "url": "https://newsapi.org/v2/everything",
            "free_tier": "100 requests/day",
            "paid": "$449/mo for production use",
        },
        "gnews": {
            "requires": "GNEWS_API_KEY",  # not in config above, add if needed
            "url": "https://gnews.io/api/v4/search",
            "free_tier": "100 requests/day",
            "notes": "Good for non-English news sources",
        },
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# REDDIT SUBREDDITS TO MONITOR
# ═══════════════════════════════════════════════════════════════════════════════

REDDIT_SOURCES = {
    "high_quality": {
        "subreddits": ["MacroEconomics", "investing", "SecurityAnalysis", "financialindependence"],
        "weight_multiplier": 1.5,
    },
    "medium_quality": {
        "subreddits": ["stocks", "StockMarket", "economics"],
        "weight_multiplier": 1.0,
    },
    "low_quality_contrarian": {
        "subreddits": ["wallstreetbets", "Superstonk"],
        "weight_multiplier": 0.3,   # treat as contrarian signal
        "contrarian": True,
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# LINKEDIN INFLUENTIAL ACCOUNTS
# LinkedIn scraping violates ToS. Options:
#   (a) Use RapidAPI LinkedIn endpoints (~$10/mo basic)
#   (b) Paste posts manually via the manual_linkedin_posts list in main.py
#   (c) Use Phantombuster (third-party automation, grey area legally)
# ═══════════════════════════════════════════════════════════════════════════════

LINKEDIN_NOTABLE_ACCOUNTS = [
    # Name, Title, Institution, Signal Weight
    {"name": "Ray Dalio",      "title": "Founder",   "firm": "Bridgewater",       "weight": 1.5},
    {"name": "Howard Marks",   "title": "Co-Founder","firm": "Oaktree Capital",   "weight": 1.5},
    {"name": "Mohamed El-Erian","title": "Advisor",  "firm": "Allianz",           "weight": 1.3},
    {"name": "Larry Fink",     "title": "CEO",       "firm": "BlackRock",         "weight": 1.4},
    {"name": "Jamie Dimon",    "title": "CEO",       "firm": "JPMorgan Chase",    "weight": 1.4},
    {"name": "David Tepper",   "title": "Founder",   "firm": "Appaloosa Mgmt",   "weight": 1.3},
    {"name": "Bill Ackman",    "title": "CEO",       "firm": "Pershing Square",   "weight": 1.2},
    {"name": "Scott Bessent",  "title": "Secretary", "firm": "US Treasury",       "weight": 1.5},
    {"name": "Cathie Wood",    "title": "CEO/CIO",   "firm": "ARK Invest",        "weight": 0.9},
    {"name": "Nouriel Roubini","title": "Economist", "firm": "Atlas Capital",     "weight": 1.1},
]

# ═══════════════════════════════════════════════════════════════════════════════
# TWITTER/X ACCOUNTS TO MONITOR
# ═══════════════════════════════════════════════════════════════════════════════

TWITTER_MACRO_ACCOUNTS = [
    "@RayDalio", "@howardmarksbook", "@LarryFink", "@elerian",
    "@Noahpinion", "@Frances_Coppola", "@TheStalwart",          # Bloomberg journalists
    "@zerohedge",                                                 # contrarian, lower weight
    "@federalreserve", "@ecb", "@bankofengland",                  # official handles
    "@NickTimiraos",   # WSJ Fed reporter — near-primary source on Fed
    "@greg_ip",        # WSJ chief economics commentator
    "@JustinWolfers",  # UMich economist
    "@elerianm",
]
