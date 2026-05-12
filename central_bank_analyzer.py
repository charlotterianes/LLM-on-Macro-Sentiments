"""
central_bank_analyzer.py
Processes central bank statements, press conferences, and minutes
for hawkish/dovish stance scoring and forward guidance delta.
"""

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Optional
import anthropic

# ── CB registry ───────────────────────────────────────────────────────────────
# GDP weights (IMF 2024 PPP shares, normalized to sum=1 across these 10)
CENTRAL_BANKS = {
    "FED":   {"name": "Federal Reserve",            "currency": "USD", "gdp_weight": 0.260},
    "ECB":   {"name": "European Central Bank",      "currency": "EUR", "gdp_weight": 0.190},
    "PBOC":  {"name": "People's Bank of China",     "currency": "CNY", "gdp_weight": 0.210},
    "BOJ":   {"name": "Bank of Japan",              "currency": "JPY", "gdp_weight": 0.075},
    "BOE":   {"name": "Bank of England",            "currency": "GBP", "gdp_weight": 0.060},
    "RBA":   {"name": "Reserve Bank of Australia",  "currency": "AUD", "gdp_weight": 0.040},
    "BOC":   {"name": "Bank of Canada",             "currency": "CAD", "gdp_weight": 0.045},
    "SNB":   {"name": "Swiss National Bank",        "currency": "CHF", "gdp_weight": 0.015},
    "RBI":   {"name": "Reserve Bank of India",      "currency": "INR", "gdp_weight": 0.085},
    "RBNZ":  {"name": "Reserve Bank of New Zealand","currency": "NZD", "gdp_weight": 0.020},
}

@dataclass
class CBSignal:
    bank_code: str
    bank_name: str
    currency: str
    gdp_weight: float
    # Core stance: -1.0 (very dovish) to +1.0 (very hawkish)
    stance_score: float = 0.0
    # Delta vs prior meeting: negative = more dovish pivot, positive = more hawkish
    stance_delta: float = 0.0
    # Identified key themes
    key_themes: list = field(default_factory=list)
    # Specific rate guidance
    rate_guidance: str = ""
    # Dissent signals (e.g. split vote)
    dissent_flag: bool = False
    # Uncertainty level 0-1
    uncertainty_score: float = 0.0
    # Raw LLM reasoning
    reasoning: str = ""
    confidence: float = 0.0


CB_ANALYSIS_PROMPT = """You are a senior fixed income macro analyst specialising in central bank communication analysis.

Analyse the following central bank communication carefully. Extract structured signals for a quantitative portfolio management system.

CENTRAL BANK: {bank_name} ({bank_code})
DOCUMENT TYPE: {doc_type}
DATE: {date}

--- DOCUMENT ---
{text}
--- END DOCUMENT ---

PRIOR MEETING STANCE (for delta calculation): {prior_stance}

Return a JSON object with exactly these fields:
{{
  "stance_score": <float -1.0 to 1.0, where -1=very dovish, 0=neutral, 1=very hawkish>,
  "stance_delta": <float, change vs prior meeting stance_score>,
  "rate_guidance": <string: "hike", "hold", "cut", "data_dependent", "easing_bias", "tightening_bias">,
  "key_themes": <list of up to 5 short theme strings, e.g. ["inflation_above_target", "labour_market_tight", "housing_weakness"]>,
  "dissent_flag": <bool: true if split vote or dissenting views mentioned>,
  "uncertainty_score": <float 0-1, how hedged/uncertain the language is>,
  "notable_phrase_shifts": <list of strings: specific language that changed vs typical, e.g. ["dropped 'restrictive' descriptor", "added 'gradual' qualifier"]>,
  "asset_class_implications": {{
    "rates": <string: brief implication for rates markets>,
    "fx": <string: brief implication for the currency>,
    "equities": <string: brief implication for domestic equities>
  }},
  "confidence": <float 0-1, your confidence in this analysis given document quality>,
  "reasoning": <string: 2-3 sentence summary of key reasoning>
}}

Return ONLY valid JSON. No preamble.
"""


class CentralBankAnalyzer:
    def __init__(self, model: str = "claude-sonnet-4-20250514"):
        self.client = anthropic.Anthropic()
        self.model = model

    def analyze(
        self,
        bank_code: str,
        text: str,
        doc_type: str = "statement",
        date: str = "unknown",
        prior_stance: Optional[float] = None,
    ) -> CBSignal:
        """Run LLM analysis on a CB document and return a structured CBSignal."""
        if bank_code not in CENTRAL_BANKS:
            raise ValueError(f"Unknown bank code: {bank_code}. Valid: {list(CENTRAL_BANKS.keys())}")

        meta = CENTRAL_BANKS[bank_code]
        prior_str = f"{prior_stance:.2f}" if prior_stance is not None else "unknown (first observation)"

        prompt = CB_ANALYSIS_PROMPT.format(
            bank_name=meta["name"],
            bank_code=bank_code,
            doc_type=doc_type,
            date=date,
            text=text[:8000],  # token budget guard
            prior_stance=prior_str,
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text.strip()
        # Strip markdown fences if present
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        parsed = json.loads(raw)

        return CBSignal(
            bank_code=bank_code,
            bank_name=meta["name"],
            currency=meta["currency"],
            gdp_weight=meta["gdp_weight"],
            stance_score=float(parsed.get("stance_score", 0.0)),
            stance_delta=float(parsed.get("stance_delta", 0.0)),
            key_themes=parsed.get("key_themes", []),
            rate_guidance=parsed.get("rate_guidance", ""),
            dissent_flag=bool(parsed.get("dissent_flag", False)),
            uncertainty_score=float(parsed.get("uncertainty_score", 0.5)),
            reasoning=parsed.get("reasoning", ""),
            confidence=float(parsed.get("confidence", 0.5)),
        )

    def analyze_batch(self, documents: list[dict]) -> list[CBSignal]:
        """
        documents: list of dicts with keys:
          bank_code, text, doc_type (optional), date (optional), prior_stance (optional)
        """
        signals = []
        for doc in documents:
            try:
                sig = self.analyze(
                    bank_code=doc["bank_code"],
                    text=doc["text"],
                    doc_type=doc.get("doc_type", "statement"),
                    date=doc.get("date", "unknown"),
                    prior_stance=doc.get("prior_stance"),
                )
                signals.append(sig)
                print(f"  [CB] {doc['bank_code']}: stance={sig.stance_score:+.2f}  guidance={sig.rate_guidance}")
            except Exception as e:
                print(f"  [CB] ERROR on {doc.get('bank_code', '?')}: {e}")
        return signals

    def compute_composite(self, signals: list[CBSignal]) -> dict:
        """
        GDP-weighted composite stance across all CBs.
        Also computes dispersion (disagreement across CBs) as a risk signal.
        """
        if not signals:
            return {}

        total_weight = sum(s.gdp_weight for s in signals)
        weighted_stance = sum(s.stance_score * s.gdp_weight for s in signals) / total_weight
        weighted_delta = sum(s.stance_delta * s.gdp_weight for s in signals) / total_weight

        # Dispersion: std dev of stance scores (unweighted for simplicity)
        scores = [s.stance_score for s in signals]
        mean = sum(scores) / len(scores)
        dispersion = (sum((x - mean) ** 2 for x in scores) / len(scores)) ** 0.5

        # Count guidance types
        guidance_counts = {}
        for s in signals:
            guidance_counts[s.rate_guidance] = guidance_counts.get(s.rate_guidance, 0) + 1

        dissenters = [s.bank_code for s in signals if s.dissent_flag]

        return {
            "composite_stance": round(weighted_stance, 4),
            "composite_delta": round(weighted_delta, 4),
            "cb_dispersion": round(dispersion, 4),
            "dominant_guidance": max(guidance_counts, key=guidance_counts.get) if guidance_counts else "unknown",
            "guidance_breakdown": guidance_counts,
            "dissenting_banks": dissenters,
            "per_bank": {s.bank_code: asdict(s) for s in signals},
        }
