"""
earnings_analyzer.py
Processes earnings call transcripts with separate treatment of:
  (a) management prepared remarks — controlled, often spun
  (b) analyst Q&A — unguarded, pushback is the real signal

Outputs sector-level sentiment vectors for rotation signals.
"""

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Optional
import anthropic

# Sector mapping (GICS level 1)
GICS_SECTORS = [
    "Energy", "Materials", "Industrials", "Consumer_Discretionary",
    "Consumer_Staples", "Health_Care", "Financials", "Information_Technology",
    "Communication_Services", "Utilities", "Real_Estate",
]

@dataclass
class EarningsSignal:
    ticker: str
    company: str
    sector: str
    report_date: str
    # Revenue/earnings surprise direction
    beat_miss: str = ""           # "beat", "miss", "in_line"
    # Forward guidance sentiment: -1 (negative) to +1 (positive)
    guidance_sentiment: float = 0.0
    # Management tone score
    mgmt_tone: float = 0.0
    # Analyst Q&A sentiment — harder to spin, more informative
    qa_sentiment: float = 0.0
    # Combined signal (weighted: 40% mgmt, 60% Q&A)
    composite_sentiment: float = 0.0
    # Demand commentary by geography
    geo_demand: dict = field(default_factory=dict)
    # Capex/hiring intent: -1 (cutting) to +1 (expanding)
    capex_signal: float = 0.0
    hiring_signal: float = 0.0
    # Key risk themes mentioned
    risk_themes: list = field(default_factory=list)
    # Key opportunity themes mentioned
    opportunity_themes: list = field(default_factory=list)
    # Macro commentary (what management says about the broader environment)
    macro_commentary: str = ""
    confidence: float = 0.0
    reasoning: str = ""


EARNINGS_PROMPT = """You are a senior equity analyst and macro strategist.

Analyse the following earnings call transcript. The transcript is labelled with sections — pay special attention to the ANALYST Q&A section, which is harder for management to spin.

COMPANY: {company} ({ticker})
SECTOR: {sector}
REPORT DATE: {date}

--- TRANSCRIPT ---
{text}
--- END TRANSCRIPT ---

Return a JSON object with exactly these fields:
{{
  "beat_miss": <"beat" | "miss" | "in_line" | "unknown">,
  "guidance_sentiment": <float -1.0 to 1.0, based on forward guidance language>,
  "mgmt_tone": <float -1.0 to 1.0, from prepared remarks only>,
  "qa_sentiment": <float -1.0 to 1.0, from analyst Q&A dynamics — note: if analysts are pushing back aggressively, lean negative>,
  "geo_demand": <dict mapping region to sentiment float, e.g. {{"US": 0.3, "China": -0.5, "Europe": 0.1}}>,
  "capex_signal": <float -1.0 to 1.0, where +1 = major expansion planned>,
  "hiring_signal": <float -1.0 to 1.0, where +1 = hiring surge, -1 = layoffs>,
  "risk_themes": <list of up to 5 short risk strings, e.g. ["margin_compression", "FX_headwinds", "inventory_buildup"]>,
  "opportunity_themes": <list of up to 5 short opportunity strings>,
  "macro_commentary": <string: what did management say explicitly about the macro environment? Quote key phrases paraphrased>,
  "key_analyst_concerns": <list of strings: what did analysts push back on most?>,
  "confidence": <float 0-1>,
  "reasoning": <string: 2-3 sentence summary of key signal and why>
}}

Return ONLY valid JSON. No preamble.
"""


class EarningsAnalyzer:
    def __init__(self, model: str = "claude-sonnet-4-20250514"):
        self.client = anthropic.Anthropic()
        self.model = model

    def _split_transcript(self, text: str) -> tuple[str, str]:
        """Heuristically split transcript into prepared remarks vs Q&A."""
        qa_markers = [
            "question-and-answer", "q&a session", "open the floor to questions",
            "operator:", "analyst:", "first question", "begin the q&a",
        ]
        lower = text.lower()
        split_idx = len(text)
        for marker in qa_markers:
            idx = lower.find(marker)
            if idx != -1 and idx < split_idx:
                split_idx = idx

        if split_idx < len(text) * 0.9:
            return text[:split_idx], text[split_idx:]
        return text, ""

    def analyze(
        self,
        ticker: str,
        company: str,
        sector: str,
        text: str,
        date: str = "unknown",
    ) -> EarningsSignal:
        prepared, qa = self._split_transcript(text)
        label = f"[PREPARED REMARKS]\n{prepared[:4000]}\n\n[ANALYST Q&A]\n{qa[:4000]}"

        prompt = EARNINGS_PROMPT.format(
            company=company,
            ticker=ticker,
            sector=sector,
            date=date,
            text=label,
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text.strip()
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        parsed = json.loads(raw)

        mgmt = float(parsed.get("mgmt_tone", 0.0))
        qa_s = float(parsed.get("qa_sentiment", 0.0))
        composite = 0.4 * mgmt + 0.6 * qa_s  # Q&A weighted higher

        return EarningsSignal(
            ticker=ticker,
            company=company,
            sector=sector,
            report_date=date,
            beat_miss=parsed.get("beat_miss", "unknown"),
            guidance_sentiment=float(parsed.get("guidance_sentiment", 0.0)),
            mgmt_tone=mgmt,
            qa_sentiment=qa_s,
            composite_sentiment=round(composite, 4),
            geo_demand=parsed.get("geo_demand", {}),
            capex_signal=float(parsed.get("capex_signal", 0.0)),
            hiring_signal=float(parsed.get("hiring_signal", 0.0)),
            risk_themes=parsed.get("risk_themes", []),
            opportunity_themes=parsed.get("opportunity_themes", []),
            macro_commentary=parsed.get("macro_commentary", ""),
            confidence=float(parsed.get("confidence", 0.5)),
            reasoning=parsed.get("reasoning", ""),
        )

    def analyze_batch(self, transcripts: list[dict]) -> list[EarningsSignal]:
        signals = []
        for t in transcripts:
            try:
                sig = self.analyze(
                    ticker=t["ticker"],
                    company=t["company"],
                    sector=t["sector"],
                    text=t["text"],
                    date=t.get("date", "unknown"),
                )
                signals.append(sig)
                print(f"  [EARN] {sig.ticker}: composite={sig.composite_sentiment:+.2f}  guidance={sig.guidance_sentiment:+.2f}  beat/miss={sig.beat_miss}")
            except Exception as e:
                print(f"  [EARN] ERROR on {t.get('ticker', '?')}: {e}")
        return signals

    def aggregate_by_sector(self, signals: list[EarningsSignal]) -> dict:
        """Equal-weight average of composite sentiment by GICS sector."""
        sector_map: dict[str, list[float]] = {}
        for s in signals:
            sector_map.setdefault(s.sector, []).append(s.composite_sentiment)

        sector_scores = {}
        for sector, scores in sector_map.items():
            sector_scores[sector] = {
                "mean_sentiment": round(sum(scores) / len(scores), 4),
                "n_companies": len(scores),
                "min": round(min(scores), 4),
                "max": round(max(scores), 4),
            }

        # Sector rotation signal: ranked from most positive to most negative
        ranked = sorted(sector_scores.items(), key=lambda x: x[1]["mean_sentiment"], reverse=True)
        return {
            "by_sector": sector_scores,
            "rotation_ranking": [s[0] for s in ranked],
            "top_sector": ranked[0][0] if ranked else None,
            "bottom_sector": ranked[-1][0] if ranked else None,
        }

    def aggregate_geo_demand(self, signals: list[EarningsSignal]) -> dict:
        """Cross-company geographic demand picture."""
        geo_map: dict[str, list[float]] = {}
        for s in signals:
            for region, score in s.geo_demand.items():
                geo_map.setdefault(region, []).append(score)

        return {
            region: round(sum(scores) / len(scores), 4)
            for region, scores in geo_map.items()
        }
