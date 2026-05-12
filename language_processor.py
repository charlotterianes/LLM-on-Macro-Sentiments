"""
language_processor.py
Handles multilingual central bank and government communications.

Design principle: Claude natively reads Chinese, German, Japanese, French etc.
We do NOT use external translation APIs. Instead, we prompt the LLM directly
in the source language and ask it to analyse AND summarise in English.
This preserves nuance that translation often destroys — especially in Chinese
PBOC statements where word choice (eg 精准 vs 灵活) signals very different stances.

Supported languages: zh, de, ja, fr, ko, es, pt, it, nl, ar, hi, en
"""

import json
import re
from dataclasses import dataclass
import anthropic
from config import LLM_MODEL, CB_PRIMARY_LANGUAGES, SUPPORTED_LANGUAGES


@dataclass
class LanguageDetectionResult:
    detected_language: str          # ISO 639-1 code
    detected_language_name: str
    confidence: float
    is_supported: bool


LANGUAGE_DETECTION_PROMPT = """Detect the language of the following text.
Return ONLY a JSON object with fields:
{
  "language_code": "<ISO 639-1 code, e.g. 'zh', 'de', 'ja', 'en'>",
  "language_name": "<English name of language>",
  "confidence": <float 0-1>
}

Text:
---
{text}
---

Return ONLY valid JSON."""


MULTILINGUAL_CB_PROMPT = """You are a senior central bank analyst with fluency in {language_name}.

Read the following {bank_name} document written in {language_name}.
Analyse it directly in {language_name} — do NOT translate first, read it as a native speaker would.
Then provide your analysis in English.

Key instruction: In {language_name} CB communications, specific word choices carry outsized meaning.
For example:
{language_specific_guidance}

DOCUMENT ({language_name}):
---
{text}
---

PRIOR STANCE SCORE: {prior_stance} (for delta calculation)

Return a JSON object with:
{{
  "original_language": "{language_code}",
  "key_original_phrases": [
    {{"phrase": "<exact phrase in {language_name}>", "significance": "<why this matters in English>"}}
  ],
  "stance_score": <float -1.0 to 1.0>,
  "stance_delta": <float vs prior>,
  "rate_guidance": <"hike"|"hold"|"cut"|"data_dependent"|"easing_bias"|"tightening_bias">,
  "key_themes": <list of up to 5 English strings>,
  "dissent_flag": <bool>,
  "uncertainty_score": <float 0-1>,
  "language_nuance_notes": "<string: anything lost in translation that matters for markets>",
  "asset_class_implications": {{
    "rates": "<string>",
    "fx": "<string>",
    "equities": "<string>"
  }},
  "confidence": <float 0-1>,
  "reasoning": "<2-3 sentence English summary>"
}}

Return ONLY valid JSON."""


# Language-specific guidance for prompt injection
LANGUAGE_GUIDANCE = {
    "zh": """
- 精准 (precise) vs 灵活 (flexible) in PBOC statements: 灵活 signals more accommodation
- 稳健 (prudent) is the standard PBOC descriptor; its removal is hawkish
- 定向 (targeted) = selective easing, not broad stimulus
- 跨周期调节 (cross-cyclical adjustment) = measured, patient approach
- 加大力度 (increase intensity) = explicit easing signal
- When PBOC says 合理充裕 (reasonably ample) vs just 充裕 (ample), the qualifier matters
- Watch for mentions of 房地产 (real estate) — defensive vs supportive language
- 汇率 (exchange rate) language: 在合理均衡水平上保持基本稳定 = managed stability, not free float
""",
    "de": """
- Bundesbank communications: watch for 'angemessen' (appropriate) vs 'restriktiv' (restrictive)
- ECB German press materials: 'datenabhängig' (data-dependent) is dovish hedge
- 'Preisstabilität' emphasis = hawkish prioritisation of inflation mandate
- 'Transmission' of monetary policy language signals effectiveness concerns
- 'Risiken' (risks) direction matters: 'aufwärtsrisiken' (upside risks to inflation) = hawkish
- Schnabel/Lagarde speeches in German often have subtle differences vs English versions
""",
    "ja": """
- BOJ: 'ゆるやかに回復' (moderate recovery) is the standard; upgrading to '堅調' (firm) is hawkish
- '物価安定の目標' (price stability target) language: how close they say they are matters
- '賃金と物価の好循環' (virtuous cycle of wages and prices) = their justification for normalisation
- '粘着的' (sticky) inflation language is increasingly hawkish for BOJ
- '慎重に' (carefully/cautiously) = going slow; absence signals faster normalisation
- YCC (イールドカーブ・コントロール) references: any flexibility language is market-moving
- 'ファンダメンタルズ' (fundamentals) — BOJ uses this to justify holding despite yen weakness
""",
    "fr": """
- ECB French materials: 'suffisamment restrictif' = data from Lagarde's framework
- 'Graduellement' vs 'progressivement' — subtle pace signal differences
- Villeroy de Galhau speeches often preview ECB consensus in French first
""",
    "ko": """
- BOK: '기준금리' (base rate) direction language
- '물가안정목표' (inflation target) proximity language
- '가계부채' (household debt) — when emphasised, signals rate cut hesitance
""",
    "en": "Standard English CB analysis — focus on forward guidance language, balance of risks framing, and any changes from previous statements.",
}


class LanguageProcessor:
    def __init__(self):
        self.client = anthropic.Anthropic()
        self.model = LLM_MODEL

    def detect_language(self, text: str) -> LanguageDetectionResult:
        """Detect the language of input text using LLM."""
        prompt = LANGUAGE_DETECTION_PROMPT.format(text=text[:500])

        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=150,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text.strip()
            raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
            parsed = json.loads(raw)

            lang_code = parsed.get("language_code", "en")
            return LanguageDetectionResult(
                detected_language=lang_code,
                detected_language_name=parsed.get("language_name", "Unknown"),
                confidence=float(parsed.get("confidence", 0.5)),
                is_supported=lang_code in SUPPORTED_LANGUAGES,
            )
        except Exception as e:
            print(f"  [LANG] Detection failed: {e}. Defaulting to English.")
            return LanguageDetectionResult("en", "English", 0.5, True)

    def analyze_multilingual(
        self,
        text: str,
        bank_code: str,
        bank_name: str,
        prior_stance: float = 0.0,
        language_override: str = None,
    ) -> dict:
        """
        Analyse a CB document in its original language.
        Returns the same schema as central_bank_analyzer.py for drop-in compatibility.
        """
        # Detect language (or use override)
        if language_override:
            lang_code = language_override
            lang_name = SUPPORTED_LANGUAGES.get(lang_code, language_override)
        else:
            detection = self.detect_language(text)
            lang_code = detection.detected_language
            lang_name = detection.detected_language_name
            print(f"  [LANG] Detected: {lang_name} ({lang_code}, conf={detection.confidence:.0%})")

        if lang_code == "en":
            return None  # Signal to caller: use standard CB analyzer

        guidance = LANGUAGE_GUIDANCE.get(lang_code, LANGUAGE_GUIDANCE["en"])

        prompt = MULTILINGUAL_CB_PROMPT.format(
            language_name=lang_name,
            language_code=lang_code,
            bank_name=bank_name,
            text=text[:7000],
            prior_stance=f"{prior_stance:+.2f}",
            language_specific_guidance=guidance,
        )

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1200,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        parsed = json.loads(raw)

        # Log key phrases for the PM team
        key_phrases = parsed.get("key_original_phrases", [])
        if key_phrases:
            print(f"  [LANG] Key {lang_name} phrases:")
            for kp in key_phrases[:3]:
                print(f"    '{kp['phrase']}' → {kp['significance']}")
        if parsed.get("language_nuance_notes"):
            print(f"  [LANG] Nuance: {parsed['language_nuance_notes'][:120]}")

        return parsed

    def process_multilingual_news(
        self,
        text: str,
        source_country: str,
        topic: str = "central bank / economic policy",
    ) -> dict:
        """
        Process non-English government/economic news for macro signal extraction.
        Used for: PBOC readouts, Bundesbank reports, MoF statements, etc.
        """
        detection = self.detect_language(text)
        lang_code = detection.detected_language
        lang_name = detection.detected_language_name

        prompt = f"""You are a macro analyst fluent in {lang_name}.

Read the following news/document in {lang_name} about {topic} from {source_country}.
Analyse it natively, then summarise in English for a portfolio management team.

TEXT ({lang_name}):
---
{text[:5000]}
---

Return JSON:
{{
  "language": "{lang_name}",
  "source_country": "{source_country}",
  "topic_summary": "<2-3 sentence English summary>",
  "macro_signal": <float -1.0 to 1.0, where +1 = very positive for risk assets>,
  "key_original_phrases": [
    {{"phrase": "<exact original>", "significance": "<English explanation>"}}
  ],
  "policy_implications": "<string: what does this mean for CB or fiscal policy?>",
  "asset_implications": {{
    "local_currency": "<direction and why>",
    "local_equities": "<direction and why>",
    "local_rates": "<direction and why>"
  }},
  "confidence": <float 0-1>,
  "nuance_notes": "<anything culturally/linguistically specific that a non-native reader would miss>"
}}

Return ONLY valid JSON."""

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)
