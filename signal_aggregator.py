"""
signal_aggregator.py
Combines CB composite, earnings sector signals, and Polymarket macro prior
into actionable portfolio signals per asset class.

Signal output schema is designed for direct consumption by a PM team:
  - Directional view per asset class
  - Confidence-adjusted conviction score
  - Key drivers with attribution weights
  - Suggested expression (instrument type)
"""

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

from central_bank_analyzer import CBSignal
from earnings_analyzer import EarningsSignal
from polymarket_client import MacroPrior


@dataclass
class AssetSignal:
    asset_class: str          # "rates", "fx", "equities", "credit", "commodities"
    direction: str            # "long", "short", "neutral"
    conviction: float         # 0-1
    signal_score: float       # -1 to +1, where +1 = max long
    drivers: list = field(default_factory=list)   # ranked list of (driver, attribution_weight)
    suggested_expression: str = ""
    risk_flags: list = field(default_factory=list)
    timeframe: str = "1-4 weeks"


@dataclass
class MacroRegime:
    """Classified macro regime based on all inputs."""
    label: str                  # e.g. "Risk-Off Pivot", "Goldilocks", "Stagflation Risk"
    description: str
    confidence: float
    cb_composite: float
    earnings_composite: float
    polymarket_risk_off: float


@dataclass
class PortfolioSignalOutput:
    generated_at: str
    macro_regime: MacroRegime
    asset_signals: list[AssetSignal]
    fx_matrix: dict            # CB-pair directional views
    sector_rotation: list      # ordered list from overweight to underweight
    key_risks: list            # top 3 tail risks to monitor
    polymarket_highlights: list  # notable prediction market reads
    data_quality: dict         # coverage and confidence metrics


class SignalAggregator:
    """
    Combines all three signal layers into a portfolio output.

    Weighting logic:
      CB signals: 45% — dominant driver for rates, FX
      Earnings signals: 35% — dominant driver for equities, credit
      Polymarket prior: 20% — acts as a reality check / Bayesian update
                              higher weight when CB/earnings conflict
    """

    CB_WEIGHT = 0.45
    EARN_WEIGHT = 0.35
    POLY_WEIGHT = 0.20

    def aggregate(
        self,
        cb_composite: dict,
        earnings_aggregate: dict,
        macro_prior: MacroPrior,
        cb_signals: list[CBSignal],
        earnings_signals: list[EarningsSignal],
    ) -> PortfolioSignalOutput:

        regime = self._classify_regime(cb_composite, earnings_aggregate, macro_prior)
        asset_signals = self._compute_asset_signals(cb_composite, earnings_aggregate, macro_prior, regime)
        fx_matrix = self._build_fx_matrix(cb_signals)
        sector_rotation = earnings_aggregate.get("rotation_ranking", [])
        key_risks = self._identify_key_risks(cb_composite, macro_prior, cb_signals, earnings_signals)
        poly_highlights = self._polymarket_highlights(macro_prior)
        data_quality = self._compute_data_quality(cb_signals, earnings_signals, macro_prior)

        return PortfolioSignalOutput(
            generated_at=datetime.utcnow().isoformat() + "Z",
            macro_regime=regime,
            asset_signals=asset_signals,
            fx_matrix=fx_matrix,
            sector_rotation=sector_rotation,
            key_risks=key_risks,
            polymarket_highlights=poly_highlights,
            data_quality=data_quality,
        )

    # ── Regime classification ──────────────────────────────────────────────────

    def _classify_regime(
        self,
        cb: dict,
        earn: dict,
        prior: MacroPrior,
    ) -> MacroRegime:
        cb_stance = cb.get("composite_stance", 0.0)   # -1 dovish to +1 hawkish
        cb_delta = cb.get("composite_delta", 0.0)

        by_sector = earn.get("by_sector", {})
        earn_composite = (
            sum(v["mean_sentiment"] for v in by_sector.values()) / len(by_sector)
            if by_sector else 0.0
        )

        risk_off = prior.risk_off_score

        # Regime decision tree
        if cb_delta < -0.15 and prior.fed_cut_3m > 0.6:
            label = "Dovish Pivot"
            desc = "CBs pivoting toward cuts; rates rally, equities supportive unless recession-driven"
            confidence = 0.75
        elif cb_stance > 0.3 and prior.inflation_resurgence > 0.5:
            label = "Stagflation Risk"
            desc = "Sticky inflation forcing CBs to maintain restriction; growth slowing — worst of both worlds"
            confidence = 0.65
        elif earn_composite > 0.2 and cb_stance < 0.1 and risk_off < 0.35:
            label = "Goldilocks"
            desc = "Earnings strong, CBs neutral/easing, macro fear low — risk-on environment"
            confidence = 0.70
        elif risk_off > 0.55:
            label = "Risk-Off"
            desc = "Prediction markets and CB signals both pricing significant macro deterioration"
            confidence = 0.72
        elif cb_stance > 0.2 and earn_composite > 0.1:
            label = "Late Cycle"
            desc = "CBs still restrictive but earnings holding up; watch for deterioration"
            confidence = 0.60
        elif earn_composite < -0.2 and risk_off > 0.40:
            label = "Earnings Downturn / Slowdown"
            desc = "Earnings deteriorating, macro risk elevated; defensive posture warranted"
            confidence = 0.68
        else:
            label = "Uncertain / Mixed"
            desc = "Signals are conflicting — reduce position sizing, await clarity"
            confidence = 0.40

        return MacroRegime(
            label=label,
            description=desc,
            confidence=confidence,
            cb_composite=round(cb_stance, 4),
            earnings_composite=round(earn_composite, 4),
            polymarket_risk_off=round(risk_off, 4),
        )

    # ── Asset signal computation ───────────────────────────────────────────────

    def _compute_asset_signals(
        self,
        cb: dict,
        earn: dict,
        prior: MacroPrior,
        regime: MacroRegime,
    ) -> list[AssetSignal]:
        signals = []
        cb_stance = cb.get("composite_stance", 0.0)
        cb_delta = cb.get("composite_delta", 0.0)

        by_sector = earn.get("by_sector", {})
        earn_composite = (
            sum(v["mean_sentiment"] for v in by_sector.values()) / len(by_sector)
            if by_sector else 0.0
        )

        # ── Rates ──
        # Dovish CB + Polymarket pricing cuts = long duration (rates fall, bond prices rise)
        rates_score = (
            -cb_stance * 0.55              # inverse: dovish = long bonds
            + (-cb_delta) * 0.25           # pivot = extra bull rates signal
            + (prior.fed_cut_3m - 0.5) * 0.20  # Polymarket cut probability
        )
        rates_score = max(-1.0, min(1.0, rates_score))
        signals.append(AssetSignal(
            asset_class="rates",
            direction="long" if rates_score > 0.1 else ("short" if rates_score < -0.1 else "neutral"),
            conviction=abs(rates_score),
            signal_score=round(rates_score, 4),
            drivers=[
                ("CB composite stance", 0.55),
                ("CB stance delta (pivot)", 0.25),
                ("Polymarket fed cut probability", 0.20),
            ],
            suggested_expression="2Y-10Y UST, Bund futures, rates OIS swaps",
            risk_flags=["Inflation resurgence" if prior.inflation_resurgence > 0.5 else None,
                        "CB dispersion high" if cb.get("cb_dispersion", 0) > 0.3 else None],
        ))

        # ── FX (USD direction) ──
        # Hawkish Fed + high rates = USD bull. Dovish pivot = USD bear.
        usd_score = (
            cb_stance * 0.50
            + (1 - prior.fed_cut_3m) * 0.30       # no cut = USD bullish
            + (prior.risk_off_score - 0.5) * 0.20  # risk-off = USD safe haven bid
        )
        usd_score = max(-1.0, min(1.0, usd_score))
        signals.append(AssetSignal(
            asset_class="fx_usd",
            direction="long" if usd_score > 0.1 else ("short" if usd_score < -0.1 else "neutral"),
            conviction=abs(usd_score),
            signal_score=round(usd_score, 4),
            drivers=[
                ("CB hawkishness (rate differential)", 0.50),
                ("Polymarket rate path", 0.30),
                ("Risk-off safe haven demand", 0.20),
            ],
            suggested_expression="DXY futures, EUR/USD, USD/JPY spot/forwards",
        ))

        # ── Equities ──
        # Earnings composite + not-too-hawkish CBs + low risk-off = equity long
        eq_score = (
            earn_composite * 0.50
            + (-cb_stance * 0.5) * 0.25    # dovish = equity supportive
            + (prior.soft_landing - 0.5) * 0.25
        )
        eq_score = max(-1.0, min(1.0, eq_score))
        signals.append(AssetSignal(
            asset_class="equities",
            direction="long" if eq_score > 0.1 else ("short" if eq_score < -0.1 else "neutral"),
            conviction=abs(eq_score),
            signal_score=round(eq_score, 4),
            drivers=[
                ("Earnings composite sentiment", 0.50),
                ("CB stance (liquidity)", 0.25),
                ("Polymarket soft landing probability", 0.25),
            ],
            suggested_expression="SPX/NDX futures, sector ETFs per rotation signal",
        ))

        # ── Credit ──
        # Spread direction: tight if growth strong, wide if recession/risk-off
        credit_score = (
            earn_composite * 0.45
            + (1 - prior.us_recession_12m - 0.5) * 0.35
            + (prior.soft_landing - 0.5) * 0.20
        )
        credit_score = max(-1.0, min(1.0, credit_score))
        signals.append(AssetSignal(
            asset_class="credit",
            direction="tight" if credit_score > 0.1 else ("wide" if credit_score < -0.1 else "neutral"),
            conviction=abs(credit_score),
            signal_score=round(credit_score, 4),
            drivers=[
                ("Earnings (issuer fundamentals)", 0.45),
                ("Recession probability", 0.35),
                ("Soft landing probability", 0.20),
            ],
            suggested_expression="IG/HY CDX, cash bond over/underweight vs index",
        ))

        # ── Commodities ──
        # Oil: geo risk + growth + supply signals
        commodity_score = (
            (prior.oil_spike - 0.5) * 0.40
            + (prior.geopolitical_risk - 0.5) * 0.30
            + earn_composite * 0.30    # growth = commodity demand
        )
        commodity_score = max(-1.0, min(1.0, commodity_score))
        signals.append(AssetSignal(
            asset_class="commodities",
            direction="long" if commodity_score > 0.1 else ("short" if commodity_score < -0.1 else "neutral"),
            conviction=abs(commodity_score),
            signal_score=round(commodity_score, 4),
            drivers=[
                ("Polymarket oil spike probability", 0.40),
                ("Geopolitical risk", 0.30),
                ("Earnings demand signal", 0.30),
            ],
            suggested_expression="CL1 futures, commodity basket, energy sector ETFs",
        ))

        # Clean up None flags
        for s in signals:
            s.risk_flags = [f for f in s.risk_flags if f]

        return signals

    # ── FX cross matrix ────────────────────────────────────────────────────────

    def _build_fx_matrix(self, cb_signals: list[CBSignal]) -> dict:
        """
        Build pairwise FX directional views from relative CB stance.
        Higher stance = more hawkish = currency bullish.
        Matrix: {CCY_A/CCY_B: {"direction": "long A" | "long B" | "neutral", "score": float}}
        """
        # Build stance lookup
        stance = {s.currency: s.stance_score for s in cb_signals}

        # Key pairs for portfolio team
        pairs = [
            ("USD", "EUR"), ("USD", "JPY"), ("EUR", "GBP"),
            ("USD", "AUD"), ("USD", "CAD"), ("EUR", "CHF"),
            ("USD", "CNY"), ("USD", "INR"),
        ]

        matrix = {}
        for a, b in pairs:
            score_a = stance.get(a, 0.0)
            score_b = stance.get(b, 0.0)
            diff = score_a - score_b  # positive = A hawkish vs B = long A
            pair_name = f"{a}/{b}"
            if abs(diff) < 0.05:
                direction = "neutral"
            elif diff > 0:
                direction = f"long {a}"
            else:
                direction = f"long {b}"
            matrix[pair_name] = {"direction": direction, "relative_hawkishness": round(diff, 4)}

        return matrix

    # ── Key risks ─────────────────────────────────────────────────────────────

    def _identify_key_risks(
        self,
        cb: dict,
        prior: MacroPrior,
        cb_signals: list[CBSignal],
        earnings_signals: list[EarningsSignal],
    ) -> list[str]:
        risks = []

        if prior.us_recession_12m > 0.45:
            risks.append(f"US recession probability elevated at {prior.us_recession_12m:.0%} (Polymarket)")

        if prior.inflation_resurgence > 0.50:
            risks.append(f"Inflation resurgence risk: {prior.inflation_resurgence:.0%} probability of CPI >3% (Polymarket)")

        if cb.get("cb_dispersion", 0) > 0.35:
            risks.append(f"High CB policy divergence (dispersion={cb['cb_dispersion']:.2f}): expect elevated FX vol")

        if cb.get("dissenting_banks"):
            risks.append(f"Internal dissent at: {', '.join(cb['dissenting_banks'])} — policy path uncertain")

        if prior.geopolitical_risk > 0.45:
            risks.append(f"Geopolitical tail risk elevated: {prior.geopolitical_risk:.0%} (Polymarket)")

        miss_companies = [s.ticker for s in earnings_signals if s.beat_miss == "miss"]
        if len(miss_companies) > len(earnings_signals) * 0.4:
            risks.append(f"Broad earnings misses ({len(miss_companies)}/{len(earnings_signals)} companies): downside to consensus estimates")

        return risks[:5]

    # ── Polymarket highlights ──────────────────────────────────────────────────

    def _polymarket_highlights(self, prior: MacroPrior) -> list[str]:
        highlights = []

        if prior.fed_cut_next_meeting > 0.65:
            highlights.append(f"Market pricing {prior.fed_cut_next_meeting:.0%} probability of Fed cut at next meeting — front-end rates rally bias")
        elif prior.fed_cut_next_meeting < 0.25:
            highlights.append(f"Only {prior.fed_cut_next_meeting:.0%} probability of Fed cut next meeting — front-end stay short")

        if prior.us_recession_12m > 0.40:
            highlights.append(f"12m recession odds at {prior.us_recession_12m:.0%} — defensives and duration preferred")

        if prior.boj_hike_next > 0.55:
            highlights.append(f"BOJ hike at {prior.boj_hike_next:.0%} — JPY appreciation risk; watch USD/JPY shorts and JGB shorts")

        if prior.oil_spike > 0.50:
            highlights.append(f"Oil >$100 at {prior.oil_spike:.0%} — energy sector overweight, inflation expectations hedge")

        if prior.soft_landing > 0.65:
            highlights.append(f"Soft landing consensus at {prior.soft_landing:.0%} — risk-on positioning has market backing")

        return highlights

    # ── Data quality ──────────────────────────────────────────────────────────

    def _compute_data_quality(
        self,
        cb_signals: list[CBSignal],
        earnings_signals: list[EarningsSignal],
        prior: MacroPrior,
    ) -> dict:
        cb_avg_conf = sum(s.confidence for s in cb_signals) / len(cb_signals) if cb_signals else 0
        earn_avg_conf = sum(s.confidence for s in earnings_signals) / len(earnings_signals) if earnings_signals else 0
        poly_signals_count = len(prior.raw_signals)

        return {
            "cb_banks_covered": len(cb_signals),
            "cb_avg_confidence": round(cb_avg_conf, 3),
            "earnings_companies_covered": len(earnings_signals),
            "earnings_avg_confidence": round(earn_avg_conf, 3),
            "polymarket_markets_used": poly_signals_count,
            "polymarket_avg_conviction": round(prior.avg_conviction, 3),
            "overall_signal_quality": round(
                0.40 * cb_avg_conf + 0.35 * earn_avg_conf + 0.25 * prior.avg_conviction, 3
            ),
        }

    def to_json(self, output: PortfolioSignalOutput) -> str:
        def _serialize(obj):
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            return str(obj)
        return json.dumps(asdict(output), indent=2, default=_serialize)
