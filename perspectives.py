"""
perspectives.py
Decomposes the aggregated macro signal into 6 structured perspectives,
each with its own signal logic, expression suggestions, and risk flags.

Perspectives:
  1. Macro         — regime, growth/inflation quadrant, global risk appetite
  2. Rates         — front-end, long-end, curve, breakevens, international
  3. FX            — G10 pairs, EM, safe havens, carry
  4. Equities      — regional, sector rotation, style, thematic
  5. Credit        — IG, HY, EM sovereign, CDS
  6. Commodities   — energy, metals, agriculture
"""

from dataclasses import dataclass, field, asdict
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════════
# SHARED DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ViewItem:
    """A single directional view with conviction and expression."""
    instrument: str
    direction: str          # "long", "short", "overweight", "underweight", "neutral", "steepener", "flattener"
    signal_score: float     # -1 to +1
    conviction: float       # 0 to 1
    rationale: str
    suggested_expression: str
    timeframe: str = "2-6 weeks"
    risk_flags: list = field(default_factory=list)


@dataclass
class Perspective:
    name: str
    summary: str            # one-line takeaway
    overall_signal: float   # -1 to +1 composite for this perspective
    overall_conviction: float
    views: list[ViewItem]
    key_risks: list[str]
    data_inputs_used: list[str]   # which signal layers contributed


# ═══════════════════════════════════════════════════════════════════════════════
# PERSPECTIVE BUILDERS
# Each function takes the aggregated signals and returns a Perspective.
# ═══════════════════════════════════════════════════════════════════════════════

class PerspectiveEngine:

    def __init__(self, cb_composite: dict, earnings_agg: dict, macro_prior, informal_sentiment: dict):
        self.cb = cb_composite
        self.earn = earnings_agg
        self.prior = macro_prior
        self.informal = informal_sentiment

        # Convenience extractors
        self.cb_stance = cb_composite.get("composite_stance", 0.0)
        self.cb_delta  = cb_composite.get("composite_delta", 0.0)
        self.cb_disp   = cb_composite.get("cb_dispersion", 0.0)

        by_sector = earnings_agg.get("by_sector", {})
        self.earn_composite = (
            sum(v["mean_sentiment"] for v in by_sector.values()) / len(by_sector)
            if by_sector else 0.0
        )

        self.risk_off      = macro_prior.risk_off_score
        self.recession_p   = macro_prior.us_recession_12m
        self.fed_cut_3m    = macro_prior.fed_cut_3m
        self.soft_landing  = macro_prior.soft_landing
        self.inflation_r   = macro_prior.inflation_resurgence
        self.oil_spike     = macro_prior.oil_spike
        self.geo_risk      = macro_prior.geopolitical_risk
        self.boj_hike      = macro_prior.boj_hike_next
        self.ecb_cut       = macro_prior.ecb_cut_next

        # Informal composite
        self.informal_score = informal_sentiment.get("composite_score", 0.0)
        self.informal_conf  = informal_sentiment.get("confidence", 0.3)

    # ──────────────────────────────────────────────────────────────────────────
    # 1. MACRO PERSPECTIVE
    # ──────────────────────────────────────────────────────────────────────────

    def macro_perspective(self) -> Perspective:
        """
        Growth/inflation quadrant + global risk appetite.
        Quadrants:
          Goldilocks:    growth up, inflation down  → risk-on
          Overheating:   growth up, inflation up    → late cycle, mixed
          Stagflation:   growth down, inflation up  → worst case, defensive
          Deflation/Bust:growth down, inflation down→ max easing, duration long
        """
        # Proxy growth from earnings composite + soft landing prob
        growth_signal  = 0.6 * self.earn_composite + 0.4 * (self.soft_landing - 0.5) * 2
        # Proxy inflation from CB hawkishness + inflation resurgence
        inflation_signal = 0.5 * self.cb_stance + 0.5 * (self.inflation_r - 0.5) * 2

        growth_signal    = max(-1.0, min(1.0, growth_signal))
        inflation_signal = max(-1.0, min(1.0, inflation_signal))

        # Quadrant
        if growth_signal > 0.1 and inflation_signal < 0.1:
            quadrant = "Goldilocks"
            quadrant_signal = 0.6
            quadrant_summary = "Growth solid, inflation fading — risk-on; equities and credit over duration"
        elif growth_signal > 0.1 and inflation_signal > 0.1:
            quadrant = "Late Cycle / Overheating"
            quadrant_signal = 0.1
            quadrant_summary = "Growth ok but inflation sticky — value over growth, commodities hedge"
        elif growth_signal < -0.1 and inflation_signal > 0.1:
            quadrant = "Stagflation"
            quadrant_signal = -0.7
            quadrant_summary = "Worst macro environment — real assets, short duration, defensive equities"
        elif growth_signal < -0.1 and inflation_signal < -0.1:
            quadrant = "Deflationary Bust"
            quadrant_signal = -0.3
            quadrant_summary = "CB easing probable — long duration, gold, yen"
        else:
            quadrant = "Transition / Uncertain"
            quadrant_signal = 0.0
            quadrant_summary = "Mixed signals — reduce sizing, await catalyst"

        # Global risk appetite: blend Polymarket + informal sentiment
        risk_appetite = (
            0.5 * (1.0 - self.risk_off)
            + 0.3 * (self.soft_landing - 0.3)
            + 0.2 * self.informal_score
        )
        risk_appetite = round(max(-1.0, min(1.0, risk_appetite)), 4)

        views = [
            ViewItem(
                instrument="Global Risk Appetite",
                direction="risk-on" if risk_appetite > 0.1 else ("risk-off" if risk_appetite < -0.1 else "neutral"),
                signal_score=risk_appetite,
                conviction=abs(risk_appetite),
                rationale=f"Polymarket risk-off={self.risk_off:.2f}, soft landing={self.soft_landing:.0%}, informal={self.informal_score:+.2f}",
                suggested_expression="Risk-on: long SPX/EM equities, short VIX. Risk-off: long gold/JPY/UST, long VIX puts",
            ),
            ViewItem(
                instrument=f"Macro Quadrant: {quadrant}",
                direction="positive" if quadrant_signal > 0 else "negative",
                signal_score=quadrant_signal,
                conviction=abs(quadrant_signal),
                rationale=quadrant_summary,
                suggested_expression="See individual asset class perspectives for expressions",
            ),
            ViewItem(
                instrument="CB Policy Trajectory",
                direction="easing" if self.cb_delta < -0.1 else ("tightening" if self.cb_delta > 0.1 else "on hold"),
                signal_score=-self.cb_delta,
                conviction=min(abs(self.cb_delta) * 3, 1.0),
                rationale=f"GDP-weighted CB delta={self.cb_delta:+.3f}; composite stance={self.cb_stance:+.3f}",
                suggested_expression="Easing: front-end rates long, USD short. Tightening: inverse.",
            ),
        ]

        overall = round(0.5 * quadrant_signal + 0.3 * risk_appetite + 0.2 * (-self.cb_stance), 4)

        return Perspective(
            name="Macro",
            summary=f"{quadrant} | Risk appetite {'positive' if risk_appetite > 0 else 'negative'} | CB {'easing' if self.cb_delta < 0 else 'tightening'} bias",
            overall_signal=overall,
            overall_conviction=abs(overall),
            views=views,
            key_risks=[
                f"Stagflation trap if inflation re-accelerates while growth slows (inflation_r={self.inflation_r:.0%})",
                f"CB policy error risk — dispersion={self.cb_disp:.2f} across banks",
                f"Geopolitical shock probability: {self.geo_risk:.0%} (Polymarket)",
            ],
            data_inputs_used=["CB composite", "Earnings composite", "Polymarket macro prior", "Informal sentiment"],
        )

    # ──────────────────────────────────────────────────────────────────────────
    # 2. RATES PERSPECTIVE
    # ──────────────────────────────────────────────────────────────────────────

    def rates_perspective(self) -> Perspective:
        """
        Front-end, long-end, curve shape, breakevens, real rates, international.
        """
        # Front-end (2Y): driven by CB rate path
        fe_score = -(self.cb_stance * 0.5 + (self.fed_cut_3m - 0.5) * 0.5)
        # Long-end (10Y): driven by growth + inflation + term premium
        le_score = -(self.cb_stance * 0.3 + self.inflation_r * 0.4 - self.recession_p * 0.3)
        # Curve (2s10s): steepen if easing expected, flatten if hiking
        curve_score = le_score - fe_score
        # Breakevens: inflation expectations
        bei_score = self.inflation_r * 0.6 + self.oil_spike * 0.4 - 0.5
        # Real rates: nominal minus inflation expectation
        real_rate_dir = "high" if (self.cb_stance > 0.2 and self.inflation_r < 0.5) else "falling"

        fe_score  = round(max(-1.0, min(1.0, fe_score)), 4)
        le_score  = round(max(-1.0, min(1.0, le_score)), 4)
        bei_score = round(max(-1.0, min(1.0, bei_score)), 4)

        # JGB: BOJ hiking = short JGBs
        jgb_score = -(self.boj_hike - 0.5)   # hike probability → bearish JGBs
        bund_score = -(self.ecb_cut - 0.5) * (-1)  # ECB cutting → bullish Bunds

        views = [
            ViewItem(
                instrument="US 2Y Treasury",
                direction="long" if fe_score > 0.1 else ("short" if fe_score < -0.1 else "neutral"),
                signal_score=fe_score,
                conviction=abs(fe_score),
                rationale=f"CB stance={self.cb_stance:+.2f}, Fed cut 3m probability={self.fed_cut_3m:.0%}",
                suggested_expression="2Y UST futures (TU1), 1Y1Y OIS, SOFR front contracts",
                timeframe="1-3 weeks",
            ),
            ViewItem(
                instrument="US 10Y Treasury",
                direction="long" if le_score > 0.1 else ("short" if le_score < -0.1 else "neutral"),
                signal_score=le_score,
                conviction=abs(le_score),
                rationale=f"Inflation resurgence={self.inflation_r:.0%}, recession={self.recession_p:.0%}",
                suggested_expression="10Y UST futures (TY1), 10Y OIS, TLT ETF",
                timeframe="2-6 weeks",
            ),
            ViewItem(
                instrument="2s10s Curve",
                direction="steepener" if curve_score > 0.05 else ("flattener" if curve_score < -0.05 else "neutral"),
                signal_score=curve_score,
                conviction=abs(curve_score),
                rationale="Easing cycle = bull steepener (2Y falls faster). Stagflation = bear flattener.",
                suggested_expression="Pay 2Y receive 10Y swap spread, or outright 2s10s box",
                timeframe="4-8 weeks",
            ),
            ViewItem(
                instrument="US Breakevens (TIPS)",
                direction="long" if bei_score > 0.1 else ("short" if bei_score < -0.1 else "neutral"),
                signal_score=bei_score,
                conviction=abs(bei_score),
                rationale=f"Inflation resurgence={self.inflation_r:.0%}, oil spike={self.oil_spike:.0%}",
                suggested_expression="TIPS ETFs (TIP, SCHP), 5Y5Y inflation swaps, long TIPS vs nominals",
            ),
            ViewItem(
                instrument="JGB 10Y",
                direction="short" if jgb_score > 0.1 else ("long" if jgb_score < -0.1 else "neutral"),
                signal_score=-jgb_score,
                conviction=abs(jgb_score),
                rationale=f"BOJ hike probability={self.boj_hike:.0%} — YCC normalisation ongoing",
                suggested_expression="JGB futures short, receive fixed JPY swaps, long USD/JPY rates basis",
            ),
            ViewItem(
                instrument="Bund 10Y",
                direction="long" if bund_score > 0.1 else ("short" if bund_score < -0.1 else "neutral"),
                signal_score=bund_score,
                conviction=abs(bund_score),
                rationale=f"ECB cut probability={self.ecb_cut:.0%}, euro area growth subdued",
                suggested_expression="Bund futures (RX1), EUR swap receiver, Schatz for front-end",
            ),
        ]

        overall = round((fe_score + le_score) / 2, 4)
        return Perspective(
            name="Rates",
            summary=f"{'Duration long' if overall > 0.1 else 'Duration short' if overall < -0.1 else 'Duration neutral'} | Curve {'steepener' if curve_score > 0 else 'flattener'} | BEI {'long' if bei_score > 0 else 'short'}",
            overall_signal=overall,
            overall_conviction=abs(overall),
            views=views,
            key_risks=[
                "Inflation surprise upside → bear steepener damages duration longs",
                f"CB policy divergence (dispersion={self.cb_disp:.2f}) creates cross-market dislocations",
                "BOJ velocity risk — faster-than-expected rate hike path",
            ],
            data_inputs_used=["CB composite", "Polymarket rate path", "Inflation resurgence signal"],
        )

    # ──────────────────────────────────────────────────────────────────────────
    # 3. FX PERSPECTIVE
    # ──────────────────────────────────────────────────────────────────────────

    def fx_perspective(self, cb_signals: list) -> Perspective:
        """G10 pairs, EM currencies, safe havens, carry."""
        stance_map = {s.currency: s.stance_score for s in cb_signals}

        def rel_stance(ccy_a, ccy_b):
            return stance_map.get(ccy_a, 0.0) - stance_map.get(ccy_b, 0.0)

        usd_score = (
            self.cb_stance * 0.40
            + (1 - self.fed_cut_3m) * 0.30
            + self.risk_off * 0.30          # safe haven bid
        )
        eur_score  = -(self.ecb_cut - 0.5) * 0.6 + (1 - self.risk_off) * 0.4
        jpy_score  = -(self.risk_off * 0.5 + self.boj_hike * 0.5)  # safe haven + hike = JPY strong
        gbp_score  = rel_stance("GBP", "EUR")
        aud_score  = (self.earn_composite * 0.4 + (1 - self.risk_off) * 0.3 + self.oil_spike * 0.3)
        cny_score  = stance_map.get("CNY", -0.3)   # PBOC usually dovish

        # EM FX: risk-on = EM FX appreciation (carry works)
        em_fx_score = (1 - self.risk_off) * 0.6 + self.earn_composite * 0.4

        views = [
            ViewItem(
                instrument="USD (DXY)",
                direction="long" if usd_score > 0.1 else ("short" if usd_score < -0.1 else "neutral"),
                signal_score=round(usd_score, 4),
                conviction=min(abs(usd_score), 1.0),
                rationale=f"CB hawkishness={self.cb_stance:+.2f}, Fed cut 3m={self.fed_cut_3m:.0%}, risk-off={self.risk_off:.2f}",
                suggested_expression="DXY futures, EUR/USD spot, USD OIS basis",
            ),
            ViewItem(
                instrument="EUR/USD",
                direction="long EUR" if eur_score > 0.1 else ("short EUR" if eur_score < -0.1 else "neutral"),
                signal_score=round(eur_score, 4),
                conviction=min(abs(eur_score), 1.0),
                rationale=f"ECB cut probability={self.ecb_cut:.0%}; rate differential vs Fed",
                suggested_expression="EUR/USD spot, 1M-3M EURUSD forwards, EUR OIS",
            ),
            ViewItem(
                instrument="USD/JPY",
                direction="short USD/JPY" if jpy_score < -0.1 else ("long USD/JPY" if jpy_score > 0.1 else "neutral"),
                signal_score=round(jpy_score, 4),
                conviction=min(abs(jpy_score), 1.0),
                rationale=f"BOJ hike={self.boj_hike:.0%}, risk-off={self.risk_off:.2f} (JPY safe haven)",
                suggested_expression="USD/JPY spot/forwards, JPY call options, Nikkei inverse hedge",
                risk_flags=["BOJ intervention risk on rapid yen appreciation"],
            ),
            ViewItem(
                instrument="GBP/EUR",
                direction="long GBP" if gbp_score > 0.05 else ("short GBP" if gbp_score < -0.05 else "neutral"),
                signal_score=round(gbp_score, 4),
                conviction=min(abs(gbp_score), 1.0),
                rationale=f"BOE vs ECB relative stance={gbp_score:+.3f}",
                suggested_expression="GBP/EUR spot, GBP/EUR 1M forwards",
            ),
            ViewItem(
                instrument="AUD/USD",
                direction="long AUD" if aud_score > 0.1 else ("short AUD" if aud_score < -0.1 else "neutral"),
                signal_score=round(aud_score, 4),
                conviction=min(abs(aud_score), 1.0),
                rationale=f"Risk appetite proxy: earn={self.earn_composite:+.2f}, oil={self.oil_spike:.0%}",
                suggested_expression="AUD/USD spot, iron ore correlation hedge",
            ),
            ViewItem(
                instrument="EM FX Basket",
                direction="long EM" if em_fx_score > 0.1 else ("short EM" if em_fx_score < -0.1 else "neutral"),
                signal_score=round(em_fx_score, 4),
                conviction=min(abs(em_fx_score), 1.0),
                rationale="EM FX = risk appetite barometer + carry. Risk-off destroys carry.",
                suggested_expression="EEM FX, MXN/USD, ZAR/USD, INR/USD NDF, CEE basket",
                risk_flags=["EM FX highly sensitive to sudden USD spike"],
            ),
        ]

        overall = round(usd_score * -0.3 + eur_score * 0.2 + jpy_score * 0.2 + em_fx_score * 0.3, 4)
        return Perspective(
            name="FX",
            summary=f"USD {'bullish' if usd_score > 0.1 else 'bearish'} | JPY {'strengthening' if jpy_score < -0.1 else 'neutral'} | EM FX {'risk-on' if em_fx_score > 0 else 'risk-off'}",
            overall_signal=overall,
            overall_conviction=abs(overall),
            views=views,
            key_risks=[
                f"USD safe haven snap bid if recession materialises ({self.recession_p:.0%} probability)",
                "BOJ velocity risk on JPY — intervention precedent at 150+ USD/JPY",
                "EM FX carry unwind in risk-off: convex tail risk",
            ],
            data_inputs_used=["CB stance per bank", "Polymarket rate path", "Risk-off score"],
        )

    # ──────────────────────────────────────────────────────────────────────────
    # 4. EQUITIES PERSPECTIVE
    # ──────────────────────────────────────────────────────────────────────────

    def equities_perspective(self, earnings_signals: list, sector_rotation: list) -> Perspective:
        """Regional, sector, style, and thematic equity views."""
        # Regional signals
        us_eq   = self.earn_composite * 0.5 + (1 - self.risk_off) * 0.3 + (-self.cb_stance * 0.5) * 0.2
        eu_eq   = (self.ecb_cut - 0.5) * 0.5 + self.earn_composite * 0.3 + (1 - self.risk_off) * 0.2
        jp_eq   = (self.boj_hike - 0.5) * (-0.3) + self.earn_composite * 0.4 + (1 - self.risk_off) * 0.3
        em_eq   = (1 - self.risk_off) * 0.5 + self.earn_composite * 0.3 + (-self.cb_stance) * 0.2
        cn_eq   = (-0.3 + (1 - self.risk_off) * 0.4)   # PBOC dovish offset

        # Style: growth vs value
        growth_val = (-self.cb_stance * 0.5 + self.soft_landing * 0.5 - 0.25)  # dovish + growth = growth style

        # Defensives vs cyclicals
        def_cyc = (self.risk_off - 0.5) * (-2)  # risk-off = defensives win

        views = [
            ViewItem(
                instrument="US Equities (SPX/NDX)",
                direction="overweight" if us_eq > 0.1 else ("underweight" if us_eq < -0.1 else "neutral"),
                signal_score=round(us_eq, 4),
                conviction=min(abs(us_eq), 1.0),
                rationale=f"Earnings={self.earn_composite:+.2f}, CB liquidity={self.cb_stance:+.2f}, risk-off={self.risk_off:.2f}",
                suggested_expression="SPY/QQQ futures, SPX options overlay",
            ),
            ViewItem(
                instrument="European Equities (Stoxx 600 / DAX)",
                direction="overweight" if eu_eq > 0.1 else ("underweight" if eu_eq < -0.1 else "neutral"),
                signal_score=round(eu_eq, 4),
                conviction=min(abs(eu_eq), 1.0),
                rationale=f"ECB easing={self.ecb_cut:.0%}, valuation discount to US historically persistent",
                suggested_expression="EXS1 (iShares Stoxx), FDXM mini DAX futures, EuroStoxx 50 options",
            ),
            ViewItem(
                instrument="Japan Equities (Nikkei / TOPIX)",
                direction="overweight" if jp_eq > 0.1 else ("underweight" if jp_eq < -0.1 else "neutral"),
                signal_score=round(jp_eq, 4),
                conviction=min(abs(jp_eq), 1.0),
                rationale=f"BOJ normalisation={self.boj_hike:.0%} — yen strength headwind for exporters",
                suggested_expression="Nikkei 225 futures (NKD), EWJ ETF, FXI-hedged position",
                risk_flags=["FX hedge cost critical — USD/JPY directional exposure"],
            ),
            ViewItem(
                instrument="EM Equities (MSCI EM)",
                direction="overweight" if em_eq > 0.1 else ("underweight" if em_eq < -0.1 else "neutral"),
                signal_score=round(em_eq, 4),
                conviction=min(abs(em_eq), 1.0),
                rationale=f"Risk appetite + dollar direction. Risk-off={self.risk_off:.2f} is key driver.",
                suggested_expression="EEM/VWO ETFs, EM country futures where liquid",
            ),
            ViewItem(
                instrument="China Equities (CSI 300 / H-shares)",
                direction="overweight" if cn_eq > 0.1 else ("underweight" if cn_eq < -0.1 else "neutral"),
                signal_score=round(cn_eq, 4),
                conviction=min(abs(cn_eq), 1.0),
                rationale="PBOC dovish; property sector stabilisation policy. Geopolitical premium persists.",
                suggested_expression="MCHI ETF, HSI futures, A50 futures",
                risk_flags=["Geopolitical premium — Taiwan risk", "Regulatory overhang on tech"],
            ),
            ViewItem(
                instrument=f"Style: {'Growth over Value' if growth_val > 0 else 'Value over Growth'}",
                direction="growth" if growth_val > 0.1 else ("value" if growth_val < -0.1 else "neutral"),
                signal_score=round(growth_val, 4),
                conviction=min(abs(growth_val), 1.0),
                rationale="Dovish CB + falling rates = growth premium expansion. Stagflation = value.",
                suggested_expression="IVW vs IVE spread, QQQ vs SPY rotation",
            ),
            ViewItem(
                instrument=f"Style: {'Cyclicals' if def_cyc > 0 else 'Defensives'}",
                direction="cyclicals" if def_cyc > 0.1 else ("defensives" if def_cyc < -0.1 else "neutral"),
                signal_score=round(def_cyc, 4),
                conviction=min(abs(def_cyc), 1.0),
                rationale=f"Risk-off={self.risk_off:.2f} → defensives (utilities, consumer staples, healthcare)",
                suggested_expression="XLU/XLP/XLV vs XLY/XLB/XLI rotation",
            ),
        ]

        # Add top/bottom sector views
        if sector_rotation and len(sector_rotation) >= 2:
            top_sector = sector_rotation[0]
            bot_sector = sector_rotation[-1]
            views.append(ViewItem(
                instrument=f"Sector OW: {top_sector}",
                direction="overweight",
                signal_score=0.6,
                conviction=0.6,
                rationale="Highest earnings composite sentiment in current period",
                suggested_expression=f"Sector ETF for {top_sector}; individual names within sector",
            ))
            views.append(ViewItem(
                instrument=f"Sector UW: {bot_sector}",
                direction="underweight",
                signal_score=-0.6,
                conviction=0.6,
                rationale="Weakest earnings composite sentiment in current period",
                suggested_expression=f"Reduce weight in {bot_sector}; options for downside protection",
            ))

        overall = round((us_eq * 0.35 + eu_eq * 0.20 + em_eq * 0.25 + jp_eq * 0.10 + cn_eq * 0.10), 4)
        return Perspective(
            name="Equities",
            summary=f"Regional: US {'OW' if us_eq > 0 else 'UW'} EU {'OW' if eu_eq > 0 else 'UW'} EM {'OW' if em_eq > 0 else 'UW'} | {'Growth' if growth_val > 0 else 'Value'} bias | Top sector: {sector_rotation[0] if sector_rotation else 'N/A'}",
            overall_signal=overall,
            overall_conviction=abs(overall),
            views=views,
            key_risks=[
                "Earnings revision cycle: misses compound negatively once started",
                f"Valuation multiple compression risk if rates stay elevated",
                "EM: USD strength + risk-off = double negative",
            ],
            data_inputs_used=["Earnings composite", "CB stance (liquidity)", "Polymarket soft landing / recession"],
        )

    # ──────────────────────────────────────────────────────────────────────────
    # 5. CREDIT PERSPECTIVE
    # ──────────────────────────────────────────────────────────────────────────

    def credit_perspective(self) -> Perspective:
        """IG, HY, EM sovereign, CDS indices."""
        # IG spreads: tight if growth ok and CBs not too hawkish
        ig_score = (
            self.earn_composite * 0.45
            + (1 - self.recession_p) * 0.35
            + (-self.cb_stance * 0.3) * 0.20
        )
        # HY spreads: more sensitive to recession + earnings
        hy_score = (
            self.earn_composite * 0.55
            + (1 - self.recession_p) * 0.30
            + (1 - self.risk_off) * 0.15
        )
        # EM sovereign: risk appetite + USD direction
        em_sov_score = (
            (1 - self.risk_off) * 0.50
            + self.earn_composite * 0.25
            + (1 - self.cb_stance) * 0.25  # dovish = EM supportive
        )
        # CDS: inverse of credit quality — high = wide spreads = short credit
        cdx_ig_score  = -ig_score
        cdx_hy_score  = -hy_score
        itraxx_score  = -(ig_score * 0.7 + (self.ecb_cut - 0.5) * 0.3)

        ig_score     = round(max(-1.0, min(1.0, ig_score)), 4)
        hy_score     = round(max(-1.0, min(1.0, hy_score)), 4)
        em_sov_score = round(max(-1.0, min(1.0, em_sov_score)), 4)

        views = [
            ViewItem(
                instrument="US IG Credit",
                direction="tighter" if ig_score > 0.1 else ("wider" if ig_score < -0.1 else "neutral"),
                signal_score=ig_score,
                conviction=abs(ig_score),
                rationale=f"Earnings={self.earn_composite:+.2f}, recession={self.recession_p:.0%}",
                suggested_expression="LQD/VCIT ETFs, CDX.NA.IG long protection if negative",
                timeframe="2-6 weeks",
            ),
            ViewItem(
                instrument="US HY Credit",
                direction="tighter" if hy_score > 0.1 else ("wider" if hy_score < -0.1 else "neutral"),
                signal_score=hy_score,
                conviction=abs(hy_score),
                rationale=f"HY more sensitive to growth — recession={self.recession_p:.0%} is key",
                suggested_expression="HYG/JNK ETFs, CDX.NA.HY; watch default rate trajectory",
                risk_flags=["HY spread convexity: widening accelerates non-linearly in stress"],
            ),
            ViewItem(
                instrument="EM Sovereign Credit",
                direction="tighter" if em_sov_score > 0.1 else ("wider" if em_sov_score < -0.1 else "neutral"),
                signal_score=em_sov_score,
                conviction=abs(em_sov_score),
                rationale=f"Risk appetite={1 - self.risk_off:.2f}, USD direction critical",
                suggested_expression="EMB/VWOB ETFs; individual EM sovereign bonds; EMBI spread trades",
            ),
            ViewItem(
                instrument="iTraxx Europe",
                direction="long protection" if itraxx_score > 0.1 else ("short protection" if itraxx_score < -0.1 else "neutral"),
                signal_score=round(itraxx_score, 4),
                conviction=abs(itraxx_score),
                rationale=f"EUR growth outlook + ECB path. ECB cut={self.ecb_cut:.0%}",
                suggested_expression="iTraxx Europe Main 5Y, iTraxx Crossover for HY proxy",
            ),
            ViewItem(
                instrument="Credit vs Duration (carry trade)",
                direction="carry long" if (ig_score > 0.1 and ig_score > 0) else "reduce carry",
                signal_score=ig_score,
                conviction=abs(ig_score) * 0.7,
                rationale="In easing cycle, credit carry attractive vs duration. Invert if recession risk rises.",
                suggested_expression="Long IG, short duration: long LQD + short TLT as spread trade",
            ),
        ]

        overall = round(ig_score * 0.35 + hy_score * 0.35 + em_sov_score * 0.30, 4)
        return Perspective(
            name="Credit",
            summary=f"IG {'tighter' if ig_score > 0 else 'wider'} | HY {'tighter' if hy_score > 0 else 'wider'} | EM Sov {'supportive' if em_sov_score > 0 else 'cautious'}",
            overall_signal=overall,
            overall_conviction=abs(overall),
            views=views,
            key_risks=[
                f"Recession trigger: HY spreads can gap 200-400bp quickly (recession_p={self.recession_p:.0%})",
                "Rising fallen angels from BBB cliff if growth slows",
                "EM: sudden stop risk if USD surges — funding currency mismatch",
            ],
            data_inputs_used=["Earnings composite", "Polymarket recession / soft landing", "CB stance"],
        )

    # ──────────────────────────────────────────────────────────────────────────
    # 6. COMMODITIES PERSPECTIVE
    # ──────────────────────────────────────────────────────────────────────────

    def commodities_perspective(self, geo_demand: dict = None) -> Perspective:
        """Energy, base metals, precious metals, agriculture."""
        geo_demand = geo_demand or {}

        # Energy (crude oil, nat gas)
        china_demand = geo_demand.get("China", 0.0)
        oil_score = (
            self.oil_spike * 0.35
            + self.geo_risk * 0.25
            + self.earn_composite * 0.20    # demand proxy
            + china_demand * 0.20
        )
        natgas_score = (
            self.geo_risk * 0.40            # Europe supply disruption risk
            + self.inflation_r * 0.30
            + self.earn_composite * 0.30
        )

        # Base metals (copper as growth proxy)
        copper_score = (
            self.earn_composite * 0.45
            + china_demand * 0.35
            + (1 - self.risk_off) * 0.20
        )

        # Iron ore (China-specific)
        iron_ore_score = china_demand * 0.70 + self.earn_composite * 0.30

        # Precious metals (gold as safe haven + real rate inverse)
        gold_score = (
            self.risk_off * 0.35
            + (1 - self.cb_stance) * 0.25   # dovish = lower real rates = gold up
            + self.geo_risk * 0.25
            + self.inflation_r * 0.15
        ) - 0.3  # centre around 0

        # Agriculture (wheat, corn, soy)
        agri_score = (
            self.geo_risk * 0.45            # supply chain disruption (Ukraine etc)
            + self.inflation_r * 0.30
            + (1 - self.risk_off) * 0.25    # demand side
        ) - 0.2

        oil_score      = round(max(-1.0, min(1.0, oil_score)), 4)
        copper_score   = round(max(-1.0, min(1.0, copper_score)), 4)
        gold_score     = round(max(-1.0, min(1.0, gold_score)), 4)
        natgas_score   = round(max(-1.0, min(1.0, natgas_score)), 4)
        agri_score     = round(max(-1.0, min(1.0, agri_score)), 4)
        iron_ore_score = round(max(-1.0, min(1.0, iron_ore_score)), 4)

        views = [
            ViewItem(
                instrument="Crude Oil (WTI/Brent)",
                direction="long" if oil_score > 0.1 else ("short" if oil_score < -0.1 else "neutral"),
                signal_score=oil_score,
                conviction=abs(oil_score),
                rationale=f"Polymarket oil>$100={self.oil_spike:.0%}, geo risk={self.geo_risk:.0%}, China demand={china_demand:+.2f}",
                suggested_expression="CL1 (WTI futures), BZ1 (Brent), USO ETF, energy equities (XLE)",
            ),
            ViewItem(
                instrument="Natural Gas (Henry Hub / TTF)",
                direction="long" if natgas_score > 0.1 else ("short" if natgas_score < -0.1 else "neutral"),
                signal_score=natgas_score,
                conviction=abs(natgas_score),
                rationale=f"Geo risk={self.geo_risk:.0%} (European supply), inflation={self.inflation_r:.0%}",
                suggested_expression="NG1 Henry Hub futures, TTF (European), UNG ETF",
                risk_flags=["US LNG export capacity constraint"],
            ),
            ViewItem(
                instrument="Copper (Dr Copper — growth barometer)",
                direction="long" if copper_score > 0.1 else ("short" if copper_score < -0.1 else "neutral"),
                signal_score=copper_score,
                conviction=abs(copper_score),
                rationale=f"Earnings demand={self.earn_composite:+.2f}, China={china_demand:+.2f}",
                suggested_expression="HG1 futures, COPX ETF (miners), FCX equity",
            ),
            ViewItem(
                instrument="Iron Ore",
                direction="long" if iron_ore_score > 0.1 else ("short" if iron_ore_score < -0.1 else "neutral"),
                signal_score=iron_ore_score,
                conviction=abs(iron_ore_score),
                rationale=f"China construction/steel demand proxy: China signal={china_demand:+.2f}",
                suggested_expression="SGX iron ore futures, BHP/RIO as proxies, FMG equity",
            ),
            ViewItem(
                instrument="Gold",
                direction="long" if gold_score > 0.1 else ("short" if gold_score < -0.1 else "neutral"),
                signal_score=gold_score,
                conviction=abs(gold_score),
                rationale=f"Risk-off={self.risk_off:.2f}, geo={self.geo_risk:.0%}, real rate direction",
                suggested_expression="GC1 futures, GLD/IAU ETF, gold miners (GDX), gold options",
                timeframe="4-12 weeks",
            ),
            ViewItem(
                instrument="Agricultural (Wheat / Corn / Soy)",
                direction="long" if agri_score > 0.1 else ("short" if agri_score < -0.1 else "neutral"),
                signal_score=agri_score,
                conviction=abs(agri_score),
                rationale=f"Supply disruption risk={self.geo_risk:.0%}, inflation pass-through",
                suggested_expression="W1 (wheat), C1 (corn), S1 (soy) futures; DBA ETF basket",
            ),
        ]

        overall = round(oil_score * 0.30 + copper_score * 0.25 + gold_score * 0.25 + agri_score * 0.20, 4)
        return Perspective(
            name="Commodities",
            summary=f"Oil {'long' if oil_score > 0 else 'short'} | Copper {'long' if copper_score > 0 else 'short'} | Gold {'long' if gold_score > 0 else 'short'} | Agri {'long' if agri_score > 0 else 'short'}",
            overall_signal=overall,
            overall_conviction=abs(overall),
            views=views,
            key_risks=[
                "China demand collapse — iron ore and copper most exposed",
                "OPEC+ production surprise (cut or hike) overrides our signal",
                "USD squeeze: most commodities USD-denominated — inverse correlation",
            ],
            data_inputs_used=["Polymarket oil/geo", "Earnings geo-demand", "Risk-off score", "CB stance (USD proxy)"],
        )

    def build_all(self, cb_signals: list, earnings_signals: list, sector_rotation: list, geo_demand: dict) -> list[Perspective]:
        return [
            self.macro_perspective(),
            self.rates_perspective(),
            self.fx_perspective(cb_signals),
            self.equities_perspective(earnings_signals, sector_rotation),
            self.credit_perspective(),
            self.commodities_perspective(geo_demand),
        ]
