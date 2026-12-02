"""share_advisor.py - rule-based BUY / HOLD / SELL checker for DSE shares.

No AI involved: it pulls data with `bdshare`, computes classic indicators
with pandas, scores them with fixed rules, and explains every point.

What it produces for one share
  * a verdict (BUY / HOLD / SELL, worded for whether you own it)
  * a score built from 9 transparent checks in 4 groups
    (Trend, Momentum, Value, Volume)
  * risk numbers (volatility, ATR, drawdown, liquidity)
  * key support / resistance levels
  * a trade plan: entry, stop, two targets, risk/reward, position size
  * prioritised suggestions and "what would change the verdict"

Usage
-----
    pip install bdshare pandas numpy
    python share_advisor.py ARGONDENIM SQURPHARMA
    python share_advisor.py ARGONDENIM:21.5 SQURPHARMA:208   # SYMBOL:buy_price
    python share_advisor.py GP --stop-loss 10 --capital 500000 --risk 1

Use as a module (e.g. from a GUI):
    from share_advisor import analyze_symbol
    advice = analyze_symbol("ARGONDENIM", buy_price=21.5)

Educational tool, not financial advice.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from data_sources import Context, SourceStatus, gather_context

# ---------------------------------------------------------------- settings --
SCORE_BUY = 4            # minimum score for BUY (needs more evidence than SELL:
                         # a wrong buy costs more than a wrongly cautious call)
SCORE_SELL = -3          # maximum score for SELL / AVOID
STOP_LOSS_PCT = 8.0      # your loss limit from the buy price
TAKE_PROFIT_PCT = 20.0   # with RSI >= 70, suggest booking profit
LOOKBACK_DAYS = 400      # calendar days of history (~270 trading days)
MIN_ROWS = 60            # minimum trading days needed to analyse
THIN_VOLUME = 20_000     # avg 20-day volume (shares) below this -> thin warning
THIN_VALUE_BDT = 2_000_000   # avg daily traded value below this -> low liquidity
STALE_DAYS = 7           # history older than this -> stale-data warning
TREND_BAND = 0.01        # +/-1% gap between averages counts as 'flat'
MAX_POSITION_PCT = 20.0  # never suggest more than this % of capital in one share
TRADING_DAYS = 240       # DSE trading days per year (approx.)
PRICE_MISMATCH_PCT = 2.0  # DSE vs StockNow price gap that triggers a warning
SNAPSHOT_STALE_DAYS = 3   # StockNow data older than this is flagged
CONCENTRATION_PCT = 35.0  # one share above this % of a portfolio is flagged
RECORD_DATE_WINDOW = 45   # mention a dividend record date this many days ahead
NEWS_WINDOW_DAYS = 3      # price-sensitive news newer than this is flagged
MARKET_BAND = 0.02        # DSEX within +/-2% of its 50-day average counts as 'flat'
RS_MIN_POINTS = 8.0       # outperforming DSEX by less than this (60 days) is noise
RS_SIGMA = 1.0            # ...and so is anything within 1 sigma of the share's own 60-day swings


# ------------------------------------------------------------------- types --
@dataclass
class Signal:
    """One check: points added to the score, a plain-words note, and what
    would improve it."""
    name: str
    points: int
    note: str
    category: str = "General"
    max_points: int = 1
    watch: str = ""


@dataclass
class TradePlan:
    """Entry (or holding) plan with stop, targets and optional sizing."""
    mode: str                      # "entry" or "holding"
    price: float
    stop: float
    stop_pct: float                # distance from price, in %
    target1: float
    target2: float
    rr1: float                     # reward:risk to target 1
    rr2: float
    stop_rule: str = ""            # which rule produced the stop
    shares: int | None = None
    position_value: float | None = None
    loss_if_stopped: float | None = None
    steps: list[str] = field(default_factory=list)


@dataclass
class Advice:
    symbol: str
    action: str                      # BUY / HOLD / SELL
    label: str                       # wording that depends on position
    score: int
    price: float
    signals: list[Signal] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    history: pd.DataFrame | None = None     # cleaned OHLCV
    chart: pd.DataFrame | None = None       # close, averages, bands, RSI, volume
    max_score: int = 0
    buy_at: int = SCORE_BUY
    sell_at: int = SCORE_SELL
    categories: dict[str, tuple[int, int]] = field(default_factory=dict)
    agreement: tuple[int, int, int] = (0, 0, 0)   # bullish, neutral, bearish
    plan: TradePlan | None = None
    suggestions: list[str] = field(default_factory=list)
    watch: list[str] = field(default_factory=list)
    risk: dict[str, float] = field(default_factory=dict)
    support: list[tuple[str, float]] = field(default_factory=list)
    resistance: list[tuple[str, float]] = field(default_factory=list)
    market_status: str | None = None
    context: Context | None = None           # StockNow facts, dividends, news
    owner_notes: list[str] = field(default_factory=list)   # for owners with no buy price
    data_notes: list[str] = field(default_factory=list)    # cross-check findings
    category: str | None = None              # A / B / N / Z / SME (from StockNow)
    sources: list[SourceStatus] = field(default_factory=list)


# -------------------------------------------------------------- indicators --
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI (0-100). Below 30 = oversold, above 70 = overbought."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0)


def macd_hist(close: pd.Series) -> pd.Series:
    """MACD histogram = MACD(12,26) minus its 9-day signal line."""
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    return macd - macd.ewm(span=9, adjust=False).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = 14) -> pd.Series:
    """Average True Range: the typical daily price range (Wilder smoothing)."""
    prev = close.shift(1)
    true_range = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()],
                           axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False).mean()


def prepare_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise bdshare history: lowercase cols, date index, numeric, sorted."""
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()].sort_index()

    needed = ["high", "low", "close", "volume"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"history is missing columns: {missing}")

    for col in needed:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""),
                                errors="coerce")
    df = df.dropna(subset=["close"])
    return df[df["close"] > 0]


def _merge_levels(levels: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Merge levels that land on the same price, joining their names."""
    merged: dict[float, list[str]] = {}
    for name, value in levels:
        merged.setdefault(round(value, 2), []).append(name)
    return [(" / ".join(names), value) for value, names in merged.items()]


# ---------------------------------------------------------------- the rules --
def analyze(
    symbol: str,
    hist: pd.DataFrame,
    live_price: float | None = None,
    pe: float | None = None,
    median_pe: float | None = None,
    buy_price: float | None = None,
    stop_loss_pct: float = STOP_LOSS_PCT,
    notes: list[str] | None = None,
    capital: float | None = None,
    risk_pct: float = 1.0,
    market_status: str | None = None,
    quantity: float | None = None,
    ctx: Context | None = None,
    now: dt.datetime | None = None,
) -> Advice:
    """Score one share. Pure function: no network, easy to test."""
    df = prepare_history(hist)
    if len(df) < MIN_ROWS:
        raise ValueError(f"{symbol}: only {len(df)} trading days of data "
                         f"(need {MIN_ROWS}+)")

    close, high, low, vol = df["close"], df["high"], df["low"], df["volume"]
    last_close = float(close.iloc[-1])
    price = float(live_price) if live_price and live_price > 0 else last_close

    sma20_s = close.rolling(20).mean()
    sma50_s = close.rolling(50).mean()
    sma200_s = close.rolling(200).mean()
    sma50 = float(sma50_s.iloc[-1])
    sma200 = float(sma200_s.iloc[-1]) if len(df) >= 200 else None
    rsi_s = rsi(close)
    rsi14 = float(rsi_s.iloc[-1])
    macd_s = macd_hist(close)
    hist_now, hist_prev = float(macd_s.iloc[-1]), float(macd_s.iloc[-2])
    atr14 = float(atr(high, low, close).iloc[-1])

    signals: list[Signal] = []
    warnings: list[str] = list(notes or [])
    market_open = bool(market_status) and "open" in market_status.lower()

    # ---- TREND ------------------------------------------------------------
    # Gaps under 1% count as "flat" so sideways noise does not look like a trend.
    gap50 = price / sma50 - 1
    w50 = f"Improves if price closes above the 50-day average ({sma50:.2f})."
    if gap50 > TREND_BAND:
        signals.append(Signal("Trend (50-day)", +1, f"price {price:.2f} is above "
                              f"50-day average {sma50:.2f}", "Trend", 1, w50))
    elif gap50 < -TREND_BAND:
        signals.append(Signal("Trend (50-day)", -1, f"price {price:.2f} is below "
                              f"50-day average {sma50:.2f}", "Trend", 1, w50))
    else:
        signals.append(Signal("Trend (50-day)", 0, f"price {price:.2f} is about "
                              f"level with 50-day average {sma50:.2f}", "Trend", 1, w50))
    if sma200 is not None:
        gap_ma = sma50 / sma200 - 1
        w200 = ("Improves when the 50-day average rises above the 200-day "
                f"average ({sma200:.2f}); this is a slow signal.")
        if gap_ma > TREND_BAND:
            signals.append(Signal("Trend (50 vs 200)", +1,
                                  "50-day average is above 200-day (uptrend)",
                                  "Trend", 1, w200))
        elif gap_ma < -TREND_BAND:
            signals.append(Signal("Trend (50 vs 200)", -1,
                                  "50-day average is below 200-day (downtrend)",
                                  "Trend", 1, w200))
        else:
            signals.append(Signal("Trend (50 vs 200)", 0,
                                  "50-day and 200-day averages are close (no clear trend)",
                                  "Trend", 1, w200))

    # Downtrend = price clearly below both averages. "Cheap" is a trap there
    # (the price can keep falling), so the dip-buying bonuses are switched off.
    below_long = gap50 < -TREND_BAND and (
        sma200 is None or price / sma200 - 1 < -TREND_BAND)

    # ---- MOMENTUM ---------------------------------------------------------
    wm = "Improves when the MACD histogram turns positive (buyers taking over)."
    if hist_now > 0 and hist_now >= hist_prev:
        signals.append(Signal("MACD", +1, "positive and rising", "Momentum", 1, wm))
    elif hist_now < 0 and hist_now <= hist_prev:
        signals.append(Signal("MACD", -1, "negative and falling", "Momentum", 1, wm))
    else:
        signals.append(Signal("MACD", 0, "mixed / turning", "Momentum", 1, wm))

    if rsi14 < 30:
        pts, txt = +2, "oversold (below 30)"
    elif rsi14 < 40:
        pts, txt = +1, "weak, near oversold"
    elif rsi14 > 75:
        pts, txt = -2, "overbought (above 75)"
    elif rsi14 > 65:
        pts, txt = -1, "strong, near overbought"
    else:
        pts, txt = 0, "neutral"
    wr = ""
    if pts > 0 and below_long:
        pts, txt = 0, txt + ", but price is in a downtrend so no bonus"
        wr = "Oversold readings only count once the downtrend stops."
    elif pts < 0:
        wr = "Cools off when RSI falls back below 65."
    signals.append(Signal("RSI(14)", pts, f"{rsi14:.0f} - {txt}", "Momentum", 2, wr))
    rsi_pts = pts

    bb_mid = float(sma20_s.iloc[-1])
    bb_sd = float(close.rolling(20).std(ddof=0).iloc[-1])
    bb_up, bb_lo = bb_mid + 2 * bb_sd, bb_mid - 2 * bb_sd
    pctb = (price - bb_lo) / (bb_up - bb_lo) if bb_up > bb_lo else 0.5
    # Bollinger only votes when RSI has not already voted on the same
    # "stretched" condition, so one idea is never counted twice.
    dup = "RSI already counts this, so it is not counted twice"
    if pctb < 0.05 and below_long:
        signals.append(Signal("Bollinger bands", 0, "below the lower band, but in a "
                              "downtrend so no bonus", "Momentum", 1,
                              "A lower-band touch only counts once the downtrend stops."))
    elif pctb < 0.05 and rsi_pts > 0:
        signals.append(Signal("Bollinger bands", 0, f"at/below the lower band "
                              f"({bb_lo:.2f}); {dup}", "Momentum", 1))
    elif pctb < 0.05:
        signals.append(Signal("Bollinger bands", +1, f"at/below the lower band "
                              f"({bb_lo:.2f}): stretched down", "Momentum", 1))
    elif pctb > 0.95 and rsi_pts < 0:
        signals.append(Signal("Bollinger bands", 0, f"above the upper band "
                              f"({bb_up:.2f}); {dup}", "Momentum", 1,
                              f"Eases if price pulls back toward the middle band ({bb_mid:.2f})."))
    elif pctb > 0.95:
        signals.append(Signal("Bollinger bands", -1, f"above the upper band "
                              f"({bb_up:.2f}): stretched up", "Momentum", 1,
                              f"Eases if price pulls back toward the middle band ({bb_mid:.2f})."))
    else:
        signals.append(Signal("Bollinger bands", 0, f"inside the bands "
                              f"({pctb:.0%} of the way up)", "Momentum", 1))

    # ---- VALUE ------------------------------------------------------------
    year_low, year_high = float(low.tail(250).min()), float(high.tail(250).max())
    pos = (price - year_low) / (year_high - year_low) if year_high > year_low else 0.5
    rng = f"low {year_low:.2f}, high {year_high:.2f}"
    if pos <= 0.25 and below_long:
        signals.append(Signal("1-year range", 0, f"in the lowest quarter ({pos:.0%}) "
                              f"but still falling, so no bonus ({rng})", "Value", 1,
                              "A low price only counts as value once the trend stops falling."))
    elif pos <= 0.25:
        signals.append(Signal("1-year range", +1, f"in the lowest quarter "
                              f"({pos:.0%}; {rng})", "Value", 1))
    elif pos >= 0.85:
        signals.append(Signal("1-year range", -1, f"near the 1-year high "
                              f"({pos:.0%}; {rng})", "Value", 1))
    else:
        signals.append(Signal("1-year range", 0, f"mid-range ({pos:.0%}; {rng})",
                              "Value", 1))

    # P/E against the market median (sector data is not in bdshare).
    wpe = "Improves with rising earnings or a lower price; check EPS on dsebd.org."
    if pe is not None:
        if pe == 0:
            warnings.append("DSE shows P/E as 0 (loss-making or not reported); "
                            "P/E was not scored.")
        elif pe < 0:
            signals.append(Signal("P/E", -2, f"{pe:.1f} - company is loss-making",
                                  "Value", 1, wpe))
        elif median_pe and pe < 0.7 * median_pe:
            signals.append(Signal("P/E", +1, f"{pe:.1f} (DSE P/E 1) is cheap vs market "
                                  f"median {median_pe:.1f}", "Value", 1, wpe))
        elif median_pe and pe > 1.5 * median_pe:
            signals.append(Signal("P/E", -1, f"{pe:.1f} (DSE P/E 1) is expensive vs "
                                  f"market median {median_pe:.1f}", "Value", 1, wpe))
        else:
            signals.append(Signal("P/E", 0, f"{pe:.1f} (DSE P/E 1) is near market "
                                  f"median {median_pe:.1f}" if median_pe
                                  else f"{pe:.1f} (DSE P/E 1)", "Value", 1, wpe))

    # ---- VOLUME -----------------------------------------------------------
    prior_high = float(high.iloc[-21:-1].max())
    prior_low = float(low.iloc[-21:-1].min())
    avg_vol20 = float(vol.iloc[-21:-1].mean())
    vol_ratio = float(vol.iloc[-1]) / avg_vol20 if avg_vol20 > 0 else 0.0
    wb = (f"Bullish trigger: a close above {prior_high:.2f} on "
          f"{1.5 * avg_vol20:,.0f}+ shares of volume.")
    if last_close > prior_high and vol_ratio >= 1.5:
        signals.append(Signal("Breakout", +2, f"closed above 20-day high {prior_high:.2f} "
                              f"on {vol_ratio:.1f}x volume", "Volume", 2, wb))
    elif last_close < prior_low and vol_ratio >= 1.5:
        signals.append(Signal("Breakout", -2, f"closed below 20-day low {prior_low:.2f} "
                              f"on {vol_ratio:.1f}x volume", "Volume", 2, wb))
    else:
        signals.append(Signal("Breakout", 0, "no volume-confirmed breakout/breakdown",
                              "Volume", 2, wb))

    # Volume flow: is volume heavier on up-days (accumulation) or down-days?
    chg30, vol30 = close.diff().tail(30), vol.tail(30)
    up_vol, down_vol = float(vol30[chg30 > 0].sum()), float(vol30[chg30 < 0].sum())
    wf = "Improves when up-days carry clearly more volume than down-days."
    if up_vol == 0 and down_vol == 0:
        signals.append(Signal("Volume flow", 0, "no volume data in the last 30 days",
                              "Volume", 1, wf))
    else:
        ratio = up_vol / down_vol if down_vol > 0 else math.inf
        txt = ("all recent volume came on up-days" if math.isinf(ratio)
               else f"up-day volume is {ratio:.1f}x down-day volume (30 days)")
        if ratio >= 2.0:
            signals.append(Signal("Volume flow", +1, txt + " - accumulation",
                                  "Volume", 1, wf))
        elif ratio <= 0.5:
            signals.append(Signal("Volume flow", -1, txt + " - distribution",
                                  "Volume", 1, wf))
        else:
            signals.append(Signal("Volume flow", 0, txt + " - balanced", "Volume", 1, wf))

    # ---- MARKET (needs the DSEX history from DSE) -------------------------
    if ctx is not None and ctx.index_hist is not None:
        signals.extend(_market_signals(close, ctx.index_hist))

    # ---- RISK numbers (not scored) ---------------------------------------
    ret = close.pct_change().dropna()
    r1y, c1y = ret.tail(250), close.tail(250)
    risk = {
        "atr14": atr14,
        "atr_pct": atr14 / price * 100,
        "volatility_ann_pct": float(r1y.std() * math.sqrt(TRADING_DAYS) * 100),
        "max_drawdown_1y_pct": float((c1y / c1y.cummax() - 1).min() * 100),
        "drawdown_from_high_pct": float((price / c1y.max() - 1) * 100),
        "worst_day_pct": float(r1y.min() * 100),
        "best_day_pct": float(r1y.max() * 100),
        "big_move_days_60": float((ret.tail(60).abs() >= 0.05).sum()),
        "avg_traded_value_bdt": float((close * vol).tail(20).mean()),
        "zero_volume_days_30": float((vol.tail(30) == 0).sum()),
    }

    # ---- KEY LEVELS -------------------------------------------------------
    cands = [("20-day low", float(low.tail(20).min())),
             ("60-day low", float(low.tail(60).min())),
             ("50-day average", sma50), ("1-year low", year_low),
             ("20-day high", float(high.tail(20).max())),
             ("60-day high", float(high.tail(60).max())),
             ("1-year high", year_high)]
    if sma200 is not None:
        cands.append(("200-day average", sma200))
    support = sorted(_merge_levels([c for c in cands if c[1] < price * 0.999]),
                     key=lambda x: -x[1])
    resistance = sorted(_merge_levels([c for c in cands if c[1] > price * 1.001]),
                        key=lambda x: x[1])

    # ---- WARNINGS ---------------------------------------------------------
    if float(vol.tail(20).mean()) < THIN_VOLUME:
        warnings.append("Thin trading: average volume is very low, so you may "
                        "not be able to sell at a fair price.")
    if len(close) > 4 and last_close / float(close.iloc[-4]) - 1 >= 0.20:
        warnings.append("Price rose 20%+ in 3 days. If there is no real news, "
                        "this can be operator-driven. Do not chase it.")
    if rsi14 < 30 and below_long:
        warnings.append("Oversold but still in a downtrend (falling knife). "
                        "Wait for the price to stop falling before buying.")
    age = (pd.Timestamp.today().normalize() - df.index[-1]).days
    if age > STALE_DAYS:
        warnings.append(f"History is {age} days old; data may be stale.")
    if market_open:
        warnings.append("Market is open: today's volume is not final, so the "
                        "breakout and volume checks may change at the close.")

    holding = bool(buy_price and buy_price > 0)
    if now is None:   # Bangladesh time (UTC+6), whatever the server's clock says
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) + dt.timedelta(hours=6)
    ctx_warn, ctx_sugg, data_notes, category = _context_findings(ctx, price, now, holding)
    warnings.extend(ctx_warn)

    # ---- DECISION ---------------------------------------------------------
    score = sum(s.points for s in signals)
    max_score = sum(s.max_points for s in signals)
    # Thresholds scale with the number of checks (about one third of the
    # maximum) but never drop below the minimums above.
    buy_at = max(SCORE_BUY, round(max_score / 3))
    sell_at = min(SCORE_SELL, -(max_score // 4))
    action = "BUY" if score >= buy_at else "SELL" if score <= sell_at else "HOLD"
    capped = False
    if category == "Z" and action == "BUY" and not holding:
        action, capped = "HOLD", True     # a Z-category share never gets a plain BUY

    categories: dict[str, tuple[int, int]] = {}
    for s in signals:
        got, mx = categories.get(s.category, (0, 0))
        categories[s.category] = (got + s.points, mx + s.max_points)
    agreement = (sum(s.points > 0 for s in signals),
                 sum(s.points == 0 for s in signals),
                 sum(s.points < 0 for s in signals))

    metrics = {"last_close": last_close, "sma50": sma50, "rsi14": rsi14,
               "year_low": year_low, "year_high": year_high, "atr14": atr14}
    if sma200 is not None:
        metrics["sma200"] = sma200

    # Position rules override the score: protect capital first.
    override: str | None = None
    if holding:
        pnl = (price / buy_price - 1) * 100
        metrics["pnl_pct"] = pnl
        if quantity and quantity > 0:
            metrics.update(quantity=float(quantity), invested=quantity * buy_price,
                           position_value=quantity * price,
                           pnl_bdt=quantity * (price - buy_price))
        if pnl <= -stop_loss_pct:
            action, override = "SELL", "stop"
            warnings.insert(0, f"STOP-LOSS HIT: down {pnl:.1f}% from your buy "
                               f"price {buy_price:.2f} (limit -{stop_loss_pct:.0f}%).")
        elif pnl >= TAKE_PROFIT_PCT and rsi14 >= 70:
            action, override = "SELL", "profit"
            warnings.insert(0, f"TAKE PROFIT: up {pnl:.1f}% and RSI {rsi14:.0f} "
                               f"is overbought.")

    plan = _build_plan(price, atr14, resistance, stop_loss_pct,
                       buy_price if holding else None,
                       float(high.tail(22).max()), action, capital, risk_pct, sma50)
    watch = [s.watch for s in signals if s.points <= 0 and s.watch]
    suggestions = _suggestions(action, holding, override, plan, risk, pe, price,
                               prior_high, avg_vol20, support, rsi14, score,
                               buy_at, below_long, categories)
    suggestions = (suggestions[:1] + ctx_sugg + suggestions[1:])[:10]
    owner_notes = [] if holding else _owner_notes(
        action, plan, price, atr14, float(high.tail(22).max()), sma50)
    sources = [SourceStatus("DSE prices (bdshare)", True, f"{len(df)} days of history", price,
                            df.index[-1].strftime("%Y-%m-%d"))] + list(ctx.sources if ctx else [])

    chart = pd.DataFrame({
        "close": close, "sma20": sma20_s, "sma50": sma50_s, "sma200": sma200_s,
        "bb_upper": sma20_s + 2 * close.rolling(20).std(ddof=0),
        "bb_lower": sma20_s - 2 * close.rolling(20).std(ddof=0),
        "rsi": rsi_s, "volume": vol,
    }).tail(250)

    label = ("WAIT (BUY signal capped: Category Z share)" if capped
             else _label(action, holding))
    if capped:
        warnings.insert(0, "The score says BUY, but this is a Category Z share, so the "
                           "verdict is capped to WAIT.")
    return Advice(symbol, action, label, score, price, signals,
                  warnings, metrics, df, chart, max_score, buy_at, sell_at,
                  categories, agreement, plan, suggestions, watch, risk,
                  support, resistance, market_status, ctx, owner_notes, data_notes,
                  category, sources)


# ----------------------------------------------------------- market & context --
def _market_signals(close: pd.Series, index_hist: pd.DataFrame) -> list[Signal]:
    """Is the whole market healthy, and is this share beating it?"""
    idx = index_hist.set_index("date")["dsex"].sort_index()
    out: list[Signal] = []

    if len(idx) >= 50:
        last, avg = float(idx.iloc[-1]), float(idx.rolling(50).mean().iloc[-1])
        gap = last / avg - 1
        w = f"Improves when DSEX closes above its 50-day average ({avg:,.0f})."
        if gap > MARKET_BAND:
            out.append(Signal("Market trend (DSEX)", +1, f"DSEX {last:,.0f} is above its "
                              f"50-day average {avg:,.0f}", "Market", 1, w))
        elif gap < -MARKET_BAND:
            out.append(Signal("Market trend (DSEX)", -1, f"DSEX {last:,.0f} is below its "
                              f"50-day average {avg:,.0f}", "Market", 1, w))
        else:
            out.append(Signal("Market trend (DSEX)", 0, f"DSEX {last:,.0f} is about level "
                              f"with its 50-day average {avg:,.0f}", "Market", 1, w))

    if len(close) > 60 and idx.index.is_unique:
        aligned = idx.reindex(close.index, method="ffill")   # DSEX on each of the share's dates
        s0, s1 = float(close.iloc[-61]), float(close.iloc[-1])
        i0, i1 = aligned.iloc[-61], aligned.iloc[-1]
        if pd.notna(i0) and pd.notna(i1) and i0 > 0 and s0 > 0:
            share_ret, index_ret = (s1 / s0 - 1) * 100, (float(i1) / float(i0) - 1) * 100
            rel = share_ret - index_ret
            # The bar scales with how much this share normally swings in 60 days.
            sigma = float(close.pct_change().tail(60).std() * math.sqrt(60) * 100)
            bar = max(RS_MIN_POINTS, RS_SIGMA * sigma)
            pts = +1 if rel > bar else -1 if rel < -bar else 0
            note = (f"{share_ret:+.1f}% vs DSEX {index_ret:+.1f}% over 60 trading days "
                    f"({rel:+.1f} points; counts when beyond +/-{bar:.0f})")
            w = (f"Improves if the share beats DSEX by more than {bar:.0f} points over "
                 f"60 days (it is {rel:+.1f} now).")
            out.append(Signal("Relative strength vs DSEX", pts, note, "Market", 1,
                              w if pts <= 0 else ""))
    return out


def _parse_date(value: str | None) -> pd.Timestamp | None:
    if not value:
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(value, errors="coerce", dayfirst=True)
    if pd.isna(ts):
        return None
    if getattr(ts, "tzinfo", None) is not None:        # keep Bangladesh time, drop tz
        ts = ts.tz_convert(dt.timezone(dt.timedelta(hours=6))).tz_localize(None)
    return ts


def _context_findings(ctx: Context | None, price: float, now: dt.datetime,
                      holding: bool) -> tuple[list[str], list[str], list[str], str | None]:
    """Warnings, extra suggestions, data notes and the category, taken from
    the optional sources. Never raises on odd data."""
    warnings: list[str] = []
    suggestions: list[str] = []
    notes: list[str] = []
    category: str | None = None
    if ctx is None:
        return warnings, suggestions, notes, category

    ext = ctx.ext
    if ext is not None:
        category = (ext.category or "").strip().upper() or None
        if ext.price and price:
            gap = abs(price - ext.price) / ext.price * 100
            if gap > PRICE_MISMATCH_PCT:
                warnings.append(f"The two price sources disagree: DSE (bdshare) {price:.2f} vs "
                                f"StockNow {ext.price:.2f} ({gap:.1f}% apart). One may be "
                                "stale. Check your broker screen before trading.")
            else:
                notes.append(f"Price check passed: DSE {price:.2f} vs StockNow "
                             f"{ext.price:.2f} ({gap:.1f}% apart).")
        if ext.updated is not None:
            age = (now - ext.updated).total_seconds() / 86400
            if age > SNAPSHOT_STALE_DAYS:
                warnings.append(f"StockNow's data for this share is {age:.0f} days old (last "
                                f"update {ext.updated:%Y-%m-%d}). It may rarely trade.")
        if category == "Z":
            warnings.append("Category Z is DSE's lowest tier, usually for companies that "
                            "missed dividends or the AGM, or have been loss-making. Expect "
                            "sharp swings. BUY signals are capped to WAIT for Z shares.")
        elif category == "SME":
            notes.append("SME-board share: trading is usually thinner than the main board. "
                         "Use limit orders.")
        if ext.instrument and "index or instrument" in ext.instrument.lower():
            warnings.append("This looks like a bond, fund unit or index rather than an "
                            "ordinary share, so the share rules in this tool may not fit.")
        today_bits = []
        if ext.dsex_change_pct is not None:
            today_bits.append(f"DSEX {ext.dsex_change_pct:+.2f}% today")
        if ext.sector and ext.sector_change_pct is not None:
            today_bits.append(f"{ext.sector} sector index {ext.sector_change_pct:+.2f}%")
        if today_bits:
            notes.append("Market today: " + ", ".join(today_bits) + ".")

    shown = 0
    for item in ctx.news:
        when = _parse_date(item.get("date"))
        if item.get("kind") == "Price sensitive" and when is not None \
                and 0 <= (now - when).days <= NEWS_WINDOW_DAYS and shown < 2:
            warnings.append(f"Price-sensitive news ({when:%Y-%m-%d}): "
                            f"{item['title'][:110]}. Read it before trading.")
            shown += 1

    for d in ctx.dividends:
        record = _parse_date(d.get("recordDate"))
        if record is None:
            continue
        days = (record.date() - now.date()).days
        what = d.get("dividend") or "a dividend"
        if 0 <= days <= RECORD_DATE_WINDOW:
            if holding:
                suggestions.append(f"Dividend declared: {what}; record date {record:%Y-%m-%d} "
                                   f"(in {days} days). Holding through the record date earns "
                                   "it. Prices are normally adjusted around that date, so a "
                                   "drop then is not a loss of value.")
            else:
                suggestions.append(f"Dividend declared: {what}; record date {record:%Y-%m-%d} "
                                   f"(in {days} days). To receive it the purchase must settle "
                                   "before the record date (check with your broker). Buying only "
                                   "for the dividend is risky: prices are normally adjusted "
                                   "around that date.")
        elif -7 <= days < 0:
            notes.append(f"Record date for {what} was {record:%Y-%m-%d} ({-days} days ago). "
                         "Prices are normally adjusted around that date, so a recent drop may "
                         "just be the dividend.")
        break
    return warnings, suggestions, notes, category


def _owner_notes(action: str, plan: TradePlan, price: float, atr14: float,
                 high22: float, sma50: float) -> list[str]:
    """Guidance for someone who already owns the share but gave no buy price."""
    trail = min(high22 - 3 * atr14, price * 0.995)
    stance = {
        "BUY": "Signals are favourable, so holding is reasonable. Add only in small "
               "steps, and only on a pullback that holds.",
        "HOLD": "Signals are mixed. Holding is fine with a stop in place; do not add yet.",
        "SELL": "Signals are weak. Consider reducing the position, or at least tighten "
                "your stop.",
    }[action]
    return [
        stance,
        f"Protective stop: about {plan.stop:.2f} ({plan.stop_pct:.1f}% below the price). "
        f"A trailing exit that rises with the price is {trail:.2f} (22-day high minus "
        "3 x daily range). Never move a stop down.",
        f"Sell or reduce if: the price closes below the stop; it closes below the 50-day "
        f"average ({sma50:.2f}) while MACD turns negative; or a high-volume breakdown appears.",
        f"First profit target {plan.target1:.2f}, second {plan.target2:.2f}. A common approach "
        "is to sell about half at the first target and trail the rest.",
        "Add your buy price (SYMBOL:price, or SYMBOL:price:quantity) for a personal plan: "
        "breakeven stop, profit and loss, and position weight.",
    ]


# ------------------------------------------------------------------ holdings --
@dataclass
class Holding:
    """A line the user typed: SYMBOL, SYMBOL:price or SYMBOL:price:quantity."""
    symbol: str
    buy_price: float | None = None
    quantity: float | None = None


def parse_holdings(items: list[str]) -> list[Holding]:
    """'GP', 'GP:225.9', 'GP:225.9:100' -> Holding. Raises ValueError if unreadable."""
    out: list[Holding] = []
    for item in items:
        parts = [p.strip() for p in item.split(":")]
        if len(parts) > 3:
            raise ValueError(f"too many ':' in '{item}'")
        symbol = parts[0].upper()
        if not symbol:
            raise ValueError(f"missing share symbol in '{item}'")
        price = float(parts[1].replace(",", "")) if len(parts) > 1 and parts[1] else None
        qty = float(parts[2].replace(",", "")) if len(parts) > 2 and parts[2] else None
        if price is not None and price <= 0:
            raise ValueError(f"buy price must be above 0 in '{item}'")
        if qty is not None and qty <= 0:
            raise ValueError(f"quantity must be above 0 in '{item}'")
        if qty is not None and price is None:
            raise ValueError(f"a quantity needs a buy price in '{item}'")
        out.append(Holding(symbol, price, qty))
    return out


def portfolio_summary(items: list[tuple[Advice, Holding]]) -> dict:
    """Totals, weights, risk-if-stopped and suggestions for the shares you own.

    Only shares with a buy price are included. Money totals and weights use
    the ones that also have a quantity.
    """
    rows: list[dict] = []
    for a, h in items:
        if not h.buy_price:
            continue
        qty = h.quantity
        stop = a.plan.stop if a.plan else None
        sector = a.context.ext.sector if a.context and a.context.ext else None
        rows.append({
            "symbol": a.symbol, "qty": qty, "buy_price": h.buy_price, "price": a.price,
            "pnl_pct": (a.price / h.buy_price - 1) * 100, "action": a.action,
            "label": a.label.split(" (")[0], "stop": stop, "sector": sector,
            "invested": qty * h.buy_price if qty else None,
            "value": qty * a.price if qty else None,
            "pnl": qty * (a.price - h.buy_price) if qty else None,
            "loss_if_stopped": qty * max(a.price - stop, 0.0) if qty and stop else None,
            "weight_pct": None,
        })
    sized = [r for r in rows if r["value"] is not None]
    value = sum(r["value"] for r in sized)
    invested = sum(r["invested"] for r in sized)
    risk = sum(r["loss_if_stopped"] or 0.0 for r in sized)
    for r in sized:
        r["weight_pct"] = r["value"] / value * 100 if value else None

    tips: list[str] = []
    for r in rows:
        if r["action"] == "SELL":
            stop = f" Stop: {r['stop']:.2f}." if r["stop"] else ""
            tips.append(f"{r['symbol']}: signals say SELL. Consider reducing it.{stop}")
        elif r["pnl_pct"] >= TAKE_PROFIT_PCT:
            tips.append(f"{r['symbol']} is up {r['pnl_pct']:.0f}%. Consider booking part of "
                        "the profit and raising your stop.")
    if len(sized) == 1:
        tips.append("You hold a single share, so one bad event hits your whole portfolio. "
                    "Consider spreading across companies and sectors.")
    for r in sized if len(sized) > 1 else []:
        if r["weight_pct"] and r["weight_pct"] > CONCENTRATION_PCT:
            tips.append(f"{r['symbol']} is {r['weight_pct']:.0f}% of your portfolio. Large "
                        f"positions amplify losses; many investors keep one share under "
                        f"about {MAX_POSITION_PCT:.0f}-{CONCENTRATION_PCT:.0f}%.")
    by_sector: dict[str, list[str]] = {}
    for r in rows:
        if r["sector"]:
            by_sector.setdefault(r["sector"], []).append(r["symbol"])
    for sector, names in by_sector.items():
        if len(names) > 1:
            tips.append(f"{' and '.join(names)} are both in {sector}; they tend to move "
                        "together, so they add less diversification than they seem to.")
    risk_pct = risk / value * 100 if value else None
    if risk_pct is not None:
        level = " That is a lot; consider smaller positions." if risk_pct > 10 else ""
        tips.append(f"If every stop is hit you would lose about BDT {risk:,.0f} "
                    f"({risk_pct:.1f}% of the portfolio).{level}")
    return {"rows": rows, "invested": invested, "value": value,
            "pnl": value - invested if sized else None,
            "pnl_pct": (value / invested - 1) * 100 if invested else None,
            "risk_bdt": risk if sized else None, "risk_pct": risk_pct, "suggestions": tips}


def _label(action: str, holding: bool) -> str:
    """Wording depends on whether you already own the share."""
    if holding:
        return {"BUY": "HOLD (signals still positive; may add a little)",
                "HOLD": "HOLD",
                "SELL": "SELL"}[action]
    return {"BUY": "BUY",
            "HOLD": "WAIT (do not buy yet)",
            "SELL": "AVOID (do not buy)"}[action]


# --------------------------------------------------------------- trade plan --
def _build_plan(price: float, atr14: float, resistance: list[tuple[str, float]],
                stop_loss_pct: float, buy_price: float | None, high22: float,
                action: str, capital: float | None, risk_pct: float,
                sma50: float) -> TradePlan:
    """Stop, two targets, risk/reward and (optionally) position size.

    Stop distance = 2 x ATR, at least 4% (daily noise) and at most your own
    stop-loss limit. Targets come from the nearest resistance levels, kept
    within 3R / 5R so they stay realistic (R = distance to the stop).
    """
    dist = min(stop_loss_pct / 100, max(0.04, 2 * atr14 / price))
    holding = buy_price is not None

    if holding:
        pnl = price / buy_price - 1
        stop, rule = buy_price * (1 - stop_loss_pct / 100), \
            f"initial stop: {stop_loss_pct:.0f}% below your buy price"
        if pnl >= dist:
            stop, rule = max(stop, buy_price), "breakeven stop (you are up by 1R or more)"
        if pnl > 0:
            chandelier = high22 - 3 * atr14        # "chandelier" trailing exit
            if chandelier > stop:
                stop, rule = chandelier, "trailing stop: 22-day high minus 3 x ATR"
    else:
        stop, rule = price * (1 - dist), \
            f"2 x ATR below price (min 4%, capped at your {stop_loss_pct:.0f}% limit)"

    risk = max(price - stop, 0.005 * price)
    ups = [v for _, v in resistance if v >= price + risk]
    t1 = min(ups[0] if ups else price + 2 * risk, price + 3 * risk)
    t2 = ups[1] if len(ups) > 1 else price + 3 * risk
    t2 = min(max(t2, t1 + 0.5 * risk), price + 5 * risk)
    rr1, rr2 = (t1 - price) / risk, (t2 - price) / risk

    plan = TradePlan("holding" if holding else "entry", price, stop,
                     (price - stop) / price * 100, t1, t2, rr1, rr2, rule)
    steps = plan.steps

    if holding:
        steps.append(f"You are {pnl * 100:+.1f}% from your buy price {buy_price:.2f}.")
        steps.append(f"Protective stop: {stop:.2f} ({rule}). Raise it as the price "
                     "rises; never lower it.")
        if price <= stop:
            steps.append("The price is at or below this stop, so the rule says exit.")
        steps.append(f"Targets from here: {t1:.2f} (+{(t1 / price - 1) * 100:.1f}%) and "
                     f"{t2:.2f} (+{(t2 / price - 1) * 100:.1f}%). Consider selling about "
                     "half at the first target and trailing the rest.")
        steps.append(f"Review the position if the price closes below the 50-day "
                     f"average ({sma50:.2f}).")
    else:
        pre = "" if action == "BUY" else "If you still choose to buy here: "
        steps.append(f"{pre}Entry near {price:.2f}. Use a limit order and check the "
                     "share's market lot.")
        steps.append(f"Stop-loss {stop:.2f} ({-plan.stop_pct:.1f}% from entry; {rule}). "
                     "Sell if the price closes below it.")
        steps.append(f"Target 1: {t1:.2f} (+{(t1 / price - 1) * 100:.1f}%), consider "
                     f"selling about half. Target 2: {t2:.2f} "
                     f"(+{(t2 / price - 1) * 100:.1f}%).")
        verdict = ("acceptable" if rr1 >= 2 else
                   "only fair" if rr1 >= 1.5 else
                   "poor: little room before resistance, so waiting for a pullback "
                   "or a breakout is better")
        steps.append(f"Risk/reward to target 1 is {rr1:.1f} : 1, which is {verdict}.")
        if capital and capital > 0:
            per_share = max(price - stop, 0.005 * price)
            by_risk = int((capital * risk_pct / 100) // per_share)
            by_cap = int((capital * MAX_POSITION_PCT / 100) // price)
            shares = max(0, min(by_risk, by_cap))
            plan.shares = shares
            plan.position_value = shares * price
            plan.loss_if_stopped = shares * per_share
            if shares > 0:
                limit = ("capped at " + f"{MAX_POSITION_PCT:.0f}% of capital"
                         if by_cap < by_risk else f"{risk_pct:.1f}% risk per trade")
                steps.append(f"Position size ({limit}): up to {shares:,} shares, about "
                             f"BDT {plan.position_value:,.0f} "
                             f"({plan.position_value / capital * 100:.0f}% of capital). "
                             f"If the stop is hit you lose about BDT "
                             f"{plan.loss_if_stopped:,.0f}.")
            else:
                steps.append("Your risk limit is too small for even one share at "
                             "this stop distance.")
    return plan


# -------------------------------------------------------------- suggestions --
def _suggestions(action: str, holding: bool, override: str | None,
                 plan: TradePlan, risk: dict[str, float], pe: float | None,
                 price: float, prior_high: float, avg_vol20: float,
                 support: list[tuple[str, float]], rsi14: float, score: int,
                 buy_at: int, below_long: bool,
                 categories: dict[str, tuple[int, int]]) -> list[str]:
    """Prioritised, plain-words suggestions (most important first)."""
    out: list[str] = []
    near_support = support[0] if support else None

    if holding:
        if override == "stop":
            out.append("Your stop-loss rule is triggered. Selling now keeps a bad "
                       "trade from becoming a bigger loss. Do not average down.")
        elif override == "profit":
            out.append("Profit-taking rule triggered: consider selling at least "
                       "half and trailing a stop under the rest.")
        elif action == "SELL":
            out.append("Signals have turned bearish. Consider selling, or sell "
                       f"half now and the rest if the price closes below {plan.stop:.2f}.")
        elif action == "BUY":
            where = f" above {near_support[1]:.2f}" if near_support else ""
            out.append("The trend is still favourable, so holding makes sense. "
                       f"Add only a small amount, and only on a pullback that holds{where}.")
        else:
            out.append(f"No sell trigger. Hold, keep your stop at {plan.stop:.2f}, "
                       "and review after each weekly close.")
    else:
        if action == "BUY":
            out.append("The setup is favourable. Consider buying in two parts: about "
                       "half now and half after a higher close, so you do not buy "
                       "everything at one price.")
        elif action == "HOLD":
            lvl = (f", or a pullback toward {near_support[0]} ({near_support[1]:.2f}) "
                   "that holds" if near_support else "")
            out.append(f"Not yet. A cleaner entry is a close above {prior_high:.2f} on "
                       f"{1.5 * avg_vol20:,.0f}+ shares{lvl}.")
        else:
            out.append("Avoid for now: the checks lean bearish. Revisit when the "
                       "price closes back above its 50-day average and MACD turns "
                       "positive. A low price alone is not a buy signal.")
        if action != "SELL" and plan.rr1 < 1.5:
            out.append(f"Upside to the first target is small ({plan.rr1:.1f} : 1 "
                       "reward vs risk). Better odds usually come after a pullback.")

    if risk["atr_pct"] >= 4 or risk["volatility_ann_pct"] >= 50:
        out.append(f"High volatility (typical daily range {risk['atr_pct']:.1f}% of "
                   "price). Use about half your normal position size.")
    if risk["drawdown_from_high_pct"] <= -30:
        out.append(f"Price is {abs(risk['drawdown_from_high_pct']):.0f}% below its "
                   "1-year high. Being far from the high is not a reason to buy by "
                   "itself; wait for the trend to turn.")
    if risk["avg_traded_value_bdt"] < THIN_VALUE_BDT or risk["zero_volume_days_30"] >= 3:
        out.append("Liquidity is low (small daily turnover or days with no trades). "
                   "Use limit orders, keep the position small, and expect wider "
                   "gaps when selling.")
    if risk["big_move_days_60"] >= 4:
        out.append(f"{int(risk['big_move_days_60'])} days with 5%+ moves in the last "
                   "60 days: expect sharp swings and respect the stop.")
    if pe is None:
        out.append("P/E could not be checked. Look at EPS and P/E on dsebd.org "
                   "before deciding.")
    weak = [c for c, (got, mx) in categories.items() if got < 0]
    if weak and action == "BUY":
        out.append("Buy signal, but these groups are negative: " + ", ".join(weak) +
                   ". Size the position smaller.")
    out.append("Keep any single share to about 20% of your portfolio or less, and "
               "check dividend record dates and company news before trading.")
    return out[:9]


# --------------------------------------------------------------- data layer --
def _num(series: pd.Series) -> pd.Series:
    """Text -> numbers; anything unreadable (blank, '-', 'N/A') becomes NaN."""
    return pd.to_numeric(series.astype(str).str.replace(",", "").str.strip(),
                         errors="coerce")


_PE_TTL = 6 * 3600        # DSE updates the P/E table once a day
_PE_COOLDOWN = 120        # after a failed download, wait before trying again
_pe_cache: dict = {"df": None, "at": 0.0, "failed_at": 0.0}


def _get_pe_table() -> tuple[pd.DataFrame | None, str | None]:
    """DSE's market-wide P/E table, downloaded once and reused.

    Reuses the copy for 6 hours, does not retry for 2 minutes after a
    failure (so several shares do not each wait for a timeout), and falls
    back to an older copy if DSE is down.
    """
    from bdshare import get_latest_pe

    now = time.time()
    old = _pe_cache["df"]
    if old is not None and now - _pe_cache["at"] < _PE_TTL:
        return old, None

    def _fallback(msg: str) -> tuple[pd.DataFrame | None, str | None]:
        if old is not None:
            return old, "P/E is from an earlier download (DSE is not responding now)."
        return None, f"P/E unavailable: {msg}"

    if now - _pe_cache["failed_at"] < _PE_COOLDOWN:
        return _fallback("DSE did not respond a moment ago; try again shortly.")
    try:
        fresh = get_latest_pe(retry_count=2)
    except Exception:  # P/E is optional: any failure just skips it
        _pe_cache["failed_at"] = now
        return _fallback("the DSE P/E page is not responding.")
    _pe_cache.update(df=fresh, at=now, failed_at=0.0)
    return fresh, None


def _lookup_pe(symbol: str) -> tuple[float | None, float | None, str | None]:
    """Return (this share's P/E, market median P/E, problem note).

    bdshare returns DSE's P/E table WITHOUT column names (columns 0..8).
    Layout used here: 0 = trading code, 1 = close price, 2 = YCP, 3 = first
    P/E column ("P/E 1"). The layout is checked against the data (close and
    YCP must track each other); if the check fails we skip P/E, not guess.
    """
    df, note = _get_pe_table()
    if df is None:
        return None, None, note

    if df.shape[1] < 4:
        return None, None, f"P/E table has an unexpected shape: {df.shape}"
    code_c, close_c, ycp_c, pe_c = list(df.columns)[:4]

    close, ycp = _num(df[close_c]), _num(df[ycp_c])
    ratio = (close / ycp).dropna()
    looks_right = (_num(df[code_c]).notna().mean() < 0.2 and len(ratio) > 20
                   and ratio.between(0.8, 1.25).mean() > 0.9)
    if not looks_right:
        return None, None, ("P/E table layout not recognised, so P/E was "
                            "skipped. Check dsebd.org/latest_PE.php.")

    values = _num(df[pe_c])
    sane = values[(values > 0) & (values < 200)]
    median = float(sane.median()) if len(sane) else None

    match = values[df[code_c].astype(str).str.strip().str.upper() == symbol]
    if match.empty:
        return None, median, "This symbol is not in DSE's P/E table."
    if pd.isna(match.iloc[0]):
        return None, median, "DSE shows no P/E for this share (not reported)."
    return float(match.iloc[0]), median, note


_ms_cache: dict = {"v": None, "at": 0.0}


def _market_status() -> str | None:
    """'Open' / 'Closed' / 'Holiday' ... from DSE, cached for 60 seconds."""
    now = time.time()
    if now - _ms_cache["at"] < 60:
        return _ms_cache["v"]
    from bdshare import get_market_status
    try:
        value = str(get_market_status()).strip() or None
    except Exception:  # optional extra: never block the analysis
        value = None
    _ms_cache.update(v=value, at=now)
    return value


def analyze_symbol(symbol: str, buy_price: float | None = None,
                   stop_loss_pct: float = STOP_LOSS_PCT,
                   capital: float | None = None, risk_pct: float = 1.0,
                   quantity: float | None = None, use_stocknow: bool = True) -> Advice:
    """Fetch live data from DSE (via bdshare) and the optional extra sources,
    then run the rules."""
    from bdshare import BDShareError, get_basic_historical_data, get_current_trade_data

    symbol = symbol.strip().upper()
    end = dt.date.today()
    start = end - dt.timedelta(days=LOOKBACK_DAYS)
    hist = get_basic_historical_data(str(start), str(end), symbol, index="date")

    live: float | None = None
    try:
        live = float(get_current_trade_data(symbol).iloc[0]["ltp"])
    except (BDShareError, IndexError, KeyError, ValueError, TypeError):
        pass  # market closed / no trade today: fall back to last close

    pe, median_pe, note = _lookup_pe(symbol)
    ctx = gather_context(symbol, use_stocknow)
    return analyze(symbol, hist, live, pe, median_pe, buy_price, stop_loss_pct,
                   [note] if note else None, capital, risk_pct, _market_status(),
                   quantity, ctx)


def get_company_data(symbol: str) -> dict:
    """DSE company page data (profile, dividends, financials ...) as a dict.

    Shown as-is in the app: DSE's field names are not documented, so none of
    it is scored. Raises on failure; callers should catch Exception.
    """
    from bdshare import get_company_details
    return get_company_details(symbol.strip().upper())


# ------------------------------------------------------------------- output --
def format_report(a: Advice) -> str:
    bull, neutral, bear = a.agreement
    lines = [f"=== {a.symbol} ===",
             f"Price: {a.price:.2f} BDT   Score: {a.score:+d} of +/-{a.max_score}   "
             f"(BUY >= {a.buy_at:+d}, SELL <= {a.sell_at:+d})",
             f"Checks: {bull} bullish, {neutral} neutral, {bear} bearish"
             + (f"   Market: {a.market_status}" if a.market_status else "")]
    if "pnl_pct" in a.metrics:
        lines.append(f"Your P/L: {a.metrics['pnl_pct']:+.1f}%")
    if "position_value" in a.metrics:
        m = a.metrics
        lines.append(f"Position: {m['quantity']:,.0f} shares, invested BDT {m['invested']:,.0f}, "
                     f"worth BDT {m['position_value']:,.0f} ({m['pnl_bdt']:+,.0f})")
    lines += [f"SUGGESTION: {a.label}", "", "Why (by group):"]
    for cat in a.categories:
        got, mx = a.categories[cat]
        lines.append(f"  {cat}: {got:+d} of {mx}")
        for s in (x for x in a.signals if x.category == cat):
            lines.append(f"    [{s.points:+d}] {s.name}: {s.note}")
    if a.warnings:
        lines += ["", "Warnings:"] + [f"  ! {w}" for w in a.warnings]
    if a.plan:
        lines += ["", "Trade plan:"] + [f"  - {s}" for s in a.plan.steps]
    if a.suggestions:
        lines += ["", "Suggestions:"] + [f"  * {s}" for s in a.suggestions]
    if a.owner_notes:
        lines += ["", "If you already own it (no buy price given):"] + [f"  - {n}" for n in a.owner_notes]
    if a.watch:
        lines += ["", "What would improve the picture:"] + [f"  > {w}" for w in a.watch]
    if a.sources:
        lines += ["", "Data sources:"]
        for src in a.sources:
            tag = "ok " if src.ok else "-- "
            extra = f" | price {src.price:.2f}" if src.price else ""
            extra += f" | updated {src.updated}" if src.updated else ""
            lines.append(f"  {tag}{src.name}: {src.detail}{extra}")
    if a.data_notes:
        lines += ["Data checks:"] + [f"  . {n}" for n in a.data_notes]
    if a.context and a.context.dividends:
        d = a.context.dividends[0]
        lines.append(f"Latest dividend declaration: {d.get('dividend')} | record date "
                     f"{d.get('recordDate')} | AGM {d.get('agmDate')}")
    if a.context and a.context.news:
        lines += ["Recent DSE news:"] + [f"  [{n['kind']}] {n.get('date') or ''} {n['title'][:100]}"
                                         for n in a.context.news[:4]]
    r = a.risk
    lines += ["", "Risk: daily range (ATR) {:.1f}% | yearly volatility {:.0f}% | "
              "max drawdown {:.0f}% | now {:.0f}% from 1-year high".format(
                  r["atr_pct"], r["volatility_ann_pct"], r["max_drawdown_1y_pct"],
                  r["drawdown_from_high_pct"])]
    if a.support or a.resistance:
        sup = ", ".join(f"{n} {v:.2f}" for n, v in a.support[:3]) or "none"
        res = ", ".join(f"{n} {v:.2f}" for n, v in a.resistance[:3]) or "none"
        lines += [f"Support: {sup}", f"Resistance: {res}"]
    lines += ["", "Rule-based and educational, not financial advice. Check the "
              "company's latest EPS, dividend and news before trading."]
    return "\n".join(lines)


def parse_targets(items: list[str]) -> list[tuple[str, float | None]]:
    """Older helper: 'ARGONDENIM:21.5' -> ('ARGONDENIM', 21.5). Use parse_holdings
    to also get quantities."""
    return [(h.symbol, h.buy_price) for h in parse_holdings(items)]


def format_portfolio(summary: dict) -> str:
    rows = [r for r in summary["rows"]]
    lines = ["=== YOUR PORTFOLIO ==="]
    for r in rows:
        qty = f"{r['qty']:,.0f} sh" if r["qty"] else "qty n/a"
        value = f" | value {r['value']:,.0f}" if r["value"] is not None else ""
        weight = f" | {r['weight_pct']:.0f}%" if r["weight_pct"] is not None else ""
        lines.append(f"  {r['symbol']:<12} {qty:>10} | buy {r['buy_price']:.2f} -> {r['price']:.2f} "
                     f"({r['pnl_pct']:+.1f}%){value}{weight} | {r['label']}")
    if summary["pnl"] is not None:
        lines.append(f"  Total: invested {summary['invested']:,.0f}, worth {summary['value']:,.0f}, "
                     f"P/L {summary['pnl']:+,.0f} ({summary['pnl_pct']:+.1f}%)")
    lines += [f"  * {t}" for t in summary["suggestions"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BUY / HOLD / SELL checker for DSE shares")
    ap.add_argument("targets", nargs="+", metavar="SYMBOL[:BUY_PRICE[:QUANTITY]]")
    ap.add_argument("--stop-loss", type=float, default=STOP_LOSS_PCT,
                    help="stop-loss %% below your buy price (default 8)")
    ap.add_argument("--capital", type=float, default=None,
                    help="total capital in BDT, for position sizing")
    ap.add_argument("--risk", type=float, default=1.0,
                    help="%% of capital to risk per trade (default 1)")
    ap.add_argument("--no-stocknow", action="store_true",
                    help="do not cross-check prices with StockNow")
    args = ap.parse_args(argv)

    from bdshare import BDShareError
    try:
        holdings = parse_holdings(args.targets)
    except ValueError as exc:
        print(f"Could not read the share list: {exc}")
        return 2
    status = 0
    done: list[tuple[Advice, Holding]] = []
    for h in holdings:
        try:
            advice = analyze_symbol(h.symbol, h.buy_price, args.stop_loss, args.capital,
                                    args.risk, h.quantity, not args.no_stocknow)
            print(format_report(advice))
            done.append((advice, h))
        except (BDShareError, ValueError) as exc:
            print(f"=== {h.symbol} ===\nCould not analyse: {exc}")
            status = 1
        print()
    if any(h.buy_price for _, h in done):
        print(format_portfolio(portfolio_summary(done)))
    return status


if __name__ == "__main__":
    sys.exit(main())
