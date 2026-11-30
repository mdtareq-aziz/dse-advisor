"""share_advisor.py - rule-based BUY / HOLD / SELL checker for DSE shares.

No AI involved: it pulls data with `bdshare`, computes classic indicators
with pandas, scores them with fixed rules, and prints the reasons.

Usage
-----
    pip install bdshare pandas numpy
    python share_advisor.py ARGONDENIM SQURPHARMA
    python share_advisor.py ARGONDENIM:21.5 SQURPHARMA:208   # SYMBOL:your_buy_price
    python share_advisor.py GP --stop-loss 10

Use as a module (e.g. from a Tkinter/PyQt GUI):
    from share_advisor import analyze_symbol
    advice = analyze_symbol("ARGONDENIM", buy_price=21.5)
    print(advice.label, advice.score)

Educational tool, not financial advice.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings --
SCORE_BUY = 3            # total score >= this  -> BUY signal
SCORE_SELL = -3          # total score <= this  -> SELL signal
STOP_LOSS_PCT = 8.0      # sell if you are down this % from your buy price
TAKE_PROFIT_PCT = 20.0   # with RSI >= 70, suggest booking profit
LOOKBACK_DAYS = 400      # calendar days of history (~270 trading days)
MIN_ROWS = 60            # minimum trading days needed to analyse
THIN_VOLUME = 20_000     # avg 20-day volume below this -> liquidity warning
STALE_DAYS = 7           # history older than this -> stale-data warning
TREND_BAND = 0.01        # +/-1% gap between averages counts as 'flat'


# ------------------------------------------------------------------- types --
@dataclass
class Signal:
    """One rule result: name, points added to the score, plain-words note."""
    name: str
    points: int
    note: str


@dataclass
class Advice:
    symbol: str
    action: str                      # BUY / HOLD / SELL
    label: str                       # human wording that depends on position
    score: int
    price: float
    signals: list[Signal] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    history: pd.DataFrame | None = None   # cleaned OHLCV, for charts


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
) -> Advice:
    """Score one share. Pure function: no network, easy to test."""
    df = prepare_history(hist)
    if len(df) < MIN_ROWS:
        raise ValueError(f"{symbol}: only {len(df)} trading days of data "
                         f"(need {MIN_ROWS}+)")

    close, high, low, vol = df["close"], df["high"], df["low"], df["volume"]
    last_close = float(close.iloc[-1])
    price = float(live_price) if live_price and live_price > 0 else last_close

    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1]) if len(df) >= 200 else None
    rsi14 = float(rsi(close).iloc[-1])
    hist_now = float(macd_hist(close).iloc[-1])
    hist_prev = float(macd_hist(close).iloc[-2])

    signals: list[Signal] = []
    warnings: list[str] = list(notes or [])

    # 1) Trend: price vs its averages. Gaps under 1% count as "flat" so that
    #    sideways noise does not look like a trend.
    gap50 = price / sma50 - 1
    if gap50 > TREND_BAND:
        signals.append(Signal("Trend (50-day)", +1, f"price {price:.2f} is above "
                              f"50-day average {sma50:.2f}"))
    elif gap50 < -TREND_BAND:
        signals.append(Signal("Trend (50-day)", -1, f"price {price:.2f} is below "
                              f"50-day average {sma50:.2f}"))
    else:
        signals.append(Signal("Trend (50-day)", 0, f"price {price:.2f} is about "
                              f"level with 50-day average {sma50:.2f}"))
    if sma200 is not None:
        gap_ma = sma50 / sma200 - 1
        if gap_ma > TREND_BAND:
            signals.append(Signal("Trend (50 vs 200)", +1,
                                  "50-day average is above 200-day (uptrend)"))
        elif gap_ma < -TREND_BAND:
            signals.append(Signal("Trend (50 vs 200)", -1,
                                  "50-day average is below 200-day (downtrend)"))
        else:
            signals.append(Signal("Trend (50 vs 200)", 0,
                                  "50-day and 200-day averages are close (no clear trend)"))

    # 2) Momentum: MACD histogram positive and rising = buyers gaining strength.
    if hist_now > 0 and hist_now >= hist_prev:
        signals.append(Signal("Momentum (MACD)", +1, "positive and rising"))
    elif hist_now < 0 and hist_now <= hist_prev:
        signals.append(Signal("Momentum (MACD)", -1, "negative and falling"))
    else:
        signals.append(Signal("Momentum (MACD)", 0, "mixed / turning"))

    # Downtrend = price below both averages. "Cheap" is a trap there (the price
    # can keep falling), so the dip-buying bonuses below are switched off.
    below_long = gap50 < -TREND_BAND and (
        sma200 is None or price / sma200 - 1 < -TREND_BAND)

    # 3) RSI: oversold = possible bargain, overbought = possible top.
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
    if pts > 0 and below_long:
        pts, txt = 0, txt + ", but price is in a downtrend so no bonus"
    signals.append(Signal("RSI(14)", pts, f"{rsi14:.0f} - {txt}"))

    # 4) Position inside the 1-year price range ("low compared to usual").
    year_low, year_high = float(low.tail(250).min()), float(high.tail(250).max())
    pos = (price - year_low) / (year_high - year_low) if year_high > year_low else 0.5
    if pos <= 0.25 and below_long:
        signals.append(Signal("1-year range", 0, f"in the lowest quarter "
                              f"({pos:.0%}) but still falling, so no bonus "
                              f"(low {year_low:.2f}, high {year_high:.2f})"))
    elif pos <= 0.25:
        signals.append(Signal("1-year range", +1, f"in the lowest quarter "
                              f"({pos:.0%}; low {year_low:.2f}, high {year_high:.2f})"))
    elif pos >= 0.85:
        signals.append(Signal("1-year range", -1, f"near the 1-year high "
                              f"({pos:.0%}; low {year_low:.2f}, high {year_high:.2f})"))
    else:
        signals.append(Signal("1-year range", 0, f"mid-range ({pos:.0%}; "
                              f"low {year_low:.2f}, high {year_high:.2f})"))

    # 5) Breakout / breakdown vs the previous 20 days, confirmed by volume.
    prior_high = float(high.iloc[-21:-1].max())
    prior_low = float(low.iloc[-21:-1].min())
    avg_vol20 = float(vol.iloc[-21:-1].mean())
    vol_ratio = float(vol.iloc[-1]) / avg_vol20 if avg_vol20 > 0 else 0.0
    if last_close > prior_high and vol_ratio >= 1.5:
        signals.append(Signal("Breakout", +2, f"closed above 20-day high "
                              f"{prior_high:.2f} on {vol_ratio:.1f}x volume"))
    elif last_close < prior_low and vol_ratio >= 1.5:
        signals.append(Signal("Breakout", -2, f"closed below 20-day low "
                              f"{prior_low:.2f} on {vol_ratio:.1f}x volume"))
    else:
        signals.append(Signal("Breakout", 0, "no volume-confirmed breakout/breakdown"))

    # 6) Valuation: P/E against the market median (sector data is not in bdshare).
    if pe is not None:
        if pe == 0:
            warnings.append("DSE shows P/E as 0 (loss-making or not reported); "
                            "P/E was not scored.")
        elif pe < 0:
            signals.append(Signal("P/E", -2, f"{pe:.1f} - company is loss-making"))
        elif median_pe and pe < 0.7 * median_pe:
            signals.append(Signal("P/E", +1, f"{pe:.1f} (DSE P/E 1) is cheap vs market median {median_pe:.1f}"))
        elif median_pe and pe > 1.5 * median_pe:
            signals.append(Signal("P/E", -1, f"{pe:.1f} (DSE P/E 1) is expensive vs market median {median_pe:.1f}"))
        else:
            signals.append(Signal("P/E", 0, f"{pe:.1f} (DSE P/E 1) is near market median "
                                  f"{median_pe:.1f}" if median_pe else f"{pe:.1f} (DSE P/E 1)"))

    # ---- warnings (do not change the score) -------------------------------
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

    # ---- decision ----------------------------------------------------------
    score = sum(s.points for s in signals)
    action = "BUY" if score >= SCORE_BUY else "SELL" if score <= SCORE_SELL else "HOLD"

    metrics = {"last_close": last_close, "sma50": sma50, "rsi14": rsi14,
               "year_low": year_low, "year_high": year_high}
    if sma200 is not None:
        metrics["sma200"] = sma200

    # Position rules override the score: protect capital first.
    if buy_price:
        pnl = (price / buy_price - 1) * 100
        metrics["pnl_pct"] = pnl
        if pnl <= -stop_loss_pct:
            action = "SELL"
            warnings.insert(0, f"STOP-LOSS HIT: down {pnl:.1f}% from your buy "
                               f"price {buy_price:.2f} (limit -{stop_loss_pct:.0f}%).")
        elif pnl >= TAKE_PROFIT_PCT and rsi14 >= 70:
            action = "SELL"
            warnings.insert(0, f"TAKE PROFIT: up {pnl:.1f}% and RSI {rsi14:.0f} "
                               f"is overbought.")

    return Advice(symbol, action, _label(action, buy_price is not None),
                  score, price, signals, warnings, metrics, df)


def _label(action: str, holding: bool) -> str:
    """Wording depends on whether you already own the share."""
    if holding:
        return {"BUY": "HOLD (signals still positive; may add a little)",
                "HOLD": "HOLD",
                "SELL": "SELL"}[action]
    return {"BUY": "BUY",
            "HOLD": "WAIT (do not buy yet)",
            "SELL": "AVOID (do not buy)"}[action]


# --------------------------------------------------------------- data layer --
def _num(series: pd.Series) -> pd.Series:
    """Text -> numbers; anything unreadable (blank, '-', 'N/A') becomes NaN."""
    return pd.to_numeric(series.astype(str).str.replace(",", "").str.strip(),
                         errors="coerce")


def _lookup_pe(symbol: str) -> tuple[float | None, float | None, str | None]:
    """Return (this share's P/E, market median P/E, problem note).

    bdshare returns DSE's P/E table WITHOUT column names (columns 0..8).
    Layout used here: 0 = trading code, 1 = close price, 2 = YCP, 3 = first
    P/E column ("P/E 1"). The layout is checked against the data (close and
    YCP must track each other); if the check fails we skip P/E, not guess.
    """
    from bdshare import BDShareError, get_latest_pe
    try:
        df = get_latest_pe()
    except BDShareError as exc:
        return None, None, f"P/E unavailable ({exc})."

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
    return float(match.iloc[0]), median, None


def analyze_symbol(symbol: str, buy_price: float | None = None,
                   stop_loss_pct: float = STOP_LOSS_PCT) -> Advice:
    """Fetch live data from DSE (via bdshare) and run the rules."""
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
    return analyze(symbol, hist, live, pe, median_pe, buy_price, stop_loss_pct,
                   [note] if note else None)


# ------------------------------------------------------------------- output --
def format_report(a: Advice) -> str:
    lines = [f"=== {a.symbol} ===",
             f"Price: {a.price:.2f} BDT   Score: {a.score:+d}   "
             f"(BUY >= {SCORE_BUY:+d}, SELL <= {SCORE_SELL:+d})"]
    if "pnl_pct" in a.metrics:
        lines.append(f"Your P/L: {a.metrics['pnl_pct']:+.1f}%")
    lines.append(f"SUGGESTION: {a.label}")
    lines.append("")
    lines.append("Why:")
    for s in a.signals:
        lines.append(f"  [{s.points:+d}] {s.name}: {s.note}")
    if a.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  ! {w}" for w in a.warnings)
    lines.append("")
    lines.append("Rule-based and educational, not financial advice. Check the "
                 "company's latest EPS, dividend and news before trading.")
    return "\n".join(lines)


def parse_targets(items: list[str]) -> list[tuple[str, float | None]]:
    """'ARGONDENIM:21.5' -> ('ARGONDENIM', 21.5); 'GP' -> ('GP', None)."""
    out: list[tuple[str, float | None]] = []
    for item in items:
        sym, _, price = item.partition(":")
        out.append((sym.strip().upper(), float(price) if price else None))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BUY / HOLD / SELL checker for DSE shares")
    ap.add_argument("targets", nargs="+", metavar="SYMBOL[:BUY_PRICE]")
    ap.add_argument("--stop-loss", type=float, default=STOP_LOSS_PCT,
                    help="stop-loss %% below your buy price (default 8)")
    args = ap.parse_args(argv)

    from bdshare import BDShareError
    status = 0
    for symbol, buy_price in parse_targets(args.targets):
        try:
            print(format_report(analyze_symbol(symbol, buy_price, args.stop_loss)))
        except (BDShareError, ValueError) as exc:
            print(f"=== {symbol} ===\nCould not analyse: {exc}")
            status = 1
        print()
    return status


if __name__ == "__main__":
    sys.exit(main())
