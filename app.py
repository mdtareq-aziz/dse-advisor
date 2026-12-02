"""app.py - web page for share_advisor (Streamlit).

Deploy for free on Streamlit Community Cloud, then open the link in any
browser. Nothing is installed on your own computer.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from bdshare import BDShareError

from share_advisor import (MAX_POSITION_PCT, SCORE_BUY, SCORE_SELL,
                           STOP_LOSS_PCT, TAKE_PROFIT_PCT, Advice, Holding, analyze_symbol,
                           get_company_data, parse_holdings, portfolio_summary)

st.set_page_config(page_title="DSE Share Advisor", page_icon="📈", layout="centered")
DEFAULT_LINES = "ARGONDENIM\nSQURPHARMA"


# ------------------------------------------------------------------ caching --
@st.cache_data(ttl=300, show_spinner=False)
def run_check(symbol: str, buy_price: float | None, stop_loss: float, capital: float | None,
              risk_pct: float, quantity: float | None, use_stocknow: bool) -> Advice:
    """Cache for 5 minutes so repeat clicks don't hammer the data sites."""
    return analyze_symbol(symbol, buy_price, stop_loss, capital, risk_pct, quantity,
                          use_stocknow)


@st.cache_data(ttl=3600, show_spinner=False)
def run_company(symbol: str) -> dict:
    return get_company_data(symbol)


# ---------------------------------------------------------------- rendering --
def money(x: float) -> str:
    return f"{x:,.0f}"


def verdict_box(a: Advice) -> None:
    text = f"{a.symbol}: {a.label}"
    {"BUY": st.success, "SELL": st.error}.get(a.action, st.warning)(text)


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def tab_overview(a: Advice) -> None:
    verdict_box(a)
    bull, neutral, bear = a.agreement
    cols = st.columns(4)
    cols[0].metric("Price (BDT)", f"{a.price:.2f}")
    cols[1].metric("Score", f"{a.score:+d}",
                   help=f"Out of +/-{a.max_score}. BUY needs {a.buy_at:+d} or more, "
                        f"SELL/AVOID needs {a.sell_at:+d} or less.")
    cols[2].metric("Checks", f"{bull} / {neutral} / {bear}",
                   help="Bullish / neutral / bearish checks. Mixed results mean "
                        "less certainty.")
    if "pnl_pct" in a.metrics:
        cols[3].metric("Your P/L", f"{a.metrics['pnl_pct']:+.1f}%")
    if "position_value" in a.metrics:
        m = a.metrics
        c2 = st.columns(3)
        c2[0].metric("Shares held", f"{m['quantity']:,.0f}")
        c2[1].metric("Position value (BDT)", money(m["position_value"]))
        c2[2].metric("Profit / loss (BDT)", f"{m['pnl_bdt']:+,.0f}")
    if a.market_status:
        st.caption(f"Market status: {a.market_status}")

    for w in a.warnings:
        st.warning(w, icon="⚠️")

    st.subheader("Suggestions")
    st.markdown(bullets(a.suggestions))

    if a.owner_notes:
        with st.expander("🧾 Already own this share? Read this", expanded=True):
            st.markdown(bullets(a.owner_notes))
    if a.watch:
        with st.expander("What would improve the picture"):
            st.markdown(bullets(a.watch))
    for n in a.data_notes:
        st.caption("✔ " + n)


def tab_plan(a: Advice) -> None:
    p = a.plan
    if p is None:
        st.info("No plan available.")
        return
    st.caption("Holding plan" if p.mode == "holding" else
               "Entry plan" + ("" if a.action == "BUY"
                               else " (only if you decide to buy anyway)"))
    cols = st.columns(4)
    cols[0].metric("Stop", f"{p.stop:.2f}", f"{-p.stop_pct:.1f}%", delta_color="off")
    cols[1].metric("Target 1", f"{p.target1:.2f}",
                   f"+{(p.target1 / p.price - 1) * 100:.1f}%", delta_color="off")
    cols[2].metric("Target 2", f"{p.target2:.2f}",
                   f"+{(p.target2 / p.price - 1) * 100:.1f}%", delta_color="off")
    cols[3].metric("Reward : risk", f"{p.rr1:.1f} : 1",
                   help="Distance to target 1 divided by distance to the stop.")
    if p.shares is not None:
        c2 = st.columns(3)
        c2[0].metric("Shares", f"{p.shares:,}")
        c2[1].metric("Cost (BDT)", money(p.position_value or 0))
        c2[2].metric("Loss if stopped", money(p.loss_if_stopped or 0))
    st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(p.steps, 1)))
    st.caption(f"Stop rule: {p.stop_rule}. Position size never exceeds "
               f"{MAX_POSITION_PCT:.0f}% of your capital.")


def tab_checks(a: Advice) -> None:
    st.subheader("Score by group")
    st.bar_chart(pd.DataFrame({"Points": {k: v[0] for k, v in a.categories.items()}}))
    st.dataframe(
        pd.DataFrame([{"Group": s.category, "Check": s.name,
                       "Points": f"{s.points:+d} / {s.max_points}", "Detail": s.note}
                      for s in a.signals]),
        hide_index=True, width="stretch")

    st.subheader("Risk")
    r = a.risk
    rows = [
        ("Typical daily range (ATR)", f"{r['atr_pct']:.1f}% of price"),
        ("Yearly volatility", f"{r['volatility_ann_pct']:.0f}%"),
        ("Worst 1-year fall (peak to trough)", f"{r['max_drawdown_1y_pct']:.0f}%"),
        ("Now vs 1-year high", f"{r['drawdown_from_high_pct']:.0f}%"),
        ("Worst / best day (1 year)", f"{r['worst_day_pct']:.1f}% / {r['best_day_pct']:+.1f}%"),
        ("Days with 5%+ moves (last 60)", f"{int(r['big_move_days_60'])}"),
        ("Avg daily traded value (20 days)", f"BDT {money(r['avg_traded_value_bdt'])}"),
        ("No-trade days (last 30)", f"{int(r['zero_volume_days_30'])}"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Measure", "Value"]),
                 hide_index=True, width="stretch")

    st.subheader("Key price levels")
    levels = ([("Resistance", n, v) for n, v in reversed(a.resistance[:4])] +
              [("Price now", "", a.price)] + [("Support", n, v) for n, v in a.support[:4]])
    st.dataframe(
        pd.DataFrame([{"Type": t, "Level": n, "Price": f"{v:.2f}",
                       "From price": "" if t == "Price now"
                       else f"{(v / a.price - 1) * 100:+.1f}%"} for t, n, v in levels]),
        hide_index=True, width="stretch")


def tab_charts(a: Advice) -> None:
    if a.chart is None:
        return
    c = a.chart.tail(150)
    price = pd.DataFrame({"Close": c["close"], "50-day avg": c["sma50"],
                          "200-day avg": c["sma200"]})
    if a.plan:
        price["Stop"] = a.plan.stop
        price["Target 1"] = a.plan.target1
    st.caption("Price, averages, stop and first target (last ~7 months)")
    st.line_chart(price)
    st.caption("Bollinger bands (price vs its normal range)")
    st.line_chart(pd.DataFrame({"Close": c["close"], "Upper band": c["bb_upper"],
                                "Lower band": c["bb_lower"], "20-day avg": c["sma20"]}))
    st.caption("RSI: below 30 oversold, above 70 overbought")
    st.line_chart(pd.DataFrame({"RSI": c["rsi"], "Oversold (30)": 30.0,
                                "Overbought (70)": 70.0}))
    st.caption("Volume (last 60 days)")
    st.bar_chart(c["volume"].tail(60))


def tab_sources(a: Advice) -> None:
    st.subheader("Where the data came from")
    st.dataframe(pd.DataFrame([{
        "Source": s.name, "Status": "✅ ok" if s.ok else "⚠️ unavailable",
        "Detail": s.detail, "Price": f"{s.price:.2f}" if s.price else "",
        "Updated": s.updated or ""} for s in a.sources]),
        hide_index=True, width="stretch")
    if a.data_notes:
        st.markdown(bullets(a.data_notes))

    ctx = a.context
    ext = ctx.ext if ctx else None
    if ext is not None:
        st.subheader("StockNow snapshot")
        rng = lambda lo, hi: f"{lo:.2f} - {hi:.2f}" if lo is not None and hi is not None else ""
        facts = [
            ("Category", ext.category or ""), ("Sector", ext.sector or ""),
            ("Type", ext.instrument or ""),
            ("Price / change", f"{ext.price:.2f} ({ext.change_pct:+.2f}%)"
             if ext.price is not None and ext.change_pct is not None else ""),
            ("Day range", rng(ext.low, ext.high)), ("52-week range", rng(ext.week52_low, ext.week52_high)),
            ("Trades / volume", f"{ext.trades:,} / {ext.volume:,}"
             if ext.trades is not None and ext.volume is not None else ""),
            ("Traded value (BDT)", money(ext.value_bdt) if ext.value_bdt else ""),
            ("Last update", f"{ext.updated:%Y-%m-%d %H:%M}" if ext.updated else ""),
        ]
        st.dataframe(pd.DataFrame([f for f in facts if f[1]], columns=["Fact", "Value"]),
                     hide_index=True, width="stretch")

    if ctx and ctx.dividends:
        st.subheader("Dividend declarations (DSE)")
        st.dataframe(pd.DataFrame([{
            "Announced": d.get("date") or "", "Dividend": d.get("dividend") or "",
            "Year end": d.get("yearEnd") or "", "Record date": d.get("recordDate") or "",
            "AGM": d.get("agmDate") or ""} for d in ctx.dividends]),
            hide_index=True, width="stretch")
    if ctx and ctx.news:
        st.subheader("Recent DSE news")
        for n in ctx.news:
            tag = "🔔 " if n["kind"] == "Price sensitive" else ""
            with st.expander(f"{tag}{(n.get('date') or '')[:10]}  {n['title'][:90]}"):
                st.caption(n["kind"])
                st.write(n.get("text") or "No text.")


def render_company(data: dict) -> None:
    """DSE's company data as-is (field names are not documented, so none of it
    is scored)."""
    scalars = {k: v for k, v in data.items()
               if isinstance(v, (str, int, float, bool)) and v not in ("", None)}
    if scalars:
        st.dataframe(pd.DataFrame({"Field": list(scalars),
                                   "Value": [str(v) for v in scalars.values()]}),
                     hide_index=True, width="stretch")
    for key, value in data.items():
        table = None
        if isinstance(value, pd.DataFrame):
            table = value
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            table = pd.DataFrame(value)
        if table is not None and not table.empty:
            with st.expander(str(key)):
                st.dataframe(table.astype(str), hide_index=True, width="stretch")
        elif isinstance(value, dict) and value:
            with st.expander(str(key)):
                st.json(value)


def show_share(a: Advice, company: dict | str | None) -> None:
    names = ["Overview", "Trade plan", "Checks & levels", "Charts", "Sources & news"]
    if company is not None:
        names.append("Company data")
    tabs = st.tabs(names)
    with tabs[0]:
        tab_overview(a)
    with tabs[1]:
        tab_plan(a)
    with tabs[2]:
        tab_checks(a)
    with tabs[3]:
        tab_charts(a)
    with tabs[4]:
        tab_sources(a)
    if company is not None:
        with tabs[5]:
            if isinstance(company, str):
                st.info(company)
            else:
                st.caption("Straight from DSE. Look at dividend history, earnings "
                           "and announcements before you trade.")
                render_company(company)


def show_portfolio(summary: dict) -> None:
    st.subheader("Your portfolio")
    if summary["pnl"] is not None:
        c = st.columns(4)
        c[0].metric("Invested (BDT)", money(summary["invested"]))
        c[1].metric("Worth now (BDT)", money(summary["value"]))
        c[2].metric("Profit / loss", f"{summary['pnl']:+,.0f}", f"{summary['pnl_pct']:+.1f}%")
        c[3].metric("Loss if all stops hit", money(summary["risk_bdt"]),
                    f"{summary['risk_pct']:.1f}% of portfolio", delta_color="off",
                    help="Sum of (price - stop) x shares for every holding.")
    st.dataframe(pd.DataFrame([{
        "Share": r["symbol"], "Shares": r["qty"], "Buy": round(r["buy_price"], 2),
        "Now": round(r["price"], 2), "P/L %": round(r["pnl_pct"], 1),
        "Value": round(r["value"]) if r["value"] is not None else None,
        "Weight %": round(r["weight_pct"], 1) if r["weight_pct"] is not None else None,
        "Verdict": r["label"], "Stop": round(r["stop"], 2) if r["stop"] else None}
        for r in summary["rows"]]), hide_index=True, width="stretch")
    if summary["suggestions"]:
        st.markdown(bullets(summary["suggestions"]))


# ---------------------------------------------------------------------- page --
st.title("📈 DSE Share Advisor")
st.caption("Rule-based BUY / HOLD / SELL check with a trade plan. No AI. "
           "Educational, not financial advice.")

saved = st.query_params.get("s", "")
start_text = saved.replace(",", "\n") if saved else DEFAULT_LINES

with st.form("check"):
    text = st.text_area(
        "My shares: one per line as SYMBOL:buy price:quantity",
        value=start_text, height=120,
        help="Examples: ARGONDENIM:21.5:1000 (you own 1,000 at 21.5) | SQURPHARMA:208 "
             "(price only) | GP (just check it, you do not own it). Your buy price is "
             "what unlocks hold / sell advice, and the quantity unlocks profit in BDT "
             "and the portfolio view.")
    st.caption("Own a share? Add your buy price (and quantity) after a colon to get "
               "hold / sell advice, e.g. ARGONDENIM:21.5:1000")
    stop_loss = st.slider("Stop-loss % below your buy price", 3, 20, int(STOP_LOSS_PCT))
    with st.expander("Position sizing and extras (optional)"):
        capital = st.number_input("Your total capital (BDT). 0 = skip sizing",
                                  min_value=0, value=0, step=10_000)
        risk_pct = st.slider("Risk per trade (% of capital)", 0.5, 3.0, 1.0, 0.5)
        use_stocknow = st.checkbox("Cross-check prices with StockNow", value=True,
                                   help="Reads StockNow's public pages (after checking "
                                        "its robots.txt) to verify the price and add "
                                        "category and sector facts.")
        want_company = st.checkbox("Also load DSE company data (dividends, "
                                   "financials). Slower.")
    go = st.form_submit_button("Check shares", type="primary")

with st.expander("How the score works"):
    st.markdown(
        "Up to 11 checks in 5 groups, each adding or removing points:\n\n"
        "- **Trend:** price vs 50-day average, 50-day vs 200-day average\n"
        "- **Momentum:** MACD, RSI, Bollinger bands\n"
        "- **Value:** position in the 1-year range, P/E vs market median\n"
        "- **Volume:** volume-confirmed breakout, up-day vs down-day volume\n"
        "- **Market:** DSEX trend, and whether the share beats DSEX over 60 days "
        "(only when DSEX history loads)\n\n"
        f"BUY needs a score of about {SCORE_BUY:+d} or more and SELL/AVOID about "
        f"{SCORE_SELL:+d} or less. BUY needs more evidence on purpose. Your own "
        f"rules can override the score: a stop-loss hit, or a gain of "
        f"{TAKE_PROFIT_PCT:.0f}%+ with RSI overbought. A Category Z share never "
        "gets a plain BUY.\n\n"
        "The 'dip' bonuses (oversold RSI, low in the 1-year range, lower Bollinger "
        "band) are switched off while a share is in a clear downtrend, because a "
        "low price can keep falling.")

with st.expander("Where the data comes from"):
    st.markdown(
        "- **DSE through the bdshare library:** prices, history, P/E, DSEX index "
        "history, dividend declarations with record dates, price-sensitive news. "
        "This is the main source.\n"
        "- **StockNow (optional):** an independent price to cross-check against DSE, "
        "plus category (A/B/N/Z/SME), sector and index moves. Its robots.txt is read "
        "first; if it cannot be read or disallows access, StockNow is skipped. "
        "Requests are spaced out and cached.\n"
        "- **AmarStock is not used.** It is a JavaScript app with paid features and "
        "no public data interface, so reading it automatically would break its terms "
        "and could not be tested.\n\n"
        "More sources make the data **more reliable** (errors get caught), not the "
        "future more predictable. No tool can predict prices, and this one has not been "
        "backtested.")

if go:
    try:
        holdings = parse_holdings([ln.strip() for ln in text.splitlines() if ln.strip()])
    except ValueError as exc:
        st.error(f"Could not read your list: {exc}. Use SYMBOL:buy price:quantity, "
                 "for example ARGONDENIM:21.5:1000")
        holdings = []

    if holdings:   # keep the list in the page link, so a bookmark brings it back
        st.query_params["s"] = ",".join(
            f"{h.symbol}" + (f":{h.buy_price:g}" if h.buy_price else "")
            + (f":{h.quantity:g}" if h.quantity else "") for h in holdings)

    cap = float(capital) if capital and capital > 0 else None
    results: list[tuple[Holding, Advice | None, str | None]] = []
    for h in holdings[:10]:
        with st.spinner(f"Checking {h.symbol}..."):
            try:
                results.append((h, run_check(h.symbol, h.buy_price, float(stop_loss), cap,
                                             float(risk_pct), h.quantity, bool(use_stocknow)), None))
            except (BDShareError, ValueError) as exc:
                results.append((h, None, str(exc)))

    ok = [(h, a) for h, a, _ in results if a is not None]
    owned = [(a, h) for h, a in ok if h.buy_price]
    if owned:
        show_portfolio(portfolio_summary(owned))
    missing = [h.symbol for h, a in ok if not h.buy_price]
    if missing and not owned:
        st.info("No buy price entered, so these are fresh-buy checks. Own "
                f"{', '.join(missing)}? Enter it like {missing[0]}:21.5:1000 "
                "(price:quantity) for hold / sell advice. Each share below also has an "
                "'Already own this share?' guide.")
    elif missing:
        st.info(f"No buy price for {', '.join(missing)}: add one (SYMBOL:price:quantity) "
                "to include it in your portfolio and get a personal plan.")
    if saved or holdings:
        st.caption("Tip: bookmark this page. Your list is saved in the link, not on a server. "
                   "Do not share the link, because it contains your buy prices.")

    if len(ok) > 1:
        st.subheader("Summary")
        st.dataframe(pd.DataFrame([{
            "Share": a.symbol, "Price": round(a.price, 2), "Verdict": a.label.split(" (")[0],
            "Score": a.score,
            "Your P/L %": round(a.metrics["pnl_pct"], 1) if "pnl_pct" in a.metrics else None,
            "Stop": round(a.plan.stop, 2) if a.plan else None,
            "Target 1": round(a.plan.target1, 2) if a.plan else None,
            "Warnings": len(a.warnings)} for _, a in ok]),
            hide_index=True, width="stretch")

    for h, advice, error in results:
        st.divider()
        st.header(h.symbol)
        if advice is None:
            st.error(f"{h.symbol}: could not analyse. {error}")
            continue
        company: dict | str | None = None
        if want_company:
            with st.spinner(f"Loading {h.symbol} company data..."):
                try:
                    company = run_company(h.symbol)
                except Exception as exc:  # optional extra: never break the page
                    company = f"Company data is not available right now ({exc})."
        show_share(advice, company)

st.divider()
st.caption("Always check the company's latest EPS, dividend and news before trading.")
