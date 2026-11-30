"""app.py - web page for share_advisor (Streamlit).

Deploy for free on Streamlit Community Cloud (see the steps in chat), then
open the link in any browser. Nothing is installed on your own computer.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from bdshare import BDShareError

from share_advisor import (SCORE_BUY, SCORE_SELL, STOP_LOSS_PCT, Advice,
                           analyze_symbol, parse_targets)

st.set_page_config(page_title="DSE Share Advisor", page_icon="📈", layout="centered")


@st.cache_data(ttl=300, show_spinner=False)
def run_check(symbol: str, buy_price: float | None, stop_loss: float) -> Advice:
    """Cache for 5 minutes so repeat clicks don't hammer the DSE site."""
    return analyze_symbol(symbol, buy_price, stop_loss)


def show_advice(a: Advice) -> None:
    # Colour-coded verdict
    verdict = f"{a.symbol}: {a.label}"
    if a.action == "BUY":
        st.success(verdict)
    elif a.action == "SELL":
        st.error(verdict)
    else:
        st.warning(verdict)

    cols = st.columns(3)
    cols[0].metric("Price (BDT)", f"{a.price:.2f}")
    cols[1].metric("Score", f"{a.score:+d}", help=f"BUY >= {SCORE_BUY:+d}, SELL <= {SCORE_SELL:+d}")
    if "pnl_pct" in a.metrics:
        cols[2].metric("Your P/L", f"{a.metrics['pnl_pct']:+.1f}%")

    for w in a.warnings:
        st.warning(w, icon="⚠️")

    st.subheader("Why")
    st.dataframe(
        pd.DataFrame([{"Check": s.name, "Points": s.points, "Detail": s.note}
                      for s in a.signals]),
        hide_index=True, width="stretch",
    )

    if a.history is not None and len(a.history) > 0:
        chart = pd.DataFrame({"Close": a.history["close"]})
        chart["50-day avg"] = a.history["close"].rolling(50).mean()
        st.line_chart(chart)


st.title("📈 DSE Share Advisor")
st.caption("Rule-based BUY / HOLD / SELL check. No AI. Educational, not financial advice.")

with st.form("check"):
    text = st.text_area(
        "Shares (one per line). Add your buy price after a colon, e.g. ARGONDENIM:21.5",
        value="ARGONDENIM\nSQURPHARMA", height=100,
    )
    stop_loss = st.slider("Stop-loss % below your buy price", 3, 20, int(STOP_LOSS_PCT))
    go = st.form_submit_button("Check shares", type="primary")

if go:
    try:
        targets = parse_targets([ln.strip() for ln in text.splitlines() if ln.strip()])
    except ValueError:
        st.error("Could not read a buy price. Use the form SYMBOL:21.5")
        targets = []

    for symbol, buy_price in targets[:10]:
        st.divider()
        with st.spinner(f"Checking {symbol}..."):
            try:
                show_advice(run_check(symbol, buy_price, float(stop_loss)))
            except (BDShareError, ValueError) as exc:
                st.error(f"{symbol}: could not analyse. {exc}")

st.divider()
st.caption("Always check the company's latest EPS, dividend and news before trading.")
