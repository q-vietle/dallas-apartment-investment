"""Apartment market research dashboard - entry point.

Run:  streamlit run dashboard/app.py
"""
import streamlit as st

st.set_page_config(page_title="Sun Belt Apartment Research", layout="wide")

pages = {
    "": [st.Page("pages/price_vs_value.py", title="Price vs. Value", default=True)],
    "Detailed analysis": [
        st.Page("pages/market_overview.py", title="Market Overview"),
        st.Page("pages/supply_demand.py", title="Supply & Demand"),
        st.Page("pages/forecast_risk.py", title="Forecast & Risk"),
        st.Page("pages/investment_simulator.py", title="Investment Simulator"),
    ],
}
nav = st.navigation(pages)

from common import load, source_label  # noqa: E402

with st.sidebar:
    st.markdown("**Dallas–Fort Worth vs. Sun Belt peers**")
    st.caption("Austin · Houston · Atlanta · Phoenix · Charlotte, plus 18 metros used to train the pooled models.")
    ms = load("market_summary")
    st.caption(f"Rents through {ms.rent_month.max():%b %Y} · permits through {ms.permits_month.max():%b %Y} · "
               f"jobs through {ms.emp_month.max():%b %Y}")
    st.caption(f"Data source: {source_label()}")
nav.run()
