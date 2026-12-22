import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import FOCUS, MARKET_COLOR, color, fmt_pct, header, load, market_lines, name, style_fig

header("Market Overview", "Multifamily rent (Zillow ZORI, multifamily) across Dallas–Fort Worth and its peers")

mk = load("monthly")
ms = load("market_summary")

c1, c2, c3 = st.columns([3, 2, 2])
with c1:
    keys = st.multiselect("Markets", options=list(ms.key), default=FOCUS, format_func=name)
with c2:
    start = st.select_slider("From", options=list(range(2016, 2027)), value=2016)
with c3:
    view = st.radio("Rent view", ["Year-over-year growth", "Index (Dec 2019 = 100)", "Level ($/month)"], horizontal=False)
if not keys:
    st.info("Pick at least one market.")
    st.stop()

# ---- headline tiles for Dallas
d = ms.set_index("key").loc["DAL"]
st.subheader("Dallas–Fort Worth today")
t = st.columns(6)
t[0].metric("Multifamily rent", f"${d.zori_mf:,.0f}", fmt_pct(d.rent_yoy, sign=True) + " y/y", delta_color="off")
t[1].metric("vs. 2022 peak", fmt_pct(d.rent_vs_peak, sign=True))
t[2].metric("3-yr rent CAGR", fmt_pct(d.rent_cagr_3y, sign=True))
t[3].metric("MF permits, 12m", f"{d.mf_permits_12m:,.0f}", f"{d.mf_permits_pct_stock:.1f}% of 5+ stock", delta_color="off")
t[4].metric("Job growth y/y", fmt_pct(d.emp_yoy, sign=True), f"{d.jobs_added_12m:,.0f} jobs", delta_color="off")
t[5].metric(f"Rental vacancy (ACS {d.acs_year})", fmt_pct(d.rental_vacancy))

# ---- rent chart
m = mk[mk.key.isin(keys) & (mk.date >= f"{start}-01-01")].copy()
if view.startswith("Index"):
    base = mk[mk.date == "2019-12-01"].set_index("key").zori_mf
    m["val"] = 100 * m.zori_mf / m.key.map(base)
    fig = market_lines(m, "val", keys, ".1f")
    ytitle = "Index, Dec 2019 = 100"
elif view.startswith("Level"):
    m["val"] = m.zori_mf
    fig = market_lines(m, "val", keys, ",.0f")
    ytitle = "$ per month"
else:
    m["val"] = m.rent_yoy
    fig = market_lines(m, "val", keys, ".1f", "%")
    ytitle = "Rent growth, % y/y"
st.plotly_chart(style_fig(fig, 420, ytitle), width="stretch")
st.caption("ZORI multifamily is a smoothed, repeat-rent index of asking rents for units in 5+ unit buildings. "
           "Growth rates are log changes.")

# ---- cross-market comparison bars
st.subheader("Where each market stands")
metric = st.radio("Compare by", ["Rent vs. 2022 peak", "Rent growth y/y", "Rent vs. Dec 2019",
                                 "Rent-to-income ratio"], horizontal=True)
col = {"Rent vs. 2022 peak": "rent_vs_peak", "Rent growth y/y": "rent_yoy",
       "Rent vs. Dec 2019": "rent_vs_2019", "Rent-to-income ratio": "rent_to_income"}[metric]
b = ms[ms.key.isin(keys)].sort_values(col)
fig = go.Figure(go.Bar(
    x=b[col], y=[name(k) for k in b.key], orientation="h",
    marker=dict(color=[color(k) for k in b.key], cornerradius=4),
    text=[f"{v:+.1f}%" if col != "rent_to_income" else f"{v:.1f}%" for v in b[col]],
    textposition="outside", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
fig.update_layout(hovermode="closest", bargap=0.35)
fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor="#e6e6e6")
st.plotly_chart(style_fig(fig, 60 + 34 * len(b)), width="stretch")

# ---- table
st.subheader("Market scorecard")
tbl = ms[ms.key.isin(keys)][["name", "zori_mf", "rent_yoy", "rent_cagr_3y", "rent_vs_peak", "rent_vs_2019",
                              "mf_permits_pct_stock", "est_deliveries_next12_pct", "emp_yoy", "emp_cagr_5y",
                              "jobs_per_permit", "unemp", "rental_vacancy", "median_hh_income", "rent_to_income"]]
tbl.columns = ["Market", "MF rent $", "Rent y/y %", "Rent 3y CAGR %", "vs peak %", "vs 2019 %",
               "MF permits 12m % stock", "Est. deliveries next 12m % stock", "Jobs y/y %", "Jobs 5y CAGR %",
               "Jobs per permit", "Unemp. %", "Rental vacancy %", "Median HH income", "Rent/income %"]
st.dataframe(tbl.set_index("Market").style.format({
    "MF rent $": "${:,.0f}", "Median HH income": "${:,.0f}", "Jobs per permit": "{:.2f}"}, precision=1),
    width="stretch")
st.caption("Deliveries are estimated from permits with a national permit→completion lag kernel (see Supply & Demand). "
           "Vacancy, income and stock are ACS 1-year estimates.")
