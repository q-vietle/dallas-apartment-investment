import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (FOCUS, OTHER, SERIES, TEXT2, color, fmt_pct, header, load, market_lines, name,
                    style_fig)

header("Supply & Demand", "Building permits, estimated deliveries, employment and their link to rent growth")

mk = load("monthly")
dl = load("deliveries")
ms = load("market_summary")
lag = load("lag_profile")
kern = load("construction_kernel")
ks = load("kernel_stats").iloc[0]
nat = load("pipeline_national")

c1, c2 = st.columns([2, 3])
with c1:
    key = st.selectbox("Market in focus", FOCUS, format_func=name)
with c2:
    keys = st.multiselect("Comparison set", list(ms.key), default=FOCUS, format_func=name)

# ---- supply intensity across markets
st.subheader("New multifamily permits relative to the existing 5+ unit stock")
m = mk[mk.key.isin(keys) & (mk.date >= "2014-01-01")]
fig = market_lines(m, "mf_permits_pct_stock", keys, ".2f", "%", emphasize=key)
st.plotly_chart(style_fig(fig, 380, "12-month 5+ unit permits, % of 5+ stock"), width="stretch")

# ---- permits vs deliveries for selected market
st.subheader(f"{name(key)}: permits are not completions")
p = mk[mk.key == key].set_index("date").permits_5p
d = dl[dl.key == key].set_index("date")
fig = go.Figure()
fig.add_bar(x=p.index, y=p.values, name="5+ unit permits (monthly)", marker_color="#b6d5f8",
            hovertemplate="%{y:,.0f} units")
known = d[~d.known_pipeline_only]
fut = d[d.known_pipeline_only]
fig.add_scatter(x=known.index, y=known.deliveries_5p, name="Estimated completions", mode="lines",
                line=dict(color=color(key) if key in FOCUS else SERIES[0], width=2.5), hovertemplate="%{y:,.0f} units")
fig.add_scatter(x=fut.index, y=fut.deliveries_5p, name="From permits already issued", mode="lines",
                line=dict(color=color(key) if key in FOCUS else SERIES[0], width=2.5, dash="dot"),
                hovertemplate="%{y:,.0f} units")
fig.update_layout(bargap=0.1)
st.plotly_chart(style_fig(fig, 380, "Units per month"), width="stretch")
row = ms.set_index("key").loc[key]
a, b, c, e = st.columns(4)
a.metric("5+ permits, last 12m", f"{row.mf_permits_12m:,.0f}", f"{row.mf_permits_vs_peak:+.0f}% vs peak", delta_color="inverse")
b.metric("Est. completions, last 12m", f"{row.est_deliveries_12m:,.0f}")
c.metric("Est. completions, next 12m", f"{row.est_deliveries_next12:,.0f}", f"{row.est_deliveries_next12_pct:.1f}% of stock", delta_color="off")
e.metric("Jobs added per permitted unit", f"{row.jobs_per_permit:.2f}")
st.caption(
    f"Completions are estimated by convolving monthly 5+ unit permits with a lag kernel fitted to national Census data "
    f"(Survey of Construction, {ks['sample']}): only **{ks.completion_rate:.0%}** of permitted units are completed, "
    f"with a mean lag of **{ks.mean_lag:.0f} months** (R² {ks.r2:.2f}). The ACS cross-check below suggests "
    "permit-based estimates are a lower bound for actual stock growth.")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Permit → completion lag kernel (US, 5+ units)**")
    fig = go.Figure(go.Bar(x=kern.lag, y=100 * kern.weight, marker=dict(color=SERIES[0], cornerradius=3),
                           hovertemplate="%{x} months: %{y:.2f}% of permits<extra></extra>"))
    fig.update_layout(hovermode="closest", bargap=0.15)
    st.plotly_chart(style_fig(fig, 300, "% of permitted units completed", "Months after permit", "%"),
                    width="stretch")
with col2:
    st.markdown("**US 5+ unit pipeline, 12-month sums**")
    n = nat[nat.date >= "2014-01-01"]
    fig = go.Figure()
    for i, (c, lbl) in enumerate([("permits_12m", "Permits"), ("starts_12m", "Starts"), ("compl_12m", "Completions")]):
        fig.add_scatter(x=n.date, y=n[c] / 1000, name=lbl, mode="lines", line=dict(color=SERIES[i], width=2),
                        hovertemplate="%{y:,.0f}k")
    fig.add_scatter(x=n.date, y=n.fitted_compl_12m / 1000, name="Completions fitted from permits", mode="lines",
                    line=dict(color=SERIES[2], width=1.5, dash="dot"), hovertemplate="%{y:,.0f}k")
    st.plotly_chart(style_fig(fig, 300, "Thousand units"), width="stretch")

# ---- lag structure
st.subheader("How long until permits hit rents?")
st.markdown(
    "Pooled regression over 24 metros with market fixed effects: rent growth *k* months ahead on today's "
    "12-month permit intensity (permits as % of 5+ stock), controlling for job growth at the same date. The second "
    "line adds month effects, which compare metros in the same month and remove the national boom and bust. "
    "Bands = 95% CI (standard errors clustered by metro).")
fig = go.Figure()
T975 = 2.07  # 97.5% point of Student's t with 23 degrees of freedom (24 metros)
for beta, se, label, col, fill in (
        (lag.beta_permits, lag.se_market_permits, "Metro effects", SERIES[0], "rgba(37,125,224,0.15)"),
        (lag.beta_permits_month_fe, lag.se_market_permits_month_fe, "Metro and month effects", SERIES[1], "rgba(244,114,48,0.15)")):
    fig.add_scatter(x=np.r_[lag.lead, lag.lead[::-1]], y=np.r_[beta + T975 * se, (beta - T975 * se)[::-1]],
                    fill="toself", fillcolor=fill, line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=lag.lead, y=beta, mode="lines+markers", name=label, line=dict(color=col, width=2), marker=dict(size=8),
                    hovertemplate="lead %{x}m: %{y:.2f}pp<extra></extra>")
fig.update_layout(hovermode="closest")
st.plotly_chart(style_fig(fig, 340, "pp change in y/y rent growth", "Months after permits (lead k)"),
                width="stretch")

corr_cols = [c for c in lag.columns if c.startswith("corr_") and c != "corr_pooled"]
with st.expander("Within-market correlations by lead (permits intensity vs. future rent growth)"):
    t = lag[["lead", "corr_pooled"] + corr_cols].set_index("lead")
    t.columns = ["Pooled (24 metros)"] + [name(c[5:]) for c in corr_cols]
    st.dataframe(t.style.background_gradient(cmap="RdBu", vmin=-0.8, vmax=0.8).format("{:.2f}"),
                 width="stretch")

# ---- demand
st.subheader("Demand: job growth and rent growth")
col1, col2 = st.columns(2)
with col1:
    m = mk[mk.key.isin(keys) & (mk.date >= "2014-01-01")]
    fig = market_lines(m, "emp_yoy", keys, ".1f", "%", emphasize=key)
    st.plotly_chart(style_fig(fig, 340, "Nonfarm employment, % y/y"), width="stretch")
with col2:
    s = mk[(mk.date >= "2016-01-01")].dropna(subset=["emp_yoy", "rent_yoy"])
    s = s[s.date.dt.month == 11]
    fig = go.Figure()
    oth = s[s.key != key]
    fig.add_scatter(x=oth.emp_yoy, y=oth.rent_yoy, mode="markers", name="Other metros (Nov of each year)",
                    marker=dict(color=OTHER, size=8, line=dict(color="white", width=1)),
                    text=[f"{name(k)} {d:%Y}" for k, d in zip(oth.key, oth.date)],
                    hovertemplate="%{text}<br>jobs %{x:.1f}%, rent %{y:.1f}%<extra></extra>")
    sel = s[s.key == key]
    fig.add_scatter(x=sel.emp_yoy, y=sel.rent_yoy, mode="markers+text", name=name(key),
                    marker=dict(color=SERIES[0], size=10, line=dict(color="white", width=2)),
                    text=[f"{d:%y}" for d in sel.date], textposition="top center", textfont=dict(color=TEXT2, size=11),
                    hovertemplate=f"{name(key)} %{{text}}<br>jobs %{{x:.1f}}%, rent %{{y:.1f}}%<extra></extra>")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(style_fig(fig, 340, "Rent growth, % y/y", "Job growth, % y/y"), width="stretch")

st.subheader("What predicts the next 12 months of rent growth?")
dr = load("driver_regression")
labels = {"rent_g12": "Past 12m rent growth (momentum)", "emp_g12": "Job growth, 12m",
          "pipeline_12_23_pct": "Permits issued 12–23m ago (% stock)", "mf_permits_pct": "Permits issued last 12m (% stock)",
          "mortgage_chg12": "Change in 30y mortgage rate, 12m", "unemp_chg12": "Change in unemployment rate, 12m"}
h = st.radio("Horizon", [12, 6], horizontal=True, format_func=lambda x: f"{x} months")
r = dr[dr.horizon == h].copy()
r["label"] = r.variable.map(labels)
r = r.sort_values("coef_per_sd")
fig = go.Figure(go.Bar(x=r.coef_per_sd, y=r.label, orientation="h",
                       error_x=dict(type="data", array=1.96 * r.se, color="#888"),
                       marker=dict(color=[SERIES[0] if v > 0 else SERIES[7] for v in r.coef_per_sd], cornerradius=4),
                       hovertemplate="%{y}: %{x:.2f}pp per 1 s.d.<extra></extra>"))
fig.update_layout(hovermode="closest", bargap=0.35)
st.plotly_chart(style_fig(fig, 320, None, f"pp of {h}m rent growth per 1 s.d. of driver (95% CI)"), width="stretch")
st.caption(f"Panel regression with market fixed effects, real-time (publication-lagged) data, 24 metros, "
           f"within R² {r.r2_within.iloc[0]:.2f}. Momentum and the delivery pipeline dominate; once momentum is "
           "controlled for, faster job growth has *not* predicted faster future rent growth in this 2016–2026 sample "
           "(the 2021–22 boom and bust sit inside it).")

with st.expander("ACS cross-check: estimated deliveries vs. change in ACS 5+ unit stock"):
    a = load("acs_check")
    a = a[a.key.isin(keys)].copy()
    a["ratio"] = a.acs_change_5p / a.est_deliveries
    a["Market"] = a.key.map(name)
    st.dataframe(a[["Market", "year", "stock_5p", "acs_change_5p", "est_deliveries", "ratio"]]
                 .rename(columns={"year": "ACS year", "stock_5p": "5+ stock", "acs_change_5p": "ACS change",
                                  "est_deliveries": "Permit-based est.", "ratio": "ACS / est."})
                 .style.format({"5+ stock": "{:,.0f}", "ACS change": "{:,.0f}", "Permit-based est.": "{:,.0f}",
                                "ACS / est.": "{:.2f}"}), width="stretch", hide_index=True)
    st.caption("ACS 1-year estimates carry sampling error (margins of ±5–10k units for large metros), so single-year "
               "changes are noisy. Across metros ACS growth runs above permit-based estimates, so treat the latter "
               "as a floor.")
