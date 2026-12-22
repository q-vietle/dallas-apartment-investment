import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import FOCUS, SERIES, TEXT2, color, header, load, name, style_fig

header("Forecast & Risk", "6- and 12-month multifamily rent growth forecasts, intervals and rolling-origin backtest")

fc = load("forecast_latest")
bt = load("backtest")
met = load("backtest_metrics")
mk = load("monthly")

MODEL_NAMES = {"hist_mean": "Historical mean", "arima": "ARIMA", "panel_fe": "Panel FE regression",
               "rf": "Random Forest", "xgb": "XGBoost", "ensemble": "Ensemble (ARIMA+FE+RF+XGB)"}
SLOT = {"hist_mean": "#8c8c8c", "arima": SERIES[1], "panel_fe": SERIES[2], "rf": SERIES[3], "xgb": SERIES[4],
        "ensemble": SERIES[0]}

c1, c2, c3 = st.columns(3)
with c1:
    model = st.selectbox("Model", list(MODEL_NAMES), index=5, format_func=MODEL_NAMES.get)
with c2:
    h = st.radio("Horizon", [12, 6], horizontal=True, format_func=lambda x: f"{x} months")
with c3:
    itype = st.radio("Interval", ["Conformal (calibrated)", "Model-native"], horizontal=True)
lo_col, hi_col = ("lo_conf", "hi_conf") if itype.startswith("Conf") else ("lo_native", "hi_native")

anchor = pd.Timestamp(fc.anchor.iloc[0])
target = anchor + pd.DateOffset(months=h)
st.subheader(f"Forecast: cumulative rent growth {anchor:%b %Y} → {target:%b %Y}")
f = fc[(fc.model == model) & (fc.horizon == h)].set_index("key").loc[FOCUS].reset_index()
if model == "ensemble" and lo_col == "lo_native":
    st.info("The ensemble has no native interval; showing conformal intervals.")
    lo_col, hi_col = "lo_conf", "hi_conf"
fig = go.Figure()
for i, r in f.iterrows():
    fig.add_scatter(x=[r[lo_col], r[hi_col]], y=[name(r.key)] * 2, mode="lines",
                    line=dict(color=color(r.key), width=6), opacity=0.35, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[r.pred], y=[name(r.key)], mode="markers+text", marker=dict(color=color(r.key), size=13,
                    line=dict(color="white", width=2)), text=[f"{r.pred + 0:+.1f}%".replace("-0.0", "0.0").replace("+0.0", "0.0")], textposition="top center",
                    textfont=dict(color=TEXT2), showlegend=False,
                    hovertemplate=f"{name(r.key)}: %{{x:.1f}}% (80%: {r[lo_col]:.1f} to {r[hi_col]:.1f})<extra></extra>")
fig.add_vline(x=0, line_color="#c8c8c8")
fig.update_layout(hovermode="closest")
fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor="#e6e6e6", title=f"{h}-month log rent growth (point and 80% interval)")
st.plotly_chart(style_fig(fig, 320), width="stretch")

with st.expander("All models, all markets"):
    t = fc[fc.horizon == h].pivot_table(index="key", columns="model", values="pred").loc[FOCUS]
    t.index = [name(k) for k in t.index]
    t.columns = [MODEL_NAMES[c] for c in t.columns]
    st.dataframe(t.style.format("{:+.2f}%"), width="stretch")

# ---- Dallas fan chart
key = st.selectbox("Market for history + forecast", FOCUS, format_func=name)
hist = mk[(mk.key == key) & (mk.date >= "2019-01-01")].dropna(subset=["zori_mf"])
z0 = hist.set_index("date").zori_mf.loc[anchor]
fig = go.Figure()
fig.add_scatter(x=hist.date, y=hist.zori_mf, name="ZORI multifamily", mode="lines",
                line=dict(color=color(key), width=2.5), hovertemplate="$%{y:,.0f}")
for hh, op in [(6, 0.25), (12, 0.18)]:
    r = fc[(fc.model == model) & (fc.horizon == hh) & (fc.key == key)].iloc[0]
    lo, hi = (r.lo_conf, r.hi_conf) if lo_col == "lo_conf" or model == "ensemble" else (r.lo_native, r.hi_native)
    t1 = anchor + pd.DateOffset(months=hh)
    fig.add_scatter(x=[anchor, t1, t1, anchor], y=[z0, z0 * np.exp(hi / 100), z0 * np.exp(lo / 100), z0],
                    fill="toself", fillcolor=f"rgba(37,125,224,{op})", line=dict(width=0), hoverinfo="skip", mode="lines",
                    name=f"{hh}m 80% interval")
    fig.add_scatter(x=[anchor, t1], y=[z0, z0 * np.exp(r.pred / 100)], mode="lines+markers",
                    line=dict(color=color(key), dash="dot", width=2), marker=dict(size=8), name=f"{hh}m forecast",
                    hovertemplate="$%{y:,.0f}")
st.plotly_chart(style_fig(fig, 380, "$ per month"), width="stretch")

# ---- backtest scoreboard
st.subheader("Rolling-origin backtest (forecast origins Jan 2018 →, six focus markets)")
st.markdown(
    "Each month from Jan 2018 the models are refit using only data that had been **published** by then "
    "(rents with a 1-month lag, metro permits 2 months, CES jobs 1 month, LAUS unemployment 2 months, ACS stock "
    "from each September). A training row enters only after its own outcome was observable. "
    "Skill = 1 − MSE / MSE(historical mean); DM p = Diebold–Mariano test with the Harvey–Leybourne–Newbold "
    "small-sample correction, against the historical mean and against no change in rents.")
mt = met[met.horizon == h].copy()
mt["Model"] = mt.model.map(MODEL_NAMES)
mt = mt.sort_values("rmse")
show = mt[["Model", "n", "rmse", "mae", "bias", "skill_vs_hist", "dm_p_vs_hist", "dm_p_vs_no_change", "direction_hit",
           "cov_native", "cov_conf", "width_native", "width_conf", "iscore_native", "iscore_conf"]]
show.columns = ["Model", "N", "RMSE (pp)", "MAE (pp)", "Bias (pp)", "Skill", "DM p, hist. mean", "DM p, no change", "Direction hit",
                "Coverage native", "Coverage conformal", "Width native", "Width conformal",
                "Interval score native", "Interval score conformal"]
fmts = {"RMSE (pp)": "{:.2f}", "MAE (pp)": "{:.2f}", "Bias (pp)": "{:+.2f}", "Skill": "{:+.0%}", "DM p, hist. mean": "{:.3f}", "DM p, no change": "{:.3f}",
        "Direction hit": "{:.0%}", "Coverage native": "{:.0%}", "Coverage conformal": "{:.0%}",
        "Width native": "{:.1f}", "Width conformal": "{:.1f}", "Interval score native": "{:.1f}",
        "Interval score conformal": "{:.1f}"}
show = show.set_index("Model")
for c_, f_ in fmts.items():  # strings, so missing values render as "–" rather than "None"
    show[c_] = [("–" if pd.isna(x) else f_.format(x)) for x in show[c_]]
st.dataframe(show, width="stretch")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Do 80% intervals contain 80% of outcomes?**")
    fig = go.Figure()
    fig.add_bar(x=mt.Model, y=100 * mt.cov_native, name="Model-native", marker=dict(color="#9dc8f7", cornerradius=4))
    fig.add_bar(x=mt.Model, y=100 * mt.cov_conf, name="Conformal (real-time)", marker=dict(color=SERIES[0], cornerradius=4))
    fig.add_hline(y=80, line_dash="dash", line_color="#666", annotation_text="nominal 80%",
                  annotation_font_color=TEXT2)
    fig.update_layout(barmode="group", hovermode="x", bargap=0.3, bargroupgap=0.08)
    st.plotly_chart(style_fig(fig, 340, "Empirical coverage", ysuffix="%"), width="stretch")
with col2:
    st.markdown("**Error by period (RMSE, pp)**")
    bm = load("backtest_by_market")
    per = bm[(bm.horizon == h) & bm.key.str.startswith("period:")].copy()
    per["period"] = per.key.str.replace("period:", "")
    fig = go.Figure()
    for m_ in ["hist_mean", "arima", "panel_fe", "rf", "xgb", "ensemble"]:
        g = per[per.model == m_]
        fig.add_bar(x=g.period, y=g.rmse, name=MODEL_NAMES[m_], marker=dict(color=SLOT[m_], cornerradius=3))
    fig.update_layout(barmode="group", hovermode="x", bargap=0.25, bargroupgap=0.06)
    st.plotly_chart(style_fig(fig, 340, "RMSE, pp"), width="stretch")

st.markdown(f"**Historical performance: {MODEL_NAMES[model]}, {name(key)}, {h}-month horizon**")
g = bt[(bt.model == model) & (bt.horizon == h) & (bt.key == key)].sort_values("origin")
lo, hi = ("lo_conf", "hi_conf") if (lo_col == "lo_conf" or model == "ensemble") else ("lo_native", "hi_native")
fig = go.Figure()
gi = g.dropna(subset=[lo])
fig.add_scatter(x=np.r_[gi.origin, gi.origin[::-1]], y=np.r_[gi[hi], gi[lo][::-1]], fill="toself", mode="lines",
                fillcolor="rgba(37,125,224,0.15)", line=dict(width=0), name="80% interval", hoverinfo="skip")
fig.add_scatter(x=g.origin, y=g.pred, name="Forecast", mode="lines", line=dict(color=SERIES[0], width=2),
                hovertemplate="%{y:.1f}%")
fig.add_scatter(x=g.origin, y=g.actual, name="Realized", mode="lines", line=dict(color="#191919", width=2),
                hovertemplate="%{y:.1f}%")
st.plotly_chart(style_fig(fig, 360, f"{h}m rent growth from forecast origin, %", "Forecast origin"),
                width="stretch")
cov = ((gi.actual >= gi[lo]) & (gi.actual <= gi[hi])).mean()
st.caption(f"{name(key)}: RMSE {np.sqrt((g.error ** 2).mean()):.2f}pp over {len(g)} origins; "
           f"{cov:.0%} of outcomes inside the interval.")

imp = load("feature_importance")
with st.expander("What the tree models rely on (feature importance at the latest refit)"):
    i = imp[(imp.horizon == h)].pivot_table(index="feature", columns="model", values="importance")
    i = i.sort_values("xgb", ascending=False)
    st.dataframe(i.style.format("{:.3f}").bar(color="#9dc8f7"), width="stretch")
