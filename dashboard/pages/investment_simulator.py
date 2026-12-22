from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BAD, GOOD, SERIES, TEXT2, fmt_money, header, load, style_fig
from src import underwriting as uw

header("Investment Simulator", "200-unit Dallas apartment complex — adjust the deal and see returns, "
       "with rent-forecast uncertainty carried into the cash flows")


@st.cache_data(show_spinner=False)
def inputs():
    mk = load("monthly")
    fc = load("forecast_latest")
    bt = load("backtest")
    return uw.rent_process("DAL", mk), uw.forecast_inputs("DAL", "ensemble", fc, bt)


proc, fin = inputs()
base = uw.Deal()

with st.form("deal"):
    st.markdown("**Deal inputs** (defaults = the assumptions of the case study)")
    c = st.columns(4)
    price = c[0].number_input("Purchase price ($M)", 20.0, 60.0, base.price / 1e6, 0.25)
    rent = c[1].number_input("In-place rent ($/unit/month)", 1000, 2500, int(base.rent), 25)
    occ = c[2].slider("Occupancy", 0.80, 0.98, base.occupancy, 0.005, format="%.3f")
    exit_cap = c[3].slider("Exit cap rate", 0.045, 0.085, round(base.going_in_cap() + base.exit_cap_spread, 4), 0.0025,
                           format="%.4f")
    c = st.columns(4)
    opex = c[0].slider("Opex ratio (of EGI)", 0.30, 0.50, base.opex_ratio, 0.01)
    ltv = c[1].slider("Loan-to-value", 0.0, 0.75, base.ltv, 0.05)
    rate = c[2].slider("Loan rate (fixed, 30y amort.)", 0.045, 0.085, base.loan_rate, 0.0025, format="%.4f")
    hurdle = c[3].slider("Levered hurdle rate", 0.06, 0.16, base.hurdle, 0.01)
    c = st.columns(4)
    g1 = c[0].number_input("Year-1 rent growth (%)", -10.0, 10.0, round(float(np.expm1(fin["point_log"] / 100) * 100), 2), 0.25,
                           help="Default = ensemble 12-month forecast for Dallas")
    glr = c[1].number_input("Long-run rent growth (%)", -2.0, 6.0, round(proc["mu"] * 100, 2), 0.25,
                            help="Default = Dallas 2016–2026 average; years 2–5 converge to it (AR(1))")
    expg = c[2].number_input("Expense growth (%)", 0.0, 8.0, base.expense_growth * 100, 0.25)
    mc_on = c[3].toggle("Run Monte Carlo (5,000 paths)", value=True)
    st.form_submit_button("Update", type="primary")

deal = replace(base, price=price * 1e6, rent=float(rent), occupancy=occ, opex_ratio=opex, ltv=ltv, loan_rate=rate,
               hurdle=hurdle, expense_growth=expg / 100, exit_cap=exit_cap)
p = dict(proc, mu=np.log1p(glr / 100))
path = uw.base_paths(deal, p, fin, g1_log=100 * np.log1p(g1 / 100))
res = uw.run(deal, g=path)
v = {k: float(a[0]) for k, a in res.items() if not k.startswith("_")}


def irr_txt(x):
    return "equity lost" if x <= -0.98 else f"{x:.1%}"


st.subheader("Base case")
t = st.columns(4)
t[0].metric("NOI, year 1", fmt_money(v["noi_y1"], 2))
t[1].metric("Going-in cap rate", f"{v['going_in_cap']:.2%}")
t[2].metric("Levered IRR", irr_txt(v["irr_levered"]), f"{(v['irr_levered'] - hurdle) * 100:+.1f}pp vs hurdle",
            delta_color="normal")
t[3].metric("Unlevered IRR", irr_txt(v["irr_unlevered"]))
t = st.columns(4)
t[0].metric(f"NPV @ {hurdle:.0%} (levered)", fmt_money(v["npv_levered"], 2))
t[1].metric("DSCR, year 1", f"{v['dscr_y1']:.2f}x", f"{v['dscr_y1'] - 1.25:+.2f}x vs 1.25x lender minimum")
t[2].metric("Equity multiple", f"{v['equity_multiple']:.2f}x")
t[3].metric("Break-even occupancy", f"{v['breakeven_occ']:.1%}", f"{(occ - v['breakeven_occ']) * 100:.1f}pp cushion",
            delta_color="off")
k = uw.loan_constant(rate, deal.amort_years)
lev_note = ("**Negative leverage:** the going-in cap rate is below the loan constant "
            f"({v['going_in_cap']:.2%} vs {k:.2%}), so each borrowed dollar lowers the cash yield on equity."
            if v["going_in_cap"] < k else
            f"Positive leverage: going-in cap {v['going_in_cap']:.2%} exceeds the loan constant {k:.2%}.")
st.markdown(lev_note + f" DCF value of the property at a {uw.UNLEV_DISCOUNT:.1%} unlevered discount rate: "
            f"**{fmt_money(v['dcf_value'], 1)}**.")


def solve(target):
    return uw.max_price(replace(deal, exit_cap=exit_cap), lambda d: uw.run(d, g=path)["irr_levered"][0] - target)


mp = solve(hurdle)
st.info(f"Maximum price for a **{hurdle:.0%}** levered IRR under these inputs: **{fmt_money(mp, 2)}** "
        f"(${mp / deal.units:,.0f}/unit, {deal.going_in_noi() / mp:.2%} going-in cap)."
        if not np.isnan(mp) else "No price in $15–60M reaches the hurdle under these inputs.")

with st.expander("Annual cash flows (base case)", expanded=False):
    cf = uw.cashflow_table(deal, res)
    money = [r for r in cf.index if r not in ("Occupancy", "DSCR", "Avg monthly rent")]
    show = cf.copy().astype(object)
    for r in cf.index:
        for c_ in cf.columns:
            x = cf.loc[r, c_]
            show.loc[r, c_] = ("" if pd.isna(x) else f"{x:.1%}" if r == "Occupancy" else f"{x:.2f}x" if r == "DSCR"
                               else f"${x:,.0f}")
    st.dataframe(show, width="stretch")
    st.caption("Year 6 is used only for the forward NOI that sets the sale price. Rent growth path: " +
               ", ".join(f"Y{i + 1} {g:+.1%}" for i, g in enumerate(path[:deal.hold_years])))

# ---- Monte Carlo
if mc_on:
    st.subheader("Uncertainty: Monte Carlo of the hold period")
    st.markdown(
        "Year-1 rent growth = the forecast plus a bootstrapped draw of the ensemble's **real-time 12-month "
        "forecast errors** (last 60 backtest origins). Years 2–5 follow an AR(1) fitted to annual rent growth "
        f"in 24 metros (ρ = {proc['rho']:.2f}, σ = {proc['sigma']:.1%}). Occupancy moves with rent shocks "
        "(0.35pp per 1pp of rent growth surprise, ±1pp noise); exit cap ±50bp, rising when late-hold rent growth "
        "is weak; expense growth ±1pp. The settings for occupancy, exit cap and expenses are assumptions set by hand.")
    mc = uw.simulate(deal, n=5000, proc=p, fin=dict(fin, point_log=100 * np.log1p(g1 / 100)))
    irr_ = mc["irr_levered"]
    q = np.nanquantile(irr_, [0.1, 0.5, 0.9])
    t = st.columns(4)
    t[0].metric(f"P(IRR ≥ {hurdle:.0%})", f"{np.mean(irr_ >= hurdle):.0%}")
    t[1].metric("Median levered IRR", irr_txt(q[1]))
    t[2].metric("10th–90th pct IRR", f"{irr_txt(q[0])} to {irr_txt(q[2])}")
    st.caption(f"{np.mean(irr_ <= -0.4):.0%} of paths lose 40% or more of equity per year (left-most bar).")
    t[3].metric("P(DSCR < 1.0 in any year)", f"{np.mean(mc['dscr_min'] < 1):.0%}")
    x = np.clip(irr_ * 100, -40, 50)
    fig = go.Figure(go.Histogram(x=x, nbinsx=60, marker=dict(color=SERIES[0], line=dict(color="white", width=1)),
                                 hovertemplate="IRR %{x}%: %{y} paths<extra></extra>"))
    fig.add_vline(x=hurdle * 100, line_dash="dash", line_color=TEXT2, annotation_text=f"hurdle {hurdle:.0%}",
                  annotation_font_color=TEXT2)
    fig.add_vline(x=v["irr_levered"] * 100, line_color="#191919", annotation_text="base case",
                  annotation_position="top left", annotation_font_color=TEXT2)
    fig.update_layout(hovermode="closest", bargap=0.02)
    st.plotly_chart(style_fig(fig, 320, "Paths", "Levered IRR, % (clipped at −40% / +50%)"), width="stretch")

# ---- scenarios & grid
st.subheader("Scenarios (asking price of $38M, default assumptions)")
sc = load("uw_scenarios")
s = sc[["scenario", "rent_growth_y1", "rent_growth_avg", "occupancy", "opex_ratio", "exit_cap", "irr_levered",
        "irr_unlevered", "npv_levered", "equity_multiple", "dscr_y1", "breakeven_occ"]].copy()
s["irr_levered"] = s.irr_levered.map(irr_txt)
s.columns = ["Scenario", "Rent g Y1", "Rent g avg", "Occupancy", "Opex ratio", "Exit cap", "Levered IRR",
             "Unlevered IRR", "NPV @10%", "Equity multiple", "DSCR Y1", "Break-even occ."]
st.dataframe(s.set_index("Scenario").style.format({
    "Rent g Y1": "{:+.1%}", "Rent g avg": "{:+.1%}", "Occupancy": "{:.0%}", "Opex ratio": "{:.0%}",
    "Exit cap": "{:.2%}", "Unlevered IRR": "{:.1%}", "NPV @10%": lambda x: fmt_money(x, 2), "Equity multiple": "{:.2f}x",
    "DSCR Y1": "{:.2f}x", "Break-even occ.": "{:.1%}"}), width="stretch")

st.markdown("**Levered IRR by occupancy and exit cap rate (current inputs)**")
gi = deal.going_in_cap()
occs = np.round(np.arange(0.86, 0.975, 0.01), 3)
caps = np.round(np.arange(gi - 0.005, gi + 0.0176, 0.0025), 4)
Z = np.array([[uw.run(deal, g=path, occ=np.full(deal.hold_years + 1, o), exit_cap=np.array([c]))["irr_levered"][0]
               for c in caps] for o in occs])
fig = go.Figure(go.Heatmap(
    z=np.clip(Z * 100, hurdle * 100 - 30, hurdle * 100 + 30), x=caps * 100, y=occs * 100, zmid=hurdle * 100,
    zmin=hurdle * 100 - 30, zmax=hurdle * 100 + 30,
    colorscale=[[0, "#c2393a"], [0.5, "#efefef"], [1, "#1b64be"]],
    text=[[("loss" if z <= -0.98 else f"{z:.0%}") for z in row] for row in Z], texttemplate="%{text}",
    textfont=dict(size=11), hovertemplate="occupancy %{y}, exit cap %{x}: %{text}<extra></extra>",
    colorbar=dict(title="IRR %", ticksuffix="%")))
fig.update_layout(hovermode="closest")
fig.update_xaxes(ticksuffix="%", tickvals=caps * 100, tickformat=".2f")
fig.update_yaxes(ticksuffix="%", tickvals=occs * 100, tickformat=".0f", zeroline=False)
st.plotly_chart(style_fig(fig, 420, "Occupancy (all years)", "Exit cap rate"), width="stretch")
st.caption(f"Color midpoint = hurdle ({hurdle:.0%}); blue cells beat it, red cells fall short.")

tor = load("uw_tornado")
with st.expander("Sensitivity tornado (asking price of $38M, default assumptions)"):
    tor = tor.sort_values("range")
    fig = go.Figure()
    fig.add_bar(y=tor.driver, x=100 * (tor.irr_adverse - tor.base), base=100 * tor.base, orientation="h",
                name="Adverse", marker=dict(color=BAD, cornerradius=3), hovertemplate="%{y}: adverse<extra></extra>")
    fig.add_bar(y=tor.driver, x=100 * (tor.irr_favorable - tor.base), base=100 * tor.base, orientation="h",
                name="Favorable", marker=dict(color=GOOD, cornerradius=3), hovertemplate="%{y}: favorable<extra></extra>")
    fig.update_layout(barmode="overlay", hovermode="closest", bargap=0.35)
    fig.update_xaxes(ticksuffix="%", title="Levered IRR")
    st.plotly_chart(style_fig(fig, 360), width="stretch")
