"""Price vs. value: is the asking price high or low compared with what the property is worth?"""
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import OTHER, SERIES, TEXT, fmt_money, header, load, style_fig
from src import underwriting as uw

BLUE = SERIES[0]
BASE = uw.Deal()
RESALE_YIELD = BASE.going_in_cap() + BASE.exit_cap_spread   # held fixed, so a lower price does not lift the resale value

header("Is the asking price too high?",
       "200-unit apartment complex in Dallas–Fort Worth. Value = the most a buyer can pay and still earn the "
       "return they require, estimated across 10,000 simulated futures for rents, occupancy, costs and resale price.")


@st.cache_data(show_spinner=False)
def inputs():
    return (uw.rent_process("DAL", load("monthly")),
            uw.forecast_inputs("DAL", "ensemble", load("forecast_latest"), load("backtest")))


@st.cache_data(show_spinner="Simulating 10,000 futures …")
def values(rent: float, required: float) -> np.ndarray:
    proc, fin = inputs()
    return uw.value_distribution(replace(BASE, rent=rent), proc, fin, n=10_000, hurdle=required,
                                 exit_cap=RESALE_YIELD) / 1e6


@st.cache_data(show_spinner="Re-estimating the value at other rent levels …")
def value_by_rent(required: float) -> pd.DataFrame:
    proc, fin = inputs()
    rows = []
    for r in range(1400, 1901, 50):
        v = uw.value_distribution(replace(BASE, rent=float(r)), proc, fin, n=2_000, hurdle=required,
                                  exit_cap=RESALE_YIELD, lo=13e6, hi=67e6, step=3e6) / 1e6
        rows.append(dict(rent=r, p25=np.percentile(v, 25), p50=np.median(v), p75=np.percentile(v, 75)))
    return pd.DataFrame(rows)


def m(x):  # $ million, one decimal
    return fmt_money(x * 1e6, 1)


def pc(x, d=1):  # percent without "-0.0"
    t = f"{x:.{d}f}"
    return ("0.0" if float(t) == 0 else t.replace("-", "−")) + "%"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


with st.form("inputs"):
    c = st.columns(3)
    price = c[0].number_input("Asking price ($ million)", 20.0, 60.0, BASE.price / 1e6, 0.5)
    rent = c[1].number_input("Rent collected today ($ per unit per month)", 1300, 1900, int(BASE.rent), 25)
    required = c[2].slider("Return the buyer requires (% a year)", 6, 14, int(round(BASE.hurdle * 100)), 1) / 100
    st.form_submit_button("Update", type="primary")

v = values(float(rent), required)
p10, p25, med, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
p_worth = float(np.mean(v >= price))
gap = price / med - 1

t = st.columns(4)
t[0].metric("Asking price", m(price))
t[1].metric("Estimated value (median)", m(med))
t[2].metric("Asking price vs. median value", f"{gap:+.0%}".replace("-", "−"))
t[3].metric("Chance it is worth the asking price", f"{p_worth:.0%}")

pctile = 100 * (1 - p_worth)
detail = (f"{m(price)} sits at the {ordinal(round(pctile))} percentile of the estimated value distribution "
          f"(median {m(med)}, middle half {m(p25)} to {m(p75)}).")
if pctile >= 60:
    st.error(f"**The asking price is high.** {detail}", icon="🔺")
elif pctile <= 40:
    st.success(f"**The asking price is low.** {detail}", icon="🔻")
else:
    st.warning(f"**The asking price is close to the estimated value.** {detail}", icon="➖")

# ----------------------------------------------------------------------------- value distribution
st.subheader("Distribution of the property's value")
lo = min(np.floor(np.percentile(v, 0.5) * 2) / 2, np.floor(price * 2) / 2 - 1)
hi = max(np.ceil(np.percentile(v, 99.5) * 2) / 2, np.ceil(price * 2) / 2 + 1)
edges = np.arange(lo, hi + 0.25, 0.5)
share = np.histogram(np.clip(v, lo, hi - 1e-9), edges)[0] / len(v) * 100
left = edges[:-1]
above = left >= price - 1e-9
fig = go.Figure()
for mask, col, label in ((~above, OTHER, f"Worth less than the asking price ({1 - p_worth:.0%} of futures)"),
                         (above, BLUE, f"Worth the asking price or more ({p_worth:.0%} of futures)")):
    fig.add_bar(x=left[mask] + 0.25, y=share[mask], width=0.44, name=label, marker_color=col,
                customdata=np.c_[left[mask], left[mask] + 0.5],
                hovertemplate="$%{customdata[0]:.1f}M to $%{customdata[1]:.1f}M<br>%{y:.1f}% of futures<extra></extra>")
side = ("top right", "top left") if price >= med else ("top left", "top right")
fig.add_vline(x=price, line=dict(color=TEXT, width=2), annotation_text=f"<b>Asking price {m(price)}</b>",
              annotation_position=side[0], annotation_font_color=TEXT)
fig.add_vline(x=med, line=dict(color=TEXT, width=1.5, dash="dash"), annotation_text=f"Median value {m(med)}",
              annotation_position=side[1], annotation_font_color=TEXT)
fig.update_layout(hovermode="closest", barmode="overlay")
fig.update_xaxes(tickprefix="$", ticksuffix="M")
fig.update_yaxes(range=[0, share.max() * 1.22])
st.plotly_chart(style_fig(fig, 400, ytitle="Share of simulated futures", xtitle="Value of the property", ysuffix="%"),
                width="stretch")

q = pd.DataFrame({
    "Percentile of value": ["10th", "25th", "50th (median)", "75th", "90th"],
    "Value": [m(x) for x in (p10, p25, med, p75, p90)],
    "Asking price is": [f"{abs(price / x - 1):.0%} {'above' if price >= x else 'below'}" for x in (p10, p25, med, p75, p90)],
})
st.dataframe(q, hide_index=True, width="stretch")
st.caption("Reading the table: a buyer who pays the 25th-percentile value has a 75% chance of not overpaying. "
           "The few futures beyond the chart's range are stacked in the first and last bars.")

# ----------------------------------------------------------------------------- why
st.subheader("What drives the estimate")
a, b = st.columns(2)

with a:
    st.markdown("**Dallas rents are flat, and the forecast is uncertain**")
    mk = load("monthly")
    d = mk[(mk.key == "DAL") & (mk.date >= "2016-01-01")].dropna(subset=["rent_yoy"]).sort_values("date")
    fc = load("forecast_latest")
    f = fc[(fc.key == "DAL") & (fc.model == "ensemble") & (fc.horizon == 12)].iloc[0]
    tgt = pd.Timestamp(f.anchor) + pd.DateOffset(months=12)
    fig = go.Figure()
    fig.add_scatter(x=d.date, y=d.rent_yoy, mode="lines", name="Actual rent growth", line=dict(color=BLUE, width=2),
                    hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>")
    fig.add_scatter(x=[tgt], y=[f.pred], mode="markers", name="12-month forecast with 80% range",
                    marker=dict(color=BLUE, size=11, line=dict(color="white", width=2)),
                    error_y=dict(type="data", symmetric=False, array=[f.hi_conf - f.pred], arrayminus=[f.pred - f.lo_conf],
                                 color=BLUE, thickness=2, width=7),
                    hovertemplate=f"{tgt:%b %Y} forecast: {pc(f.pred)}<br>80% range {pc(f.lo_conf)} to "
                                  f"{pc(f.hi_conf)}<extra></extra>")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(style_fig(fig, 340, ytitle="Rent growth, year over year", ysuffix="%"), width="stretch")
    st.caption(f"The forecast for {tgt:%B %Y} is {pc(f.pred)}, with an 80% range of {pc(f.lo_conf)} to "
               f"{pc(f.hi_conf)}. The range comes from the model's actual forecast errors since 2018, and the "
               "simulation draws from those same errors.")

with b:
    st.markdown("**The value depends most on the rent actually being collected**")
    s = value_by_rent(required)
    dal_rent = float(load("market_summary").set_index("key").loc["DAL", "zori_mf"])
    fig = go.Figure()
    fig.add_scatter(x=s.rent, y=s.p75, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=s.rent, y=s.p25, mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(37,125,224,0.18)", name="Middle half of futures", hoverinfo="skip")
    fig.add_scatter(x=s.rent, y=s.p50, mode="lines+markers", name="Median value", line=dict(color=BLUE, width=2),
                    marker=dict(size=8), customdata=np.c_[s.p25, s.p75],
                    hovertemplate="Rent $%{x:,}: median $%{y:.1f}M<br>middle half $%{customdata[0]:.1f}M to "
                                  "$%{customdata[1]:.1f}M<extra></extra>")
    fig.add_hline(y=price, line=dict(color=TEXT, width=2))
    fig.add_annotation(x=dal_rent + 12, y=price, text=f"<b>Asking price {m(price)}</b>", showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(color=TEXT))
    fig.add_vline(x=dal_rent, line=dict(color=TEXT, width=1, dash="dot"),
                  annotation_text=f"Dallas average ${dal_rent:,.0f}", annotation_position="bottom right",
                  annotation_font_color=TEXT)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickprefix="$", tickformat=",")
    fig.update_yaxes(tickprefix="$", ticksuffix="M")
    st.plotly_chart(style_fig(fig, 340, ytitle="Value of the property", xtitle="Rent per unit per month"),
                    width="stretch")
    if s.p50.min() <= price <= s.p50.max():
        need = f"about ${np.interp(price, s.p50, s.rent):,.0f}"
    else:
        need = "more than $1,900" if price > s.p50.max() else "less than $1,400"
    st.caption(f"The median value reaches the asking price only if the rent is {need} per unit. The deal assumes "
               f"${rent:,}; the Dallas multifamily average is ${dal_rent:,.0f}.")

with st.expander("How the value is estimated"):
    proc, fin = inputs()
    st.markdown(f"""
- **Value** is the highest price at which the buyer still earns the required return each year on the money they
  put in, over a five-year holding period. Income is rent after operating costs, plus the resale price at the end.
  The buyer borrows {BASE.ltv:.0%} of the price at {BASE.loan_rate:.2%} interest.
- **10,000 simulated futures.** Rent growth in year one is the model forecast plus a forecast error drawn at
  random from the errors the model actually made since 2018. Later years follow an AR(1) process that returns to
  Dallas's long-run average of {np.expm1(proc['mu']):.1%} a year (ρ = {proc['rho']:.2f}). Occupancy, operating costs and
  the resale price also vary, and are correlated with rent.
- **Resale price** is next year's net income divided by a fixed yield of {RESALE_YIELD:.2%}, the same in every
  price tested, so a lower purchase price does not make the resale look better.
- The property is priced in each future separately, which gives 10,000 values: the distribution shown above.
""")
