"""Write the charts and tables of reports/memo.html from data/processed/.

    python -m reports.memo_charts

Each one replaces whatever sits between its markers, such as <!--chart:rent--> and
<!--/chart:rent-->. Captions stay in the HTML.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import underwriting as uw
from src.config import NAMES, PROCESSED

MEMO = Path(__file__).with_name("memo.html")
BLUE, GREY = "#257de0", "#c4c4c4"
W, H = 400, 170


def pct(v, d=0, sign=False):
    s = f"{abs(v):.{d}f}"
    if float(s) == 0:
        return f"{s}%"
    return ("−" if v < 0 else "+" if sign else "") + s + "%"


def _svg(body, label):
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{label}" '
            f'font-family="Arial,Helvetica,sans-serif">{body}</svg>')


def _t(x, y, s, size=10.5, anchor="start", cls="tx", bold=False):
    w = ' font-weight="bold"' if bold else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" class="{cls}"{w}>{s}</text>'


def _hline(x1, x2, y, cls):
    return f'<line x1="{x1:.1f}" x2="{x2:.1f}" y1="{y:.1f}" y2="{y:.1f}" class="{cls}"/>'


def _vline(x, y1, y2, cls, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y1:.1f}" y2="{y2:.1f}" class="{cls}"{d}/>'


# --------------------------------------------------------------- Figure 1: permits vs peak
def permits_chart() -> str:
    ms = pd.read_parquet(PROCESSED / "market_summary.parquet")
    d = ms[ms.focus].sort_values("mf_permits_vs_peak")
    L, R, T = 118, 44, 4
    bh, gap = 19, 6
    bottom = T + len(d) * (bh + gap) - gap
    x = lambda v: L + (W - L - R) * (-v) / 70  # noqa: E731  bars grow right as permits fall
    out = []
    for tick in (0, -20, -40, -60):
        out.append(_vline(x(tick), T, bottom, "zero" if tick == 0 else "grid"))
        out.append(_t(x(tick), bottom + 14, pct(tick), 10, "middle"))
    for i, r in enumerate(d.itertuples()):
        y, dal = T + i * (bh + gap), r.key == "DAL"
        w = x(r.mf_permits_vs_peak) - L
        out.append(f'<rect x="{L}" y="{y}" width="{w:.1f}" height="{bh}" rx="3" fill="{BLUE if dal else GREY}">'
                   f'<title>{NAMES[r.key]}: {pct(r.mf_permits_vs_peak)} vs. peak; '
                   f'{r.mf_permits_pct_stock:.1f}% of stock in the last 12 months</title></rect>')
        out.append(_t(L - 8, y + bh / 2 + 4, NAMES[r.key].replace("-", "–"), 10.5, "end", "ink", dal))
        out.append(_t(L + w + 5, y + bh / 2 + 4, pct(r.mf_permits_vs_peak), 10.5, "start", "ink", dal))
    out.append(_t(W - R, bottom + 28, "Change from 2022–23 peak", 10, "end"))
    return _svg("".join(out), "Bar chart: change in 5+ unit permits from peak, by market. Dallas has the smallest cut.")


# --------------------------------------------------------------- Figure 2: Dallas rent + forecast
def rent_chart() -> str:
    mk = pd.read_parquet(PROCESSED / "monthly.parquet")
    s = mk[(mk.key == "DAL") & (mk.date >= "2016-01-01")].dropna(subset=["rent_yoy"]).set_index("date").rent_yoy
    fc = pd.read_parquet(PROCESSED / "forecast_latest.parquet")
    f = fc[(fc.key == "DAL") & (fc.model == "ensemble") & (fc.horizon == 12)].iloc[0]
    anchor = pd.Timestamp(f.anchor)
    tgt = anchor + pd.DateOffset(months=12)
    L, R, T, B = 32, 10, 8, 22
    t0, t1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2028-03-01")
    ymin, ymax = -6, 17
    x = lambda dt: L + (W - L - R) * (dt - t0).days / (t1 - t0).days  # noqa: E731
    y = lambda v: T + (H - T - B) * (ymax - v) / (ymax - ymin)  # noqa: E731
    out = []
    for v in (-5, 0, 5, 10, 15):
        out.append(_hline(L, W - R, y(v), "zero" if v == 0 else "grid"))
        out.append(_t(L - 5, y(v) + 3.5, pct(v), 10, "end"))
    for yr in range(2016, 2029, 2):
        out.append(_t(x(pd.Timestamp(f"{yr}-01-01")), H - B + 15, str(yr), 10, "middle"))
    pts = " ".join(f"{x(dt):.1f},{y(v):.1f}" for dt, v in s.items())
    out.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>')
    xf = x(tgt)
    out.append(f'<line x1="{x(anchor):.1f}" y1="{y(s.iloc[-1]):.1f}" x2="{xf:.1f}" y2="{y(f.pred):.1f}" '
               f'stroke="{BLUE}" stroke-width="1.5" stroke-dasharray="2 3"/>')
    out.append(f'<rect x="{xf - 4:.1f}" y="{y(f.hi_conf):.1f}" width="8" height="{y(f.lo_conf) - y(f.hi_conf):.1f}" '
               f'rx="3" fill="{BLUE}" opacity="0.22"><title>80% range {pct(f.lo_conf, 1)} to '
               f'{pct(f.hi_conf, 1, True)}</title></rect>')
    out.append(f'<circle cx="{xf:.1f}" cy="{y(f.pred):.1f}" r="4.5" fill="{BLUE}" class="ring">'
               f'<title>{tgt:%b %Y} forecast {pct(f.pred, 1, True)}</title></circle>')
    out.append(_t(xf - 9, y(f.hi_conf) + 3, f"{tgt:%b %Y} forecast: {pct(f.pred, 1, True)}", 10, "end", "ink", True))
    out.append(_t(xf - 9, y(f.hi_conf) + 15, f"80% range {pct(f.lo_conf, 1)} to {pct(f.hi_conf, 1, True)}", 10, "end"))
    pk = s.idxmax()
    out.append(_t(x(pk) + 18, y(s.max()) + 4, f"{pct(s.max(), 0, True)} in {pk:%b %Y}", 10, "start"))
    return _svg("".join(out), "Line chart: Dallas multifamily rent growth since 2016, with the 12-month forecast and its range.")


# --------------------------------------------------------------- Figure 3: Monte Carlo IRR
def irr_chart() -> str:
    deal = uw.Deal()
    proc, fin = uw.rent_process("DAL"), uw.forecast_inputs("DAL", "ensemble")
    mc = uw.simulate(deal, n=10_000, proc=proc, fin=fin)          # same seed and inputs as the pipeline
    base = uw.run(deal, g=uw.base_paths(deal, proc, fin))["irr_levered"][0]
    raw = mc["irr_levered"]
    irr = np.clip(np.nan_to_num(raw * 100, nan=-100), -40, 39.99)  # NaN = equity lost -> lowest bin
    edges = np.arange(-40, 40.1, 2.5)
    share = np.histogram(irr, edges)[0] / len(irr) * 100
    p_hurdle, p_neg = np.mean(raw >= deal.hurdle) * 100, np.mean(raw < 0) * 100
    L, R, T, B = 30, 10, 34, 22
    x = lambda v: L + (W - L - R) * (v + 40) / 80  # noqa: E731
    top = np.ceil(share.max() / 2) * 2
    y = lambda v: T + (H - T - B) * (1 - v / top)  # noqa: E731
    out = []
    for v in np.arange(0, top + 0.1, 2 if top <= 10 else 4):
        out.append(_hline(L, W - R, y(v), "zero" if v == 0 else "grid"))
        out.append(_t(L - 5, y(v) + 3.5, f"{v:.0f}%", 10, "end"))
    for i, c in enumerate(share):
        lo, hi = edges[i], edges[i + 1]
        rng = "−40% or worse" if i == 0 else f"{pct(lo, 1)} to {pct(hi, 1)}"
        out.append(f'<rect x="{x(lo) + 1:.1f}" y="{y(c):.1f}" width="{x(hi) - x(lo) - 2:.1f}" '
                   f'height="{max(y(0) - y(c), 0):.1f}" rx="1.5" fill="{BLUE if lo >= deal.hurdle * 100 else GREY}">'
                   f'<title>IRR {rng}: {c:.1f}% of paths</title></rect>')
    for v in (-40, -20, 0, 20, 40):
        out.append(_t(x(v), H - B + 15, "≤ −40%" if v == -40 else pct(v), 10, "middle"))
    xh, xb = x(deal.hurdle * 100), x(base * 100)
    out.append(_vline(xh, 4, y(0), "ink-line", "4 3"))
    out.append(_t(xh + 5, 12, f"10% hurdle: {p_hurdle:.0f}% clear it", 10, "start", "ink", True))
    out.append(_vline(xb, 18, y(0), "ink-line"))
    out.append(_t(xb - 5, 26, f"Base case {pct(base * 100, 1)}", 10, "end", "ink"))
    out.append(_t(L + 2, 12, f"{p_neg:.0f}% of paths lose money", 10, "start"))
    return _svg("".join(out), "Histogram: levered IRR across 10,000 simulated paths at the asking price.")


# --------------------------------------------------------------- tables
def _rows(header: list[str], rows: list[list[str]]) -> str:
    row = lambda tag, cells: "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"  # noqa: E731
    return f"<thead>{row('th', header)}</thead>\n<tbody>\n" + "\n".join(row("td", r) for r in rows) + "\n</tbody>"


def _million(price: float) -> str:
    return f"${price / 1e6:.1f}M"


def price_table() -> str:
    deal, chances = uw.Deal(), json.loads((PROCESSED / "readme_numbers.json").read_text())["price"]["chances"]
    return _rows(["Price", "Per unit", "Going-in yield", "Median return", "Chance of 10%", "Chance of loss"],
                 [[_million(c["price"]), f"${c['price'] / deal.units:,.0f}", pct(100 * deal.going_in_noi() / c["price"], 1),
                   pct(100 * c["median_irr"], 1), pct(100 * c["chance_of_hurdle"]), pct(100 * c["chance_of_loss"])] for c in chances])


def hurdle_table() -> str:
    prices = pd.read_parquet(PROCESSED / "uw_max_price.parquet")
    rules = {"Base case IRR": "Base case reaches the target", "Monte Carlo median": "Half of the simulations reach the target",
             "Monte Carlo:": "75% of the simulations reach the target"}
    return _rows(["Rule", "8% target", "10% target", "12% target"],
                 [[label, *(_million(v) for v in prices[prices.rule.str.startswith(rule)].sort_values("hurdle").max_price)]
                  for rule, label in rules.items()])


def scenario_table() -> str:
    names = ["Upside", "Base", "Downside", "Oversupply and higher rates"]
    rows = pd.read_parquet(PROCESSED / "uw_scenarios.parquet").itertuples()
    return _rows(["Scenario", "Rent growth, year 1 / average", "Occupancy", "Expenses, % of income", "Resale yield", "Return on equity", "Debt coverage"],
                 [[name, f"{pct(100 * r.rent_growth_y1, 1, True)} / {pct(100 * r.rent_growth_avg, 1)}", pct(100 * r.occupancy),
                   pct(100 * r.opex_ratio), pct(100 * r.exit_cap, 2),
                   "Equity lost" if r.irr_levered <= -.98 else pct(100 * r.irr_levered, 1), f"{r.dscr_y1:.2f}x"]
                  for name, r in zip(names, rows)])


def market_table() -> str:
    markets = pd.read_parquet(PROCESSED / "market_summary.parquet").query("focus")
    latest = pd.read_parquet(PROCESSED / "forecast_latest.parquet").query("model == 'ensemble' and horizon == 12").set_index("key")
    markets = markets.assign(pred=markets.key.map(latest.pred)).sort_values("pred", ascending=False)
    signed = lambda v: pct(v, 1, True).rstrip("%")  # noqa: E731
    return _rows(["Market", "Rent", "Rent growth, 12 months", "Rent vs. peak", "12-month forecast (80% range)", "Permits, % of stock",
                  "Permits vs. peak", "Job growth", "Rental vacancy, 2025"],
                 [[r.name.replace("-", "–").replace(" ", "&nbsp;"), f"${r.zori_mf:,.0f}", pct(r.rent_yoy, 1, True), pct(r.rent_vs_peak, 1),
                   f"{pct(r.pred, 1, True)} ({signed(latest.lo_conf[r.key])} to {signed(latest.hi_conf[r.key])})", pct(r.mf_permits_pct_stock, 1),
                   pct(r.mf_permits_vs_peak), pct(r.emp_yoy, 1, True), pct(r.rental_vacancy, 1)] for r in markets.itertuples(index=False)])


def build():
    html = MEMO.read_text(encoding="utf-8")
    parts = {"chart:permits": permits_chart, "chart:rent": rent_chart, "chart:irr": irr_chart, "table:prices": price_table,
             "table:hurdles": hurdle_table, "table:scenarios": scenario_table, "table:markets": market_table}
    for name, write in parts.items():
        pat = re.compile(rf"(<!--{name}-->).*?(<!--/{name}-->)", re.S)
        if not pat.search(html):
            raise SystemExit(f"marker '{name}' not found in memo.html")
        content = write()
        html = pat.sub(lambda m: m.group(1) + content + m.group(2), html)
    MEMO.write_text(html, encoding="utf-8")
    print("charts and tables written into", MEMO)


if __name__ == "__main__":
    build()
