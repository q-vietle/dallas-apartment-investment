"""Figures and numbers for the README and the memo.

    python -m reports.readme_figures

Reads data/processed/ and writes reports/figures/ and
data/processed/readme_numbers.json. Run the pipeline first.
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from src import underwriting as uw
from src.config import MC, PROCESSED, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGURES = ROOT / "reports" / "figures"
BLUE, ORANGE, PALE, GREY, INK = "#257de0", "#f47230", "#b9cfe8", "#9a9a9a", "#191919"
DALLAS = "Dallas-Fort Worth"
LEAD = 30  # months between a permit and the rent growth compared with it
plt.rcParams.update({
    "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 11})


def table(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


def rmse(error: pd.Series) -> float:
    return float(np.sqrt((error ** 2).mean()))


def forecasts() -> pd.DataFrame:
    """12-month forecasts of the average model and two simple benchmarks, one row per city and month."""
    bt = table("backtest").query("horizon == 12")
    wide = bt.pivot(index=["origin", "key"], columns="model", values="error")[["ensemble", "hist_mean"]]
    actual = bt[bt.model == "ensemble"].set_index(["origin", "key"])[["pred", "actual"]]
    out = wide.join(actual).reset_index()
    return out.assign(no_change=out.actual, year=out.origin.dt.year)


def interval(effect: float, se: float, markets: int = 24) -> dict:
    """An effect with its standard error clustered by market and a 95% interval."""
    half = stats.t.ppf(.975, markets - 1) * se
    return {"estimate": effect, "se": se, "low": effect - half, "high": effect + half}


def growth_needed(deal: uw.Deal, exit_cap: float) -> float:
    """Yearly rent growth at which the asking price returns the hurdle."""
    low, high = 0.0, 0.15
    for _ in range(50):
        mid = (low + high) / 2
        irr = uw.run(deal, g=np.full(deal.hold_years + 1, mid), exit_cap=np.array([exit_cap]))["irr_levered"][0]
        low, high = (mid, high) if irr < deal.hurdle else (low, mid)
    return high


def collect() -> dict:
    """Every number quoted in the README and the memo."""
    monthly, lag = table("monthly"), table("lag_profile").set_index("lead")
    rent = monthly[monthly.key == "DAL"].set_index("date").zori_mf
    start, before, after, now = (rent[f"{year}-11-01"] for year in (2016, 2020, 2022, 2026))
    markets = table("market_summary").set_index("key")
    metrics = table("backtest_metrics").set_index(["model", "horizon"]).loc[("ensemble", 12)]
    others = table("backtest_metrics").set_index(["model", "horizon"])
    past = forecasts()
    ranges = table("backtest").query("model == 'ensemble' and horizon == 12").dropna(subset=["lo_conf"])
    inside = ranges.actual.between(ranges.lo_conf, ranges.hi_conf)
    yearly = past.groupby("year").apply(lambda g: rmse(g.ensemble) - rmse(g.no_change), include_groups=False)
    latest = table("forecast_latest").query("model == 'ensemble' and horizon == 12").set_index("key")
    base, summary = table("uw_base_metrics").iloc[0], table("uw_mc_summary").set_index("metric")["mean"]
    assumptions = table("uw_assumptions").set_index("item").value
    prices = table("uw_max_price").set_index(["hurdle", "rule"]).max_price / 1e6
    deal, offer = uw.Deal(), float(assumptions["offer_price"])
    exit_cap = deal.going_in_cap() + deal.exit_cap_spread
    process, inputs = uw.rent_process(), uw.forecast_inputs()
    base_price = float(prices[(deal.hurdle, "Base case IRR = hurdle (60% LTV)")])
    tornado = table("uw_tornado").set_index("driver")
    kernel, acs = table("kernel_stats").iloc[0], table("acs_check")
    totals = acs.groupby("key")[["acs_change_5p", "est_deliveries"]].sum()
    totals.loc["all"] = totals.sum()
    growth = totals.acs_change_5p / totals.est_deliveries
    loan = deal.going_in_noi() / (deal.min_dscr * uw.loan_constant(deal.loan_rate, deal.amort_years))
    return {
        "rent": {"nov_2016": start, "nov_2026": now, "growth_per_year_pct": 100 * ((now / start) ** 0.1 - 1),
                 "increase": now - start, "increase_2020_to_2022": after - before,
                 "growth_per_year_since_2022_pct": 100 * ((now / after) ** 0.25 - 1)},
        "supply": {"dallas_permits_pct_of_stock": markets.mf_permits_pct_stock["DAL"], "months_after_permit": LEAD,
                   "effect": interval(lag.beta_permits[LEAD], lag.se_market_permits[LEAD]),
                   "effect_with_month_effects": interval(lag.beta_permits_month_fe[LEAD], lag.se_market_permits_month_fe[LEAD]),
                   "strongest_after_months": [int(lag.beta_permits.idxmin()), int(lag.beta_permits_month_fe.idxmin())],
                   "correlation_within_dallas": lag.corr_DAL[LEAD]},
        "forecast": {
            "rmse": metrics.rmse, "rmse_city_average": others.loc[("hist_mean", 12)].rmse, "rmse_no_change": metrics.rmse_no_change,
            "p_against_city_average": metrics.dm_p_vs_hist, "p_against_no_change": metrics.dm_p_vs_no_change,
            "years_better_than_no_change": [int(y) for y in yearly.index[yearly < 0]],
            "difference_in_rmse_by_year": {int(y): v for y, v in yearly.items()},
            "dallas_too_high_since_mid_2022": uw.recent_bias(),
            "coverage_of_80pct_range": metrics.cov_conf, "coverage_by_year": {int(y): v for y, v in inside.groupby(ranges.origin.dt.year).mean().items()},
            "dallas": latest.pred["DAL"], "dallas_low": latest.lo_conf["DAL"], "dallas_high": latest.hi_conf["DAL"]},
        "return": {
            "income_after_expenses_million": base.noi_y1 / 1e6, "going_in_yield_pct": 100 * base.going_in_cap,
            "without_loan_pct": 100 * base.irr_unlevered, "with_loan_pct": 100 * base.irr_levered,
            "growth_needed_pct": 100 * growth_needed(deal, exit_cap),
            "rent_5pct_lower": 100 * tornado.irr_adverse["In-place rent ±5%"],
            "rent_5pct_higher": 100 * tornado.irr_favorable["In-place rent ±5%"],
            "chance_of_hurdle_at_asking": summary.prob_irr_ge_hurdle, "chance_of_loss_at_asking": summary.prob_irr_lt_0},
        "price": {"offer_million": offer / 1e6, "base_case_million": base_price, "chances": [
            {k: float(v) for k, v in uw.chances(deal, process, inputs, p).items()}
            for p in (38e6, 36e6, round(base_price, 1) * 1e6, 30e6, offer)]},
        "simulation_checks": table("uw_simulation_checks").to_dict("records"),
        "assumptions_set_by_hand": MC,
        "memo": {"dallas_completions_next_12_months": markets.est_deliveries_next12["DAL"], "pct_of_stock": markets.est_deliveries_next12_pct["DAL"],
                 "share_of_permits_completed_pct": 100 * kernel.completion_rate, "months_permit_to_completion": kernel.mean_lag,
                 "stock_growth_vs_estimate_dallas": growth["DAL"], "stock_growth_vs_estimate_all": growth["all"],
                 "loan_pct_at_required_coverage": 100 * loan / deal.price, "price_where_coverage_stops_binding_million": loan / deal.ltv / 1e6,
                 "loan_cost_pct_of_balance": 100 * uw.loan_constant(deal.loan_rate, deal.amort_years),
                 "lower_loan_rate_adds_points": 100 * (tornado.irr_favorable["Loan rate ∓75bp"] - tornado.base["Loan rate ∓75bp"]),
                 "range_in_points": {k: 100 * v for k, v in tornado.range.items()}},
        "building": {"rent": deal.rent, "rent_above_dallas_pct": 100 * (deal.rent / now - 1), "occupancy_pct": 100 * deal.occupancy,
                     "dallas_rental_vacancy_pct": markets.rental_vacancy["DAL"]},
    }


def rent_figure() -> None:
    monthly = table("monthly")
    growth = monthly[monthly.focus].pivot(index="date", columns="name", values="rent_yoy").dropna()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for name in growth:
        dallas = name == DALLAS
        ax.plot(growth.index, growth[name], color=BLUE if dallas else "#d0d0d0", lw=2.2 if dallas else 1.2, zorder=3 if dallas else 1)
    ax.axhline(0, color="#c2c2c2", lw=.8)
    ax.text(pd.Timestamp("2023-02-01"), 9.5, "Dallas", color=BLUE)
    ax.text(pd.Timestamp("2019-02-01"), 9.6, "five other cities", color="#666666")
    ax.set(ylabel="Growth over 12 months (%)", title="Apartment rent growth in six cities")
    fig.savefig(FIGURES / "rent_growth.png")


def benchmark_figure(past: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    years = sorted(past.year.unique())
    for column, label, shade in (("hist_mean", "City's own past average", GREY), ("no_change", "Rents do not change", ORANGE),
                                  ("ensemble", "Average of four models", BLUE)):
        ax.plot(years, [rmse(past[past.year == y][column]) for y in years], "o-", color=shade, lw=2, ms=6, label=label)
    ax.set(ylabel="Error (RMSE, points of growth)", xlabel="Year in which the forecast was made", ylim=(0, 15))
    ax.set_title("12-month rent forecasts compared with two simple benchmarks", pad=24)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1), ncols=3)
    ax.set_xticks(years)
    fig.savefig(FIGURES / "benchmarks.png")


def dallas_figure(past: pd.DataFrame) -> None:
    d = past[past.key == "DAL"].set_index("origin")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(d.index, d.actual, color=INK, lw=2)
    ax.plot(d.index, d.pred, color=BLUE, lw=2)
    ax.axhline(0, color="#c2c2c2", lw=.8)
    ax.text(pd.Timestamp("2021-08-20"), 14.9, "Actual", color=INK)
    ax.text(pd.Timestamp("2018-02-01"), 6.3, "Forecast", color=BLUE)
    ax.set(ylabel="Growth over the next 12 months (%)", xlabel="Month in which the forecast was made",
           title="Dallas: forecast and actual rent growth")
    fig.savefig(FIGURES / "forecast_dallas.png")


def price_figure(numbers: dict) -> None:
    t = table("uw_price_chances")
    offer, asking = numbers["price"]["offer_million"], uw.Deal().price / 1e6
    x, reach, lose = t.price / 1e6, 100 * t.chance_of_hurdle, 100 * t.chance_of_loss
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.plot(x, reach, color=BLUE, lw=2.4)
    ax.plot(x, lose, color=ORANGE, lw=2.4)
    for price, label, up, down in ((offer, f"offer\n${offer:.1f}M", 4, 3), (asking, f"asking price\n${asking:.1f}M", -9, 5)):
        ax.axvline(price, color="#c2c2c2", lw=1, ls=(0, (4, 3)))
        ax.text(price + .12, 97, label, color=INK, va="top")
        for line, shade, shift in ((reach, BLUE, up), (lose, ORANGE, down)):
            y = float(line[np.isclose(x, price)].iloc[0])
            ax.scatter(price, y, s=45, color=shade, zorder=3)
            ax.text(price + .15, y + shift, f"{y:.0f}%", color=shade)
    ax.text(30.6, 69, "reaches 10% a year", color=BLUE)
    ax.text(30.1, 21, "loses money", color=ORANGE)
    ax.set(xlim=(26, 40), ylim=(0, 100), xlabel="Purchase price ($ million)", ylabel="Share of simulations (%)",
           title="Chance of reaching the target and of losing money, by price")
    fig.savefig(FIGURES / "price_chances.png")


def returns_figure(numbers: dict) -> None:
    returns = 100 * table("uw_mc_draws").irr_levered.fillna(-1).clip(-.39, .35)
    fig, ax = plt.subplots(figsize=(8.4, 2.8))
    n, bins, bars = ax.hist(returns, bins=np.arange(-40, 36, 2.5), color=PALE, edgecolor="white")
    for left, bar in zip(bins, bars):
        bar.set_facecolor(BLUE if left >= 10 else ORANGE if left < 0 else PALE)
    r = numbers["return"]
    ax.text(12, n.max() * 1.1, f"reaches 10%: {r['chance_of_hurdle_at_asking']:.0%}", color=BLUE)
    ax.text(-33, n.max() * 1.1, f"loses money: {r['chance_of_loss_at_asking']:.0%}", color=ORANGE)
    ax.text(-39.5, n[0] * 1.04, "-37.5%\nor worse", color="#666666", fontsize=9)
    ax.set(xlabel="Return per year (%)", yticks=[], ylim=(0, 1.22 * n.max()), title="Simulated returns at the asking price of $38.0 million")
    ax.spines["left"].set_visible(False)
    fig.savefig(FIGURES / "returns.png")


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(float(value), 4) if isinstance(value, (float, np.floating)) else value


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    numbers, past = collect(), forecasts()
    rent_figure()
    benchmark_figure(past)
    dallas_figure(past)
    price_figure(numbers)
    returns_figure(numbers)
    text = json.dumps(rounded(numbers), indent=2)
    (PROCESSED / "readme_numbers.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
