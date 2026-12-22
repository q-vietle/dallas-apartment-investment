"""Hand-checkable cases for the deal model and the forecast evaluation."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, forecast, market, panel  # noqa: E402
from src import underwriting as uw  # noqa: E402

DEAL = uw.Deal()


def test_loan_payment_and_balance_match_a_month_by_month_schedule():
    principal, rate, years = 1_000_000, 0.0675, 30
    payment = principal * uw.loan_constant(rate, years) / 12
    balance = principal
    for month in range(1, 361):
        balance = balance * (1 + rate / 12) - payment
        if month == 60:
            assert uw.loan_balance(principal, rate, years, 60) == pytest.approx(balance)
    assert balance == pytest.approx(0, abs=0.01)


def test_irr_of_known_cash_flows():
    flows = np.array([[-100, 0, 121.0], [-100, 10, 110]])
    assert uw.irr(flows) == pytest.approx([0.10, 0.10], abs=1e-9)


def test_first_year_income_by_hand():
    res = uw.run(DEAL)
    rent = DEAL.units * DEAL.rent * 12 * DEAL.occupancy
    assert res["noi_y1"][0] == pytest.approx(rent * (1 - DEAL.opex_ratio))
    assert res["dscr_y1"][0] == pytest.approx(res["noi_y1"][0] / (DEAL.price * DEAL.ltv * uw.loan_constant(DEAL.loan_rate, 30)))


def test_npv_is_zero_when_the_hurdle_equals_the_irr():
    res = uw.run(DEAL)
    at_irr = uw.run(replace(DEAL, hurdle=float(res["irr_levered"][0])))
    assert at_irr["npv_levered"][0] == pytest.approx(0, abs=1)


def test_expenses_do_not_fall_when_occupancy_falls():
    full, empty = uw.run(DEAL), uw.run(DEAL, occ=np.full((1, DEAL.hold_years + 1), 0.80))
    assert np.allclose(full["_flows"]["opex"], empty["_flows"]["opex"])
    assert empty["noi_y1"][0] < full["noi_y1"][0]


def test_lender_owns_the_loss_below_zero_equity():
    crash = np.full((1, DEAL.hold_years + 1), -0.15)
    kept, walked = uw.run(replace(DEAL, walk_away=False), g=crash), uw.run(DEAL, g=crash)
    assert kept["_flows"]["lev"][0, -1] < walked["_flows"]["lev"][0, -1]


def test_maximum_price_just_meets_the_target():
    def gap(d):
        return float(uw.run(d)["irr_levered"][0]) - 0.02
    price = uw.max_price(DEAL, gap)
    assert gap(replace(DEAL, price=price)) >= 0 > gap(replace(DEAL, price=price + 50_000))


SAVED = ROOT / "data" / "processed"


@pytest.mark.skipif(not (SAVED / "uw_base_metrics.parquet").exists(), reason="run the pipeline first")
def test_saved_results_match_the_model_and_the_backtest():
    a = pd.read_parquet(SAVED / "uw_assumptions.parquet").set_index("item")["value"]
    proc = {k: float(a[f"rent_{v}"]) for k, v in {"rho": "ar1_rho", "mu": "long_run_mu"}.items()}
    g = uw.base_paths(DEAL, proc, {"point_log": float(a["y1_forecast_log_pct"])})
    saved = pd.read_parquet(SAVED / "uw_base_metrics.parquet").iloc[0]
    res = uw.run(DEAL, g=g)
    for name in ["irr_levered", "npv_levered", "dscr_y1", "equity_multiple"]:
        assert res[name][0] == pytest.approx(saved[name], rel=1e-6)
    m = pd.read_parquet(SAVED / "backtest_metrics.parquet").set_index(["model", "horizon"]).rmse
    bt = pd.read_parquet(SAVED / "backtest.parquet")
    row = bt[(bt.model == "ensemble") & (bt.horizon == 12)].dropna(subset=["actual", "pred"])
    assert np.sqrt(((row.pred - row.actual) ** 2).mean()) == pytest.approx(m["ensemble", 12], rel=1e-6)


def test_features_do_not_move_when_later_months_change():
    """Everything published after the origin is replaced by noise. The features must stay the same."""
    monthly = pd.read_parquet(SAVED / "monthly.parquet")
    origin = pd.Timestamp("2022-06-01")
    changed, rng = monthly.copy(), np.random.default_rng(0)
    for source, columns in {"zori": ["zori_mf", "us_zori_mf"], "permits": ["permits_5p", "permits_total"], "emp": ["emp"],
                            "ahe": ["ahe"], "unemp": ["unemp"], "cpi": ["cpi"], "rates": ["mortgage30", "ust10", "fedfunds"]}.items():
        later = changed.date > origin - pd.DateOffset(months=config.PUB_LAG[source])
        for column in columns:
            changed.loc[later, column] = changed.loc[later, column] * rng.uniform(0.5, 2, later.sum())
    before, after = (f[f.origin <= origin].set_index(["key", "origin"])[panel.FEATURES]
                     for f in (panel.realtime_features(d, save=False) for d in (monthly, changed)))
    assert len(before) > 1000
    pd.testing.assert_frame_equal(before, after)


def test_training_rows_are_known_at_the_forecast_date():
    features = pd.read_parquet(SAVED / "features.parquet")
    for h in config.HORIZONS:
        assert (features[f"known_at_{h}"] >= features.anchor + pd.DateOffset(months=h + config.PUB_LAG["zori"])).all()


def test_diebold_mariano_correction_by_hand():
    d, h = np.random.default_rng(3).normal(0.3, 1, 60), 6
    centered = d - d.mean()
    variance = sum((1 if lag == 0 else 2) * (1 - lag / h) * (centered[lag:] * centered[:60 - lag]).sum() / 60 for lag in range(h))
    correction = np.sqrt((60 + 1 - 2 * h + h * (h - 1) / 60) / 60)
    expected = 2 * stats.t.sf(abs(d.mean() / np.sqrt(variance / 60) * correction), 59)
    assert forecast._dm_pvalue(d, h) == pytest.approx(expected)
    assert expected > 2 * stats.norm.sf(abs(d.mean() / np.sqrt(variance / 60)))


def test_month_effects_remove_a_shock_shared_by_all_markets():
    """Rents follow permits with slope -0.5, plus a national shock that moves with national permits."""
    rng, months = np.random.default_rng(1), pd.date_range("2015-01-01", periods=120, freq="MS")
    national = rng.normal(size=120)
    rows = [pd.DataFrame({"key": f"M{i}", "date": months, "x": (x := national + rng.normal(size=120)),
                          "y": i - 0.5 * x - 2 * national}) for i in range(24)]
    data = pd.concat(rows)
    without, *_ = market._fe_ols(data, "y", ["x"])
    with_months, *_ = market._fe_ols(data, "y", ["x"], month_effects=True)
    assert without.params[0] < -1
    assert with_months.params[0] == pytest.approx(-0.5, abs=1e-6)


@pytest.mark.skipif(not (SAVED / "uw_price_chances.parquet").exists(), reason="run the pipeline first")
def test_offer_is_the_highest_price_that_meets_the_rule():
    offer = float(pd.read_parquet(SAVED / "uw_assumptions.parquet").set_index("item").value["offer_price"])
    table = pd.read_parquet(SAVED / "uw_price_chances.parquet").set_index("price")
    assert table.chance_of_hurdle[offer] >= DEAL.min_chance
    assert table.chance_of_hurdle[table.index > offer].max() < DEAL.min_chance
    assert table.chance_of_hurdle.is_monotonic_decreasing and table.chance_of_loss.is_monotonic_increasing
    again = uw.chances(DEAL, uw.rent_process(), uw.forecast_inputs(), offer)
    assert again["chance_of_hurdle"] == pytest.approx(table.chance_of_hurdle[offer])


@pytest.mark.skipif(not (SAVED / "backtest.parquet").exists(), reason="run the pipeline first")
def test_conformal_intervals_only_start_after_twelve_past_errors():
    bt = pd.read_parquet(SAVED / "backtest.parquet")
    first = bt[bt.lo_conf.notna()].groupby(["model", "horizon"]).origin.min()
    start = bt.groupby(["model", "horizon"]).origin.min()
    assert all(pd.Timestamp(first[k]) >= pd.Timestamp(start[k]) + pd.DateOffset(months=11) for k in first.index)
