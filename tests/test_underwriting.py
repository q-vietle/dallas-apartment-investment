"""Hand-checkable cases for the deal model and the forecast evaluation."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, forecast  # noqa: E402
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


def test_forecast_features_respect_publication_dates():
    assert min(config.PUB_LAG[k] for k in ["zori", "permits", "emp", "unemp", "cpi"]) >= 1


@pytest.mark.skipif(not (SAVED / "backtest.parquet").exists(), reason="run the pipeline first")
def test_conformal_intervals_only_start_after_twelve_past_errors():
    bt = pd.read_parquet(SAVED / "backtest.parquet")
    first = bt[bt.lo_conf.notna()].groupby(["model", "horizon"]).origin.min()
    start = bt.groupby(["model", "horizon"]).origin.min()
    assert all(pd.Timestamp(first[k]) >= pd.Timestamp(start[k]) + pd.DateOffset(months=11) for k in first.index)
