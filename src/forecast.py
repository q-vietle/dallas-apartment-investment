"""Rent growth forecasting with rolling-origin (expanding window) backtests.

Models
  hist_mean  market's historical mean h-month growth (empirical quantile intervals)
  arima      per-market SARIMA on log ZORI, order re-selected by AIC each January
  panel_fe   pooled OLS with market fixed effects on real-time drivers
  rf         Random Forest (intervals from out-of-bag residual quantiles)
  xgb        XGBoost (point: squared error; intervals: quantile regression 10/90)
  ensemble   simple mean of arima, panel_fe, rf, xgb

At each origin T, models only see rows whose target was already published
(known_at_h <= T) and features lagged by publication delays (see panel.py).
Two interval types are scored: each model's native 80% interval, and a
real-time conformal 80% interval = point + empirical 10/90% quantiles of that
model's own past out-of-sample errors that were realized by T.
"""
from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.mlemodel import MLEResults
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from .config import BACKTEST_START, FOCUS, HORIZONS, PROCESSED
from .panel import FEATURES

warnings.filterwarnings("ignore")
LO, HI = 0.10, 0.90
SEED = "rng" if "rng" in inspect.signature(MLEResults.simulate).parameters else "random_state"  # renamed in statsmodels 0.15
Z80 = 1.2815515655446004
ARIMA_GRID = [((1, 1, 0), (0, 0, 0, 0)), ((2, 1, 0), (0, 0, 0, 0)), ((2, 1, 1), (0, 0, 0, 0)),
              ((1, 1, 0), (1, 0, 0, 12)), ((2, 1, 0), (1, 0, 0, 12)), ((2, 1, 1), (1, 0, 0, 12))]
MODELS = ["hist_mean", "arima", "panel_fe", "rf", "xgb", "ensemble"]


# --------------------------------------------------------------------------- individual models
def _hist_mean(train, test, h):
    out = []
    for key in test.key:
        y = train.loc[train.key == key, f"y{h}"]
        out.append((y.mean(), y.quantile(LO), y.quantile(HI)))
    return np.array(out)


class ArimaModel:
    def __init__(self):
        self.order_cache: dict[tuple, tuple] = {}

    def _fit(self, y, order):
        return SARIMAX(y, order=order[0], seasonal_order=order[1], trend="c",
                       enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)

    def predict(self, logz: pd.Series, origin: pd.Timestamp, key: str, hs, seed: int = 0):
        """logz: log ZORI history through the anchor month (known at origin)."""
        y = logz.dropna().values
        ck = (key, origin.year)
        if ck not in self.order_cache:
            aics = []
            for o in ARIMA_GRID:
                try:
                    aics.append((self._fit(np.diff(y), (o[0][:1] + (0,) + o[0][2:], o[1])).aic, o))
                except Exception:
                    continue
            self.order_cache[ck] = min(aics, key=lambda t: t[0])[1]
        o = self.order_cache[ck]
        # model monthly growth (d=0 on the differenced series) so the constant is a drift
        res = self._fit(np.diff(y), ((o[0][0], 0, o[0][2]), o[1]))
        H = max(hs)
        fc = res.get_forecast(H)
        mean = np.asarray(fc.predicted_mean)
        # variance of the cumulative sum: use simulated paths for an honest h-step sum
        sims = res.simulate(H, repetitions=1000, anchor="end", **{SEED: np.random.default_rng(seed)}).reshape(H, -1)
        out = {}
        for h in hs:
            cum = 100 * sims[:h].sum(axis=0)
            out[h] = (100 * mean[:h].sum(), np.quantile(cum, LO), np.quantile(cum, HI))
        return out, o


def _design(df, keys):
    X = df[FEATURES].copy()
    for k in keys[1:]:
        X[f"fe_{k}"] = (df.key == k).astype(float)
    X.insert(0, "const", 1.0)
    return X.values


def _panel_fe(train, test, h):
    keys = sorted(train.key.unique())
    X, y = _design(train, keys), train[f"y{h}"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    p = _design(test, keys) @ beta
    return np.column_stack([p, p + np.quantile(resid, LO), p + np.quantile(resid, HI)]), beta


def _ml_X(df, mkt_mean):
    X = df[FEATURES].copy()
    X["mkt_mean"] = df.key.map(mkt_mean).values
    return X


def _rf(train, test, h, seed=0):
    mm = train.groupby("key")[f"y{h}"].mean()
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                               oob_score=True, n_jobs=-1, random_state=seed)
    rf.fit(_ml_X(train, mm), train[f"y{h}"])
    resid = train[f"y{h}"].values - rf.oob_prediction_
    p = rf.predict(_ml_X(test, mm))
    return np.column_stack([p, p + np.quantile(resid, LO), p + np.quantile(resid, HI)]), rf


def _xgb(train, test, h, seed=0):
    mm = train.groupby("key")[f"y{h}"].mean()
    Xtr, Xte, y = _ml_X(train, mm), _ml_X(test, mm), train[f"y{h}"]
    common = dict(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, random_state=seed, n_jobs=4)
    pt = XGBRegressor(objective="reg:squarederror", **common).fit(Xtr, y)
    q = XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array([LO, HI]), **common).fit(Xtr, y)
    p, qq = pt.predict(Xte), q.predict(Xte)
    lo, hi = np.minimum(qq[:, 0], p), np.maximum(qq[:, 1], p)
    return np.column_stack([p, lo, hi]), pt


# --------------------------------------------------------------------------- backtest
def backtest(feat: pd.DataFrame, monthly: pd.DataFrame, eval_keys=FOCUS, years: tuple[int, ...] | None = None):
    """Refit every model at each origin. `years` limits the run to some origin years, so that
    a long backtest can be done in parts; the parts together equal one full run."""
    logz = {k: np.log(g.set_index("date").zori_mf) for k, g in monthly.groupby("key")}
    last_origin = feat.origin.max()
    origins = sorted(o for o in feat.origin.unique() if o >= pd.Timestamp(BACKTEST_START))
    if years is not None:
        origins = [o for o in origins if pd.Timestamp(o).year in years]
    arima = ArimaModel()
    rows = []
    for i, T in enumerate(origins):
        T = pd.Timestamp(T)
        if T + pd.DateOffset(months=min(HORIZONS)) > last_origin:
            break
        test = feat[(feat.origin == T) & feat.key.isin(eval_keys)].sort_values("key")
        # ARIMA: one fit per market serves both horizons
        ar = {}
        for key in test.key:
            hist = logz[key].loc[: T - pd.DateOffset(months=1)]
            ar[key] = arima.predict(hist, T, key, HORIZONS)
        for h in HORIZONS:
            if T + pd.DateOffset(months=h) > last_origin:
                continue  # outcome not yet observed: nothing to score
            train = feat[(feat[f"known_at_{h}"] <= T)].dropna(subset=[f"y{h}"])
            preds = {"hist_mean": _hist_mean(train, test, h)}
            preds["arima"] = np.array([ar[k][0][h] for k in test.key])
            preds["panel_fe"], _ = _panel_fe(train, test, h)
            preds["rf"], preds["xgb"] = _rf(train, test, h)[0], _xgb(train, test, h)[0]
            ens = np.mean([preds[m][:, 0] for m in ["arima", "panel_fe", "rf", "xgb"]], axis=0)
            preds["ensemble"] = np.column_stack([ens, np.full_like(ens, np.nan), np.full_like(ens, np.nan)])
            for m, P in preds.items():
                for j, key in enumerate(test.key):
                    rows.append(dict(origin=T, key=key, horizon=h, model=m, pred=P[j, 0],
                                     lo_native=P[j, 1], hi_native=P[j, 2],
                                     actual=test[f"y{h}"].iloc[j], n_train=len(train)))
        if i % 12 == 0:
            print(f"  origin {T:%Y-%m}  ({i + 1}/{len(origins)})")
    bt = pd.DataFrame(rows)
    bt["error"] = bt.actual - bt.pred
    return bt, arima.order_cache


def add_conformal(bt: pd.DataFrame, min_origins: int = 12, window: int = 60) -> pd.DataFrame:
    """Real-time conformal interval: quantiles of errors realized by the origin."""
    bt = bt.sort_values(["model", "horizon", "origin", "key"]).copy()
    lo, hi = np.full(len(bt), np.nan), np.full(len(bt), np.nan)
    for (m, h), g in bt.groupby(["model", "horizon"]):
        origins = np.sort(g.origin.unique())
        for T in origins:
            realized = g[(g.origin + pd.DateOffset(months=h) <= T)]
            ro = np.sort(realized.origin.unique())[-window:]
            if len(ro) < min_origins:
                continue
            e = realized[realized.origin.isin(ro)].error.dropna()
            idx = g.index[g.origin == T]
            pos = bt.index.get_indexer(idx)
            lo[pos] = bt.loc[idx, "pred"].values + np.quantile(e, LO)
            hi[pos] = bt.loc[idx, "pred"].values + np.quantile(e, HI)
    bt["lo_conf"], bt["hi_conf"] = lo, hi
    return bt


def _interval_score(y, lo, hi, alpha=0.2):
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def _dm_pvalue(d: np.ndarray, h: int) -> float:
    """Two-sided Diebold-Mariano test with Newey-West variance (h-1 lags) and the
    small-sample correction of Harvey, Leybourne and Newbold (1997)."""
    from scipy.stats import t as student
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10:
        return np.nan
    dc = d - d.mean()
    v = dc @ dc / n
    for L in range(1, h):
        v += 2 * (1 - L / h) * (dc[L:] @ dc[:-L]) / n
    stat = d.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(2 * student.sf(abs(stat), n - 1))


def metrics(bt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, by_mkt = [], []
    base = bt[bt.model == "hist_mean"].set_index(["origin", "key", "horizon"]).error
    for (m, h), g in bt.groupby(["model", "horizon"]):
        e = g.error
        cn = g.dropna(subset=["lo_native"])
        cc = g.dropna(subset=["lo_conf"])
        # DM on the cross-market average squared-error differential per origin
        gi = g.set_index(["origin", "key", "horizon"])
        dl = (gi.error ** 2 - base.reindex(gi.index) ** 2).groupby(level="origin").mean().values
        flat = (gi.error ** 2 - gi.actual ** 2).groupby(level="origin").mean().values  # against "rents do not change"
        rows.append(dict(
            model=m, horizon=h, n=len(g), rmse=np.sqrt((e ** 2).mean()), mae=e.abs().mean(), bias=-e.mean(),
            skill_vs_hist=1 - (e ** 2).mean() / (base.loc[base.index.get_level_values("horizon") == h] ** 2).mean(),
            dm_p_vs_hist=_dm_pvalue(dl, h) if m != "hist_mean" else np.nan,
            rmse_no_change=np.sqrt((gi.actual ** 2).mean()), dm_p_vs_no_change=_dm_pvalue(flat, h),
            direction_hit=np.mean(np.sign(g.pred) == np.sign(g.actual)),
            cov_native=((cn.actual >= cn.lo_native) & (cn.actual <= cn.hi_native)).mean() if len(cn) else np.nan,
            width_native=(cn.hi_native - cn.lo_native).mean() if len(cn) else np.nan,
            iscore_native=_interval_score(cn.actual, cn.lo_native, cn.hi_native).mean() if len(cn) else np.nan,
            cov_conf=((cc.actual >= cc.lo_conf) & (cc.actual <= cc.hi_conf)).mean(),
            width_conf=(cc.hi_conf - cc.lo_conf).mean(),
            iscore_conf=_interval_score(cc.actual, cc.lo_conf, cc.hi_conf).mean(),
        ))
        for k, gk in g.groupby("key"):
            by_mkt.append(dict(model=m, horizon=h, key=k, rmse=np.sqrt((gk.error ** 2).mean()),
                               mae=gk.error.abs().mean(), bias=-gk.error.mean()))
        for per, (a, b) in {"2018-20": ("2018", "2020-12"), "2021-22": ("2021", "2022-12"),
                            "2023+": ("2023", "2030")}.items():
            gp = g[(g.origin >= a) & (g.origin <= b)]
            if len(gp):
                by_mkt.append(dict(model=m, horizon=h, key=f"period:{per}",
                                   rmse=np.sqrt((gp.error ** 2).mean()), mae=gp.error.abs().mean(),
                                   bias=-gp.error.mean()))
    return pd.DataFrame(rows), pd.DataFrame(by_mkt)


# --------------------------------------------------------------------------- live forecast
def latest_forecast(feat, monthly, bt):
    T = feat.origin.max()
    test = feat[(feat.origin == T) & feat.key.isin(FOCUS)].sort_values("key")
    logz = {k: np.log(g.set_index("date").zori_mf) for k, g in monthly.groupby("key")}
    arima = ArimaModel()
    rows, importances = [], []
    ar = {k: arima.predict(logz[k].loc[: T - pd.DateOffset(months=1)], T, k, HORIZONS)[0] for k in test.key}
    for h in HORIZONS:
        train = feat[feat[f"known_at_{h}"] <= T].dropna(subset=[f"y{h}"])
        preds = {"hist_mean": _hist_mean(train, test, h),
                 "arima": np.array([ar[k][h] for k in test.key])}
        preds["panel_fe"], beta = _panel_fe(train, test, h)
        preds["rf"], rf = _rf(train, test, h)
        preds["xgb"], xgb = _xgb(train, test, h)
        ens = np.mean([preds[m][:, 0] for m in ["arima", "panel_fe", "rf", "xgb"]], axis=0)
        preds["ensemble"] = np.column_stack([ens, ens * np.nan, ens * np.nan])
        for name, est in [("rf", rf.feature_importances_), ("xgb", xgb.feature_importances_)]:
            for f, v in zip(FEATURES + ["mkt_mean"], est):
                importances.append(dict(model=name, horizon=h, feature=f, importance=float(v)))
        for m, P in preds.items():
            g = bt[(bt.model == m) & (bt.horizon == h)].dropna(subset=["error"])
            recent = np.sort(g.origin.unique())[-60:]
            e = g[g.origin.isin(recent)].error
            for j, key in enumerate(test.key):
                rows.append(dict(origin=T, anchor=test.anchor.iloc[j], key=key, horizon=h, model=m,
                                 pred=P[j, 0], lo_native=P[j, 1], hi_native=P[j, 2],
                                 lo_conf=P[j, 0] + np.quantile(e, LO), hi_conf=P[j, 0] + np.quantile(e, HI),
                                 lo95_conf=P[j, 0] + np.quantile(e, 0.025), hi95_conf=P[j, 0] + np.quantile(e, 0.975)))
    return pd.DataFrame(rows), pd.DataFrame(importances)


def build():
    feat = pd.read_parquet(PROCESSED / "features.parquet")
    monthly = pd.read_parquet(PROCESSED / "monthly.parquet")
    print("Backtesting ...")
    bt, orders = backtest(feat, monthly)
    return save(add_conformal(bt), orders, feat, monthly)


def save(bt, orders, feat, monthly):
    m, mm = metrics(bt)
    fc, imp = latest_forecast(feat, monthly, bt)
    orders_df = pd.DataFrame([dict(key=k, year=y, order=str(o[0]), seasonal=str(o[1]))
                              for (k, y), o in orders.items()])
    for name, t in {"backtest": bt, "backtest_metrics": m, "backtest_by_market": mm,
                    "forecast_latest": fc, "feature_importance": imp, "arima_orders": orders_df}.items():
        t.to_parquet(PROCESSED / f"{name}.parquet", index=False)
    print(m.round(3).to_string())
    return bt, m, fc


if __name__ == "__main__":
    build()
