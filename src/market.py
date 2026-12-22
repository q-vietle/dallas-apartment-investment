"""Market research tables.

Outputs (data/processed/*.parquet):
  market_summary     latest snapshot per market (rent, supply, demand, affordability)
  lag_profile        permits -> future rent growth, by lead k (pooled FE regression + correlations)
  construction_kernel national permit -> completion lag kernel for 5+ unit buildings
  pipeline_national  national 5+ permits / starts / under construction / completions
  deliveries         estimated metro 5+ completions (kernel applied to metro permits)
  acs_check          estimated deliveries vs ACS change in 5+ unit stock
  driver_regression  12m-ahead rent growth on supply, demand and financing drivers (FE)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import least_squares
from scipy.stats import gamma

from .config import INTERIM, PROCESSED

KMAX = 60  # months


def _fe_ols(df: pd.DataFrame, y: str, xs: list[str], maxlags: int = 12, month_effects: bool = False):
    """OLS with market effects, and optionally month effects.

    Month effects remove whatever moves all markets at once, such as the national boom of 2021.
    Returns the fit with Driscoll-Kraay standard errors, the standard errors clustered by
    market, and the number of rows.
    """
    d = df[["key", "date", y] + xs].dropna().copy()
    for _ in range(50 if month_effects else 1):  # alternate until both means are zero (unbalanced panel)
        for c in [y] + xs:
            d[c] = d[c] - d.groupby("key")[c].transform("mean")
            if month_effects:
                d[c] = d[c] - d.groupby("date")[c].transform("mean")
    d = d.sort_values(["date", "key"])
    t = d.date.rank(method="dense").astype(int).values
    X = d[xs].values
    model = sm.OLS(d[y].values, X)
    res = model.fit(cov_type="hac-groupsum", cov_kwds={"time": t, "maxlags": maxlags})
    by_market = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.key)[0]})
    return res, by_market.bse, len(d)


# --------------------------------------------------------------------------- snapshot
def market_summary(mk: pd.DataFrame, dl: pd.DataFrame) -> pd.DataFrame:
    acs = pd.read_parquet(INTERIM / "acs.parquet")
    last_acs = acs.sort_values("year").groupby("key").tail(1).set_index("key")
    rows = []
    for key, g in mk.groupby("key"):
        g = g.set_index("date").sort_index()
        z = g.zori_mf.dropna()
        last = z.index.max()
        p = g.permits_5p_12m.dropna()
        e = g.emp.dropna()
        d = dl[dl.key == key].set_index("date").deliveries_5p
        peak = z.loc["2021":].idxmax()
        rows.append(dict(
            key=key, name=g.name.iloc[0], focus=bool(g.focus.iloc[0]),
            rent_month=last, zori_mf=z.iloc[-1],
            rent_yoy=100 * np.log(z.iloc[-1] / z.loc[last - pd.DateOffset(months=12)]),
            rent_cagr_3y=100 * ((z.iloc[-1] / z.loc[last - pd.DateOffset(months=36)]) ** (1 / 3) - 1),
            rent_vs_2019=100 * (z.iloc[-1] / z.loc["2019-12-01"] - 1),
            rent_peak_month=peak, rent_vs_peak=100 * (z.iloc[-1] / z.max() - 1) if z.idxmax() >= pd.Timestamp("2021") else 100 * (z.iloc[-1] / z.loc[peak] - 1),
            rent_vol=g.rent_yoy.loc["2016":].std(),
            permits_month=p.index.max(),
            mf_permits_12m=p.iloc[-1],
            mf_permits_pct_stock=g.mf_permits_pct_stock.dropna().iloc[-1],
            mf_permits_peak_12m=p.loc["2019":].max(),
            mf_permits_peak_month=p.loc["2019":].idxmax(),
            mf_permits_vs_peak=100 * (p.iloc[-1] / p.loc["2019":].max() - 1),
            est_deliveries_12m=d.loc[:p.index.max()].tail(12).sum(),
            est_deliveries_next12=d.loc[p.index.max() + pd.DateOffset(months=1):].head(12).sum(),
            stock_5p=g.stock_5p.dropna().iloc[-1],
            emp_month=e.index.max(), emp_k=e.iloc[-1],
            emp_yoy=g.emp_yoy.dropna().iloc[-1],
            jobs_added_12m=g.jobs_added_12m.dropna().iloc[-1],
            emp_cagr_5y=100 * ((e.iloc[-1] / e.loc[e.index.max() - pd.DateOffset(months=60)]) ** 0.2 - 1),
            jobs_per_permit=g.jobs_per_permit.dropna().iloc[-1],
            unemp=g.unemp.dropna().iloc[-1],
            ahe_yoy=g.ahe_yoy.dropna().iloc[-1],
            acs_year=int(last_acs.loc[key, "year"]),
            population=last_acs.loc[key, "population"],
            median_hh_income=last_acs.loc[key, "median_hh_income"],
            rental_vacancy=100 * last_acs.loc[key, "rental_vacancy"],
            renter_share=100 * last_acs.loc[key, "renter_occ"] / (last_acs.loc[key, "renter_occ"] + last_acs.loc[key, "owner_occ"]),
        ))
    s = pd.DataFrame(rows)
    s["est_deliveries_next12_pct"] = 100 * s.est_deliveries_next12 / s.stock_5p
    s["rent_to_income"] = 100 * 12 * s.zori_mf / s.median_hh_income
    return s


# --------------------------------------------------------------------------- lag structure
def lag_profile(mk: pd.DataFrame) -> pd.DataFrame:
    """Effect of today's MF permit intensity on rent growth k months later.

    For each lead k: rent_yoy(t+k) = a_i + b_k * permits_pct(t) + c_k * emp_yoy(t+k) + e,
    pooled over 24 metros with market effects, then again with month effects (columns
    *_month_fe), which compares metros with each other in the same month. se_* are
    Driscoll-Kraay standard errors and se_market_* are clustered by market.
    Also reports the within-market correlation, pooled and for each focus market.
    """
    d = mk[["key", "date", "focus", "rent_yoy", "mf_permits_pct_stock", "emp_yoy"]].copy()
    rows = []
    for k in range(0, 49, 3):
        d["rent_lead"] = d.groupby("key").rent_yoy.shift(-k)
        d["emp_lead"] = d.groupby("key").emp_yoy.shift(-k)
        xs = ["mf_permits_pct_stock", "emp_lead"]
        res, by_market, n = _fe_ols(d, "rent_lead", xs, maxlags=12 + k // 2)
        res2, by_market2, _ = _fe_ols(d, "rent_lead", xs, maxlags=12 + k // 2, month_effects=True)
        dm = d.dropna(subset=["rent_lead", "mf_permits_pct_stock"]).copy()
        for c in ["rent_lead", "mf_permits_pct_stock"]:
            dm[c] -= dm.groupby("key")[c].transform("mean")
        row = dict(lead=k, beta_permits=res.params[0], se_permits=res.bse[0], se_market_permits=by_market[0],
                   beta_permits_month_fe=res2.params[0], se_permits_month_fe=res2.bse[0],
                   se_market_permits_month_fe=by_market2[0],
                   beta_emp=res.params[1], se_emp=res.bse[1], n=n,
                   corr_pooled=dm[["rent_lead", "mf_permits_pct_stock"]].corr().iloc[0, 1])
        for key, g in d[d.focus].groupby("key"):
            row[f"corr_{key}"] = g[["rent_lead", "mf_permits_pct_stock"]].corr().iloc[0, 1]
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- permits vs completions
def _kernel(params, k=np.arange(KMAX + 1)):
    c, shape, scale = params
    w = gamma.pdf(k + 0.5, shape, scale=scale)
    return c * w / w.sum()


def construction_kernel() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    us = pd.read_parquet(INTERIM / "us_construction.parquet").set_index("date").sort_index()
    p = us.us_permits_5p.rolling(12).sum()
    c = us.us_compl_5p.rolling(12).sum()
    s = us.us_starts_5p.rolling(12).sum()
    data = pd.DataFrame({"p": p, "c": c, "s": s}).dropna()
    P = np.column_stack([data.p.shift(k) for k in range(KMAX + 1)])
    ok = ~np.isnan(P).any(axis=1)
    P, C = P[ok], data.c.values[ok]

    def resid(theta):
        return (P @ _kernel(theta) - C) / 1e4

    fit = least_squares(resid, x0=[0.9, 4.0, 5.0], bounds=([0.5, 1.0, 0.5], [1.2, 30.0, 30.0]))
    w = _kernel(fit.x)
    fitted = pd.Series(P @ w, index=data.index[ok])
    k = np.arange(KMAX + 1)
    stats = dict(completion_rate=float(w.sum()), mean_lag=float((k * w).sum() / w.sum()),
                 peak_lag=int(k[w.argmax()]),
                 median_lag=int(k[np.searchsorted(np.cumsum(w) / w.sum(), 0.5)]),
                 r2=float(1 - np.var(C - P @ w) / np.var(C)),
                 sample=f"{data.index[ok].min():%Y-%m}..{data.index[ok].max():%Y-%m}")
    # starts follow permits almost one-for-one; report the 12m-sum ratio
    stats["starts_to_permits"] = float((data.s / data.p).loc["2015":].mean())
    kern = pd.DataFrame({"lag": k, "weight": w, "cum_share": np.cumsum(w) / w.sum()})
    nat = us.loc["2012":].copy()
    nat["fitted_compl_12m"] = fitted
    nat["permits_12m"], nat["starts_12m"], nat["compl_12m"] = p, s, c
    return kern, stats, nat.reset_index()


def metro_deliveries(mk: pd.DataFrame, kern: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
    """Apply the national kernel to metro 5+ permits; extends `horizon` months past the
    last permit month using permits already issued (the known pipeline)."""
    w = kern.weight.values
    out = []
    for key, g in mk.groupby("key"):
        s = g.set_index("date").permits_5p.dropna()
        idx = pd.date_range(s.index.min(), s.index.max() + pd.DateOffset(months=horizon), freq="MS")
        s = s.reindex(idx).fillna(0.0)
        est = np.convolve(s.values, w)[: len(s)]
        dd = pd.DataFrame({"date": idx, "deliveries_5p": est, "key": key})
        dd["known_pipeline_only"] = dd.date > g.set_index("date").permits_5p.dropna().index.max()
        out.append(dd[dd.date >= "2014-01-01"])
    return pd.concat(out, ignore_index=True)


def acs_check(dl: pd.DataFrame) -> pd.DataFrame:
    acs = pd.read_parquet(INTERIM / "acs.parquet")[["key", "year", "stock_5p"]].sort_values(["key", "year"])
    acs["acs_change_5p"] = acs.groupby("key").stock_5p.diff()
    d = dl.copy()
    # ACS year Y ~ average of the calendar year; change Y-1 -> Y ~ deliveries Jul(Y-1)..Jun(Y)
    d["acs_year"] = np.where(d.date.dt.month >= 7, d.date.dt.year + 1, d.date.dt.year)
    est = d.groupby(["key", "acs_year"]).deliveries_5p.sum().rename("est_deliveries").reset_index()
    out = acs.merge(est, left_on=["key", "year"], right_on=["key", "acs_year"], how="left").dropna(subset=["acs_change_5p"])
    return out.drop(columns="acs_year")


# --------------------------------------------------------------------------- drivers
def driver_regression() -> pd.DataFrame:
    f = pd.read_parquet(PROCESSED / "features.parquet").rename(columns={"origin": "date"})
    xs = ["rent_g12", "emp_g12", "pipeline_12_23_pct", "mf_permits_pct", "mortgage_chg12", "unemp_chg12"]
    rows = []
    for h in (6, 12):
        sd = f[xs].std()
        z = f.copy()
        z[xs] = (z[xs] - z[xs].mean()) / sd
        res, _, n = _fe_ols(z, f"y{h}", xs, maxlags=h + 6)
        for i, x in enumerate(xs):
            rows.append(dict(horizon=h, variable=x, coef_per_sd=res.params[i], se=res.bse[i],
                             t=res.tvalues[i], p=res.pvalues[i], sd=sd[x], n=n, r2_within=res.rsquared))
    return pd.DataFrame(rows)


def build():
    mk = pd.read_parquet(PROCESSED / "monthly.parquet")
    kern, kstats, nat = construction_kernel()
    dl = metro_deliveries(mk, kern)
    tables = {
        "construction_kernel": kern,
        "pipeline_national": nat,
        "deliveries": dl,
        "acs_check": acs_check(dl),
        "market_summary": market_summary(mk, dl),
        "lag_profile": lag_profile(mk),
        "driver_regression": driver_regression(),
        "kernel_stats": pd.DataFrame([kstats]),
    }
    for n, t in tables.items():
        t.to_parquet(PROCESSED / f"{n}.parquet", index=False)
    print("  kernel:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in kstats.items()})
    return tables


if __name__ == "__main__":
    build()
