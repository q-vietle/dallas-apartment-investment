"""Build (1) a reference-month panel for market research and (2) a real-time
feature matrix indexed by forecast origin, respecting publication lags.

Real-time convention
--------------------
A forecast made at the END of month T may only use, for each source, the
value for month T - PUB_LAG[source]. Zillow publishes month m around mid m+1,
so the latest rent level known at origin T is month a = T-1 (the "anchor").
Targets are cumulative log rent growth from the anchor:

    y_h(T) = 100 * [log ZORI(a+h) - log ZORI(a)],   h in {6, 12}

y_h(T) itself becomes known at origin T+h. Rows only enter a model's training
set once their target is known at that model's origin (no look-ahead).

Housing stock denominators come from ACS 1-year (released each September for
the prior year). ACS table files are only published in table form from 2021,
so earlier years are back-cast by perpetual inventory (stock_{Y-1} = stock_Y -
deliveries_Y, deliveries ~ 0.9 x permits two years earlier). That back-cast
uses the 2021 level and is the one place a later-published number scales an
earlier denominator; it shifts levels only, not the timing of supply shocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ACS_RELEASE_MONTH, HORIZONS, INTERIM, METRO_COLS, METROS, PROCESSED, PUB_LAG

metros = pd.DataFrame(METROS, columns=METRO_COLS)


def _load(name):
    return pd.read_parquet(INTERIM / f"{name}.parquet")


def annual_stock() -> pd.DataFrame:
    """ACS annual stock by metro, 2011-latest, with perpetual-inventory back-cast."""
    acs = _load("acs")
    per = _load("permits")
    per["year"] = per.date.dt.year
    py = per.groupby(["key", "year"])[["permits_5p", "permits_total"]].sum()
    out = []
    for key, g in acs.groupby("key"):
        g = g.set_index("year").sort_index()
        first = g.index.min()
        rows = g.to_dict("index")
        stock5, hu = g.loc[first, "stock_5p"], g.loc[first, "housing_units"]
        for y in range(first - 1, 2010, -1):
            # deliveries during year y+1 ~ 0.9 x permits issued in year y-1
            d5 = 0.9 * py.loc[(key, y - 1), "permits_5p"] if (key, y - 1) in py.index else 0
            dt = 0.92 * py.loc[(key, y - 1), "permits_total"] if (key, y - 1) in py.index else 0
            stock5, hu = stock5 - d5, hu - dt
            rows[y] = {"stock_5p": stock5, "housing_units": hu, "backcast": True}
        d = pd.DataFrame.from_dict(rows, orient="index").rename_axis("year").reset_index()
        d["key"] = key
        out.append(d)
    s = pd.concat(out).sort_values(["key", "year"])
    s["backcast"] = s["backcast"].astype("boolean").fillna(False).astype(bool)
    # fill other ACS fields backwards with the earliest observed value (descriptive only)
    other = [c for c in s.columns if c not in ("key", "year", "backcast")]
    s[other] = s.groupby("key")[other].bfill()
    return s


def reference_panel() -> pd.DataFrame:
    """Month-by-market panel aligned on the reference month (no lags)."""
    z = _load("zori")
    per = _load("permits")
    bls = _load("bls")
    rates = _load("rates")
    us_c = _load("us_construction")
    stock = annual_stock()

    us = z[z.key == "US"][["date", "zori_mf"]].rename(columns={"zori_mf": "us_zori_mf"})
    cpi = bls[bls.key == "US"][["date", "cpi", "cpi_rent"]]
    # up to the latest month with market rates, which is the latest possible forecast origin
    months = pd.date_range("2011-01-01", rates.date.max(), freq="MS")
    grid = pd.MultiIndex.from_product([metros.key, months], names=["key", "date"]).to_frame(index=False)
    mk = grid.merge(z[z.key != "US"], on=["key", "date"], how="left")
    mk = mk.merge(per, on=["key", "date"], how="left")
    mk = mk.merge(bls[bls.key != "US"][["key", "date", "emp", "ahe", "unemp"]], on=["key", "date"], how="left")
    mk = mk.merge(us, on="date", how="left").merge(cpi, on="date", how="left")
    mk = mk.merge(rates, on="date", how="left").merge(us_c, on="date", how="left")
    mk = mk[mk.date >= "2011-01-01"].sort_values(["key", "date"]).reset_index(drop=True)

    # monthly stock: ACS value centered on July of each year, linearly interpolated
    st = stock.assign(date=pd.to_datetime(stock.year.astype(str) + "-07-01"))
    st = st[["key", "date", "stock_5p", "housing_units", "renter_occ", "population",
             "median_hh_income", "rental_vacancy"]]
    mk = mk.merge(st, on=["key", "date"], how="left")
    for c in ["stock_5p", "housing_units", "renter_occ", "population", "median_hh_income"]:
        mk[c] = mk.groupby("key")[c].transform(lambda s: s.interpolate(limit_direction="both"))

    g = mk.groupby("key")
    lz = np.log(mk.zori_mf)
    mk["rent_yoy"] = 100 * (lz - g.zori_mf.shift(12).pipe(np.log))
    mk["rent_mom_ann"] = 1200 * (lz - g.zori_mf.shift(1).pipe(np.log))
    mk["us_rent_yoy"] = 100 * np.log(mk.us_zori_mf / g.us_zori_mf.shift(12))
    mk["rent_all_yoy"] = 100 * np.log(mk.zori_all / g.zori_all.shift(12))
    mk["emp_yoy"] = 100 * np.log(mk.emp / g.emp.shift(12))
    mk["jobs_added_12m"] = 1000 * (mk.emp - g.emp.shift(12))
    mk["ahe_yoy"] = 100 * np.log(mk.ahe / g.ahe.shift(12))
    mk["unemp_chg12"] = mk.unemp - g.unemp.shift(12)
    for c in ["permits_5p", "permits_total", "permits_1u"]:
        mk[f"{c}_12m"] = g[c].transform(lambda s: s.rolling(12, min_periods=12).sum())
    mk["mf_permits_pct_stock"] = 100 * mk.permits_5p_12m / mk.stock_5p
    mk["permits_per_1000_hu"] = 1000 * mk.permits_total_12m / mk.housing_units
    mk["jobs_per_permit"] = mk.jobs_added_12m / mk.permits_total_12m
    mk["cpi_yoy"] = 100 * np.log(mk.cpi / g.cpi.shift(12))
    mk["cpi_rent_yoy"] = 100 * np.log(mk.cpi_rent / g.cpi_rent.shift(12))
    mk = mk.merge(metros[["key", "name", "focus"]], on="key", how="left")
    mk.to_parquet(PROCESSED / "monthly.parquet", index=False)
    stock.to_parquet(PROCESSED / "annual_stock.parquet", index=False)
    return mk


def _shift(df: pd.DataFrame, col: str, lag: int) -> pd.Series:
    return df.groupby("key")[col].shift(lag)


def realtime_features(mk: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """One row per (market, origin T). Every feature lagged by its publication lag."""
    stock = pd.read_parquet(PROCESSED / "annual_stock.parquet")
    d = mk[["key", "date", "zori_mf", "us_zori_mf", "emp", "ahe", "unemp", "permits_5p",
            "permits_total", "mortgage30", "ust10", "fedfunds", "cpi"]].copy()
    d = d.rename(columns={"date": "origin"}).sort_values(["key", "origin"]).reset_index(drop=True)
    # isolated missing months (e.g. Oct-2025 CPI/LAUS never published during the federal
    # shutdown): carry the last published value forward, at most 2 months - backward-looking only
    for c in ["emp", "ahe", "unemp", "cpi"]:
        d[c] = d.groupby("key")[c].ffill(limit=2)
    L = PUB_LAG
    g = d.groupby("key")
    lz = np.log(d.zori_mf)
    za = g.zori_mf.shift(L["zori"])                   # anchor level, month T-1
    f = d[["key", "origin"]].copy()
    f["anchor"] = f.origin - pd.DateOffset(months=L["zori"])
    lza = np.log(za)
    f["rent_g1_ann"] = 1200 * (lza - np.log(g.zori_mf.shift(L["zori"] + 1)))
    f["rent_g3_ann"] = 400 * (lza - np.log(g.zori_mf.shift(L["zori"] + 3)))
    f["rent_g12"] = 100 * (lza - np.log(g.zori_mf.shift(L["zori"] + 12)))
    f["us_rent_g12"] = 100 * (np.log(g.us_zori_mf.shift(L["zori"])) - np.log(g.us_zori_mf.shift(L["zori"] + 12)))
    f["emp_g12"] = 100 * (np.log(g.emp.shift(L["emp"])) - np.log(g.emp.shift(L["emp"] + 12)))
    f["emp_g3_ann"] = 400 * (np.log(g.emp.shift(L["emp"])) - np.log(g.emp.shift(L["emp"] + 3)))
    f["ahe_g12"] = 100 * (np.log(g.ahe.shift(L["ahe"])) - np.log(g.ahe.shift(L["ahe"] + 12)))
    f["unemp"] = g.unemp.shift(L["unemp"])
    f["unemp_chg12"] = f.unemp - g.unemp.shift(L["unemp"] + 12)
    f["cpi_g12"] = 100 * (np.log(g.cpi.shift(L["cpi"])) - np.log(g.cpi.shift(L["cpi"] + 12)))
    f["mortgage30"] = g.mortgage30.shift(L["rates"])
    f["mortgage_chg12"] = f.mortgage30 - g.mortgage30.shift(L["rates"] + 12)
    f["ust10_chg12"] = g.ust10.shift(L["rates"]) - g.ust10.shift(L["rates"] + 12)

    # supply: permits known at T (month T-2), scaled by real-time ACS stock
    lp = L["permits"]
    roll = lambda col, a, b: g[col].transform(  # noqa: E731  sum over months T-lp-b .. T-lp-a
        lambda s: s.shift(lp + a).rolling(b - a + 1, min_periods=b - a + 1).sum())
    f["_p5_0_11"] = roll("permits_5p", 0, 11)
    f["_p5_12_23"] = roll("permits_5p", 12, 23)
    f["_p5_24_35"] = roll("permits_5p", 24, 35)
    f["_pt_0_11"] = roll("permits_total", 0, 11)
    acs_year = np.where(f.origin.dt.month >= ACS_RELEASE_MONTH, f.origin.dt.year - 1, f.origin.dt.year - 2)
    f["acs_year"] = acs_year
    f = f.merge(stock[["key", "year", "stock_5p", "housing_units"]].rename(columns={"year": "acs_year"}),
                on=["key", "acs_year"], how="left")
    f["mf_permits_pct"] = 100 * f._p5_0_11 / f.stock_5p          # newest permits (delivering in ~2y)
    f["pipeline_12_23_pct"] = 100 * f._p5_12_23 / f.stock_5p     # permits likely delivering now
    f["pipeline_24_35_pct"] = 100 * f._p5_24_35 / f.stock_5p     # recently delivered
    f["permits_per_1000_hu"] = 1000 * f._pt_0_11 / f.housing_units
    f["demand_supply_gap"] = f.emp_g12 - f.pipeline_12_23_pct
    m = f.anchor.dt.month
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)

    # targets
    for h in HORIZONS:
        f[f"y{h}"] = 100 * (np.log(g.zori_mf.shift(L["zori"] - h)) - lza)
        f[f"known_at_{h}"] = f.origin + pd.DateOffset(months=h)
    f["log_zori_anchor"] = lza
    f = f.drop(columns=[c for c in f.columns if c.startswith("_")])
    f = f.dropna(subset=["rent_g12", "emp_g12", "pipeline_24_35_pct"])
    if save:
        f.to_parquet(PROCESSED / "features.parquet", index=False)
    return f


FEATURES = ["rent_g1_ann", "rent_g3_ann", "rent_g12", "us_rent_g12", "emp_g12", "emp_g3_ann",
            "ahe_g12", "unemp", "unemp_chg12", "cpi_g12", "mortgage30", "mortgage_chg12",
            "ust10_chg12", "mf_permits_pct", "pipeline_12_23_pct", "pipeline_24_35_pct",
            "permits_per_1000_hu", "demand_supply_gap", "month_sin", "month_cos"]


def build():
    mk = reference_panel()
    f = realtime_features(mk)
    print(f"  monthly panel {mk.shape}, real-time features {f.shape}, "
          f"origins {f.origin.min():%Y-%m}..{f.origin.max():%Y-%m}")
    return mk, f


if __name__ == "__main__":
    build()
