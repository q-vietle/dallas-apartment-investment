"""Download and tidy every source into data/interim/*.parquet.

Sources
-------
Zillow Research  : ZORI multifamily (Metro_zori_uc_mfr_sm_month) + all-homes ZORI
Census BPS       : monthly CBSA permits by structure type (ma*.txt to 2023, cbsa*.txt 2024+)
Census NRC       : national 5+ unit permits / starts / completions / under construction / authorized-not-started
BLS              : CES total nonfarm (SA), CES avg hourly earnings, LAUS unemployment rate, CPI
FRED             : 30y mortgage, 10y Treasury, fed funds (falls back to Freddie Mac / Treasury / NY Fed)
Census ACS 1-yr  : population, median HH income, housing units, tenure, vacancy, units in structure
"""
from __future__ import annotations

import io
import json
import re
import warnings

import numpy as np
import pandas as pd

from . import fetch
from .config import (BLS_NATIONAL, FRED_SERIES, INTERIM, METRO_COLS, METROS, bls_codes)

warnings.filterwarnings("ignore", category=UserWarning)
START_YEAR = 2011
END = pd.Timestamp.today().normalize()
metros = pd.DataFrame(METROS, columns=METRO_COLS)


def _save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df.to_parquet(INTERIM / f"{name}.parquet", index=False)
    print(f"  saved {name:<16} {df.shape}")
    return df


# --------------------------------------------------------------------------- Zillow
def zillow() -> pd.DataFrame:
    base = "https://files.zillowstatic.com/research/public_csvs/zori/"
    out = []
    for col, fname in [("zori_mf", "Metro_zori_uc_mfr_sm_month.csv"),
                       ("zori_all", "Metro_zori_uc_sfrcondomfr_sm_month.csv")]:
        p = fetch.get(base + fname, name=f"zillow_{fname}", refresh=True)
        d = pd.read_csv(p)
        names = dict(zip(metros.zillow, metros.key)) | {"United States": "US"}
        d = d[d.RegionName.isin(names)]
        long = d.melt(id_vars=["RegionID", "SizeRank", "RegionName", "RegionType", "StateName"],
                      var_name="date", value_name=col)
        long["key"] = long.RegionName.map(names)
        long["date"] = pd.to_datetime(long.date).dt.to_period("M").dt.to_timestamp()
        out.append(long[["key", "date", col]])
    z = out[0].merge(out[1], on=["key", "date"], how="outer").sort_values(["key", "date"])
    return _save(z, "zori")


# --------------------------------------------------------------------------- Census BPS
_BPS_OLD = "https://www2.census.gov/econ/bps/Metro%20(ending%202023)/ma{yy}{mm}c.txt"
_BPS_NEW = "https://www2.census.gov/econ/bps/CBSA%20(beginning%20Jan%202024)/cbsa{yy}{mm}c.txt"
_CBSA_ALIASES = {"31100": "31080"}  # Los Angeles code before the 2013 delineation


def _parse_bps(text: str) -> pd.DataFrame:
    rows = [r for r in text.splitlines()[3:] if r.strip()]
    d = pd.read_csv(io.StringIO("\n".join(rows)), header=None)
    d = d.iloc[:, :18]
    d.columns = ["date", "csa", "cbsa", "flag", "name",
                 "b1", "u1", "v1", "b2", "u2", "v2", "b34", "u34", "v34", "b5", "u5", "v5", "_"][:18]
    return d


def permits() -> pd.DataFrame:
    frames = []
    for per in pd.period_range(f"{START_YEAR}-01", END.to_period("M"), freq="M"):
        yy, mm = f"{per.year % 100:02d}", f"{per.month:02d}"
        url = (_BPS_NEW if per.year >= 2024 else _BPS_OLD).format(yy=yy, mm=mm)
        try:
            p = fetch.get(url, name=f"bps_{per.year}{mm}.txt", min_interval=0.2)
        except Exception:
            continue  # not yet published
        d = _parse_bps(p.read_text(errors="ignore"))
        d["cbsa"] = d.cbsa.astype(str).str.zfill(5).replace(_CBSA_ALIASES)
        d = d[d.cbsa.isin(metros.cbsa)]
        d["date"] = per.to_timestamp()
        frames.append(d)
    bps = pd.concat(frames)
    num = ["u1", "u2", "u34", "u5"]
    bps[num] = bps[num].apply(pd.to_numeric, errors="coerce")
    bps = bps.groupby(["cbsa", "date"], as_index=False)[num].sum()
    bps["permits_total"] = bps[num].sum(axis=1)
    bps = bps.rename(columns={"u1": "permits_1u", "u5": "permits_5p"})
    bps["permits_2_4"] = bps.u2 + bps.u34
    bps["key"] = bps.cbsa.map(dict(zip(metros.cbsa, metros.key)))
    cols = ["key", "date", "permits_total", "permits_1u", "permits_2_4", "permits_5p"]
    return _save(bps[cols].sort_values(["key", "date"]), "permits")


# --------------------------------------------------------------------------- Census NRC
def national_construction() -> pd.DataFrame:
    files = {"us_permits_5p": "permits_cust", "us_starts_5p": "starts_cust",
             "us_compl_5p": "comps_cust", "us_undercon_5p": "under_cust",
             "us_authnot_5p": "authnot_cust"}
    out = None
    for col, f in files.items():
        p = fetch.get(f"https://www.census.gov/construction/nrc/xls/{f}.xlsx",
                      name=f"nrc_{f}.xlsx", refresh=True)
        d = pd.read_excel(p, sheet_name="Not Seasonally Adjusted", header=None)
        d = d.iloc[6:, [0, 4]]
        d.columns = ["date", col]
        d["date"] = pd.to_datetime(d.date, errors="coerce")
        d[col] = pd.to_numeric(d[col], errors="coerce") * 1000  # thousands -> units
        d = d.dropna().query("date >= '2000-01-01'")
        d["date"] = d.date.dt.to_period("M").dt.to_timestamp()
        out = d if out is None else out.merge(d, on="date", how="outer")
    return _save(out.sort_values("date"), "us_construction")


# --------------------------------------------------------------------------- BLS
def bls() -> pd.DataFrame:
    series: dict[str, tuple[str, str]] = {}
    for m in metros.itertuples():
        for var, code in bls_codes(m.st, m.cbsa).items():
            series[code] = (m.key, var)
    for var, code in BLS_NATIONAL.items():
        series[code] = ("US", var)
    codes = list(series)
    windows = [(START_YEAR, START_YEAR + 9), (START_YEAR + 10, END.year)]
    rows = []
    for i in range(0, len(codes), 25):
        batch = codes[i:i + 25]
        for y0, y1 in windows:
            data = fetch.post_json(
                "https://api.bls.gov/publicAPI/v1/timeseries/data/",
                {"seriesid": batch, "startyear": str(y0), "endyear": str(y1)},
                name=f"bls_{i // 25}_{y0}_{y1}_{END:%Y%m}.json")
            for s in data["Results"]["series"]:
                key, var = series[s["seriesID"]]
                for obs in s["data"]:
                    if not obs["period"].startswith("M") or obs["period"] == "M13":
                        continue
                    rows.append((key, var, pd.Timestamp(int(obs["year"]), int(obs["period"][1:]), 1),
                                 pd.to_numeric(obs["value"], errors="coerce")))
    d = pd.DataFrame(rows, columns=["key", "var", "date", "value"]).drop_duplicates(["key", "var", "date"])
    wide = d.pivot_table(index=["key", "date"], columns="var", values="value").reset_index()
    missing = sorted({series[c] for c in codes} - set(map(tuple, d[["key", "var"]].drop_duplicates().values)))
    if missing:
        print("  BLS series not returned:", missing)
    return _save(wide.sort_values(["key", "date"]), "bls")


# --------------------------------------------------------------------------- FRED (+fallbacks)
def _fred(sid: str) -> pd.Series | None:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={START_YEAR}-01-01"
    try:
        # spaced by fetch.HOST_SPACING; if FRED blocks, back off 30s, 90s, 180s before falling back
        p = fetch.get(url, name=f"fred_{sid}_{END:%Y%m%d}.csv", retries=4, block_backoff=(30, 90, 180))
    except Exception as e:
        print(f"  FRED {sid} unavailable ({e}); using fallback source")
        return None
    d = pd.read_csv(p)
    d.columns = ["date", "value"]
    d["date"] = pd.to_datetime(d.date)
    return pd.to_numeric(d.set_index("date").value, errors="coerce").dropna()


def _fallback_mortgage() -> pd.Series:
    p = fetch.get("https://www.freddiemac.com/pmms/docs/PMMS_history.csv",
                  name=f"pmms_{END:%Y%m%d}.csv")
    d = pd.read_csv(p)
    return pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values,
                     index=pd.to_datetime(d.iloc[:, 0])).dropna()


def _fallback_ust10() -> pd.Series:
    parts = []
    for y in range(START_YEAR, END.year + 1):
        url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
               f"daily-treasury-rates.csv/{y}/all?type=daily_treasury_yield_curve"
               f"&field_tdr_date_value={y}&page&_format=csv")
        p = fetch.get(url, name=f"ust_{y}.csv", refresh=(y == END.year), min_interval=0.5)
        d = pd.read_csv(p)
        parts.append(pd.Series(d["10 Yr"].values, index=pd.to_datetime(d["Date"])))
    return pd.concat(parts).sort_index()


def _fallback_fedfunds() -> pd.Series:
    url = ("https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
           f"?startDate={START_YEAR}-01-01&endDate={END:%Y-%m-%d}")
    p = fetch.get(url, name=f"effr_{END:%Y%m%d}.json")
    d = pd.DataFrame(json.loads(p.read_text())["refRates"])
    return pd.Series(d.percentRate.values, index=pd.to_datetime(d.effectiveDate)).sort_index()


def rates() -> pd.DataFrame:
    fallbacks = {"mortgage30": _fallback_mortgage, "ust10": _fallback_ust10,
                 "fedfunds": _fallback_fedfunds}
    cols, source = {}, {}
    for var in ["mortgage30", "ust10", "fedfunds"]:
        s = _fred(FRED_SERIES[var])
        source[var] = f"FRED:{FRED_SERIES[var]}"
        if s is None:
            s = fallbacks[var]()
            source[var] = f"fallback:{fallbacks[var].__name__}"
        cols[var] = s.resample("MS").mean()
    d = pd.DataFrame(cols).loc[f"{START_YEAR}-01-01":].reset_index(names="date")
    print("  rate sources:", source)
    (INTERIM / "rate_sources.json").write_text(json.dumps(source, indent=1))
    return _save(d, "rates")


# --------------------------------------------------------------------------- ACS
ACS_TABLES = {
    "b01003": {"E001": "population"},
    "b19013": {"E001": "median_hh_income"},
    "b25001": {"E001": "housing_units"},
    "b25003": {"E002": "owner_occ", "E003": "renter_occ"},
    "b25004": {"E002": "vacant_for_rent", "E003": "rented_not_occ"},
    "b25024": {"E006": "s5_9", "E007": "s10_19", "E008": "s20_49", "E009": "s50p"},
    "b25064": {"E001": "median_gross_rent"},
}


def acs(years=range(2021, 2031)) -> pd.DataFrame:
    rows = []
    for y in years:
        for tbl, fields in ACS_TABLES.items():
            url = (f"https://www2.census.gov/programs-surveys/acs/summary_file/{y}/table-based-SF/"
                   f"data/1YRData/acsdt1y{y}-{tbl}.dat")
            try:
                p = fetch.get(url, name=f"acs_{y}_{tbl}.dat", min_interval=0.3, timeout=180)
            except Exception:
                break  # year not released
            d = pd.read_csv(p, sep="|", dtype=str)
            d["cbsa"] = d.GEO_ID.str.extract(r"^310M\d00US(\d{5})$")[0]
            d = d[d.cbsa.isin(metros.cbsa)]
            for code, var in fields.items():
                col = f"{tbl.upper()}_{code}"
                for c, v in zip(d.cbsa, pd.to_numeric(d[col], errors="coerce")):
                    rows.append((y, c, var, v))
    a = pd.DataFrame(rows, columns=["year", "cbsa", "var", "value"])
    a = a.pivot_table(index=["year", "cbsa"], columns="var", values="value").reset_index()
    a["stock_5p"] = a[["s5_9", "s10_19", "s20_49", "s50p"]].sum(axis=1)
    a["rental_vacancy"] = a.vacant_for_rent / (a.renter_occ + a.vacant_for_rent + a.rented_not_occ)
    a["key"] = a.cbsa.map(dict(zip(metros.cbsa, metros.key)))
    a = a.drop(columns=["s5_9", "s10_19", "s20_49", "s50p"])
    return _save(a.sort_values(["key", "year"]), "acs")


def run_all():
    print("Ingesting sources ...")
    zillow(); permits(); national_construction(); bls(); rates(); acs()


if __name__ == "__main__":
    run_all()
