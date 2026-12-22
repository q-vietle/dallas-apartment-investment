"""Optional: load the tables into PostgreSQL. The dashboard reads the parquet files when no database runs."""
from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine, inspect, text

from .config import DATABASE_URL, INTERIM, METRO_COLS, METROS, PROCESSED

# Source-level tables (data/interim) and analysis outputs (data/processed)
RAW_TABLES = ["zori", "permits", "bls", "rates", "acs", "us_construction"]
INDEXES = {
    "monthly": ["key", "date"], "features": ["key", "origin"], "backtest": ["model", "horizon", "key"],
    "deliveries": ["key", "date"], "zori": ["key", "date"], "permits": ["key", "date"],
}


def engine(url: str = DATABASE_URL):
    return create_engine(url, pool_pre_ping=True)


def load_all(url: str = DATABASE_URL) -> list[str]:
    eng = engine(url)
    loaded = []
    with eng.begin() as con:
        con.execute(text("CREATE SCHEMA IF NOT EXISTS raw"))
        con.execute(text("CREATE SCHEMA IF NOT EXISTS mart"))
    pd.DataFrame(METROS, columns=METRO_COLS).to_sql("metros", eng, schema="mart", if_exists="replace", index=False)
    for name in RAW_TABLES:
        df = pd.read_parquet(INTERIM / f"{name}.parquet")
        df.to_sql(name, eng, schema="raw", if_exists="replace", index=False, chunksize=5000, method="multi")
        loaded.append(f"raw.{name}")
    for p in sorted(PROCESSED.glob("*.parquet")):
        df = pd.read_parquet(p)
        df.to_sql(p.stem, eng, schema="mart", if_exists="replace", index=False, chunksize=5000, method="multi")
        loaded.append(f"mart.{p.stem}")
    with eng.begin() as con:
        for t, cols in INDEXES.items():
            schema = "raw" if t in RAW_TABLES else "mart"
            con.execute(text(f'CREATE INDEX IF NOT EXISTS ix_{t} ON {schema}."{t}" ({", ".join(cols)})'))
    return loaded


def read(table: str, schema: str = "mart", url: str = DATABASE_URL) -> pd.DataFrame:
    return pd.read_sql_table(table, engine(url), schema=schema)


def available(url: str = DATABASE_URL) -> bool:
    try:
        return "market_summary" in inspect(engine(url)).get_table_names(schema="mart")
    except Exception:
        return False


if __name__ == "__main__":
    for t in load_all():
        print("  loaded", t)
