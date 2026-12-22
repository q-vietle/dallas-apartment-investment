"""End-to-end pipeline: ingest -> panel -> market research -> forecasts -> underwriting -> PostgreSQL.

    python run_pipeline.py              # everything
    python run_pipeline.py --skip-ingest --skip-backtest
"""
import argparse
import time

from src import db, forecast, ingest, market, panel, underwriting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ingest", action="store_true", help="reuse data/interim")
    ap.add_argument("--skip-backtest", action="store_true", help="reuse backtest outputs (slowest step)")
    ap.add_argument("--no-db", action="store_true", help="do not load PostgreSQL")
    a = ap.parse_args()
    t0 = time.time()
    if not a.skip_ingest:
        ingest.run_all()
    print("Building panel ..."); panel.build()
    print("Part A: market research ..."); market.build()
    if not a.skip_backtest:
        print("Part B: forecasting ..."); forecast.build()
    print("Part C: underwriting ..."); underwriting.build()
    if not a.no_db:
        print("Loading PostgreSQL ...")
        n = db.load_all()
        print(f"  {len(n)} tables loaded")
    print(f"Done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
