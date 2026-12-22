"""End-to-end pipeline: ingest -> panel -> market research -> forecasts -> underwriting.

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
    ap.add_argument("--db", action="store_true", help="also load the tables into PostgreSQL (docker compose up -d)")
    a = ap.parse_args()
    t0 = time.time()
    if not a.skip_ingest:
        ingest.run_all()
    print("Building panel ..."); panel.build()
    print("Market research ..."); market.build()
    if not a.skip_backtest:
        print("Forecasting ..."); forecast.build()
    print("Underwriting ..."); underwriting.build()
    if a.db:
        print("Loading PostgreSQL ...")
        n = db.load_all()
        print(f"  {len(n)} tables loaded")
    print(f"Done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
