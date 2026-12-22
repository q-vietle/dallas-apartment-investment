# Should an investor buy this Dallas apartment building?

**Not at the asking price of $38.0 million.** Rents in Dallas are forecast to be flat over the next year. At that price the investor earns 2.7% a year on the money put in, against a 10% target, and has a 29% chance of reaching the target. **The highest price that works is $33.3 million**, or $28.3 million for a 75% chance.

[Try the calculator](https://q-vietle.github.io/projects/dallas-underwriting/) · [Two-page investment memo (PDF)](reports/memo.pdf)

The building is a typical 200-unit property with assumptions I chose. The market data are real: Zillow rents, Census building permits, Bureau of Labor Statistics jobs, interest rates and Census population data for 24 metro areas.

## What supports the answer

| Question | Finding |
|---|---|
| Will rents rise? | 0.0% over the next 12 months, with an 80% range of −5.0% to +8.5% |
| Can the forecast be trusted? | Its error since 2018 is 39% lower than using each city's historical average (p = 0.004) |
| Why is Dallas weak? | New building permits still equal 2.4% of existing apartments a year. Permits weigh on rents most 30 to 33 months later |
| Is the debt safe? | Income covers loan payments 1.22 times in year one. Many lenders want 1.25 |
| Where would I look instead? | Atlanta: permits are down 45% from their peak and it has the highest rent forecast of the six cities |

## What makes the forecast fair

- **Only information available at the time.** Each past forecast uses data as they had been published by that month. Job figures are one month old, permits two.
- **Simple methods as rivals.** Averaging four models beat each one alone. The regression model alone did *worse* than the historical average at 12 months.
- **Honest ranges.** The models' own 80% ranges contained the truth only 25% to 72% of the time. I replaced them with ranges based on past errors. These are better but still too narrow, 55% to 75%, mostly because of 2021-22.

## Limits

The rent, expenses and price of the building are assumptions, listed in `src/config.py`. The data are today's revised figures, not the versions first published. Published vacancy and permit data describe metro areas, not a neighbourhood.

## What is inside

| Part | What | Where |
|---|---|---|
| A | Market research: rent growth, supply vs. stock, jobs, permit→rent lags, permits vs. completions | `src/market.py` |
| B | Forecasts (historical mean, ARIMA, panel FE, Random Forest, XGBoost, ensemble), 6 & 12 months, rolling-origin backtest with publication lags, interval evaluation | `src/forecast.py` |
| C | Underwriting a 200-unit Dallas complex: NOI, cap rate, DCF, NPV, IRR, DSCR, equity multiple, break-even occupancy, scenarios, Monte Carlo with forecast uncertainty, maximum price | `src/underwriting.py` |
| D | Streamlit + Plotly + PostgreSQL dashboard: a **Price vs. Value** page (is the asking price high or low against the simulated distribution of the property's value?) plus 4 detail pages | `dashboard/` |
| E | Two-page investment memo | `reports/memo.html` (+ `memo.pdf`); charts drawn by `python -m reports.memo_charts` |

## Run it

```bash
pip install -r requirements.txt
docker compose up -d                 # PostgreSQL 16 on localhost:5432 (apt/apt, db "apartment")
python run_pipeline.py               # ingest -> panel -> A -> B -> C -> load PostgreSQL (~5 min)
streamlit run dashboard/app.py       # http://localhost:8501
python -m pytest                     # 10 checks, including loan and IRR arithmetic
```

`python run_pipeline.py --skip-ingest --skip-backtest` reruns everything except downloads and the
backtest (the slow step). Set `DATABASE_URL` to use another database. If PostgreSQL is unreachable
the dashboard falls back to the parquet copies in `data/processed/` and says so in the sidebar.

## Data

| Source | Series | Notes |
|---|---|---|
| Zillow Research | ZORI multifamily (`Metro_zori_uc_mfr_sm_month`), all-homes ZORI | 2015-01 → latest; smoothed, not seasonally adjusted |
| Census Building Permits Survey | Monthly CBSA permits by structure (1, 2–4, 5+ units) | `ma*.txt` to 2023, `cbsa*.txt` from 2024 |
| Census New Residential Construction | US 5+ unit permits, starts, completions, under construction | Used to estimate the permit→completion kernel |
| BLS | CES total nonfarm (SA), CES avg hourly earnings, LAUS unemployment, CPI | Public API v1 (no key; 25 requests/day, cached) |
| FRED | 10-year Treasury, 30-year mortgage, fed funds | Keyless CSV endpoint. `src/fetch.py` spaces calls per host (FRED 8 s, BLS 2 s, Census 0.3–1 s) and, if FRED still throttles, waits 30/90/180 s and retries; after that it falls back to the original publishers (Freddie Mac PMMS, US Treasury, NY Fed). `data/interim/rate_sources.json` records which was used |
| Census ACS 1-year | Population, median HH income, housing units, tenure, vacancy, units in structure | Table-based summary files (2021+), no API key needed |

All downloads are cached in `data/raw/`.

## Method notes

**Real-time (pseudo out-of-sample) design.** A forecast made at the end of month *T* only uses
each source as published by then: ZORI for *T−1*, metro permits *T−2*, CES jobs *T−1*, LAUS
unemployment *T−2*, CPI *T−1*, market rates *T*, and ACS year *Y* from September *Y+1* (`src/config.py:PUB_LAG`).
A training row joins a model only after its own target has been published. Limitation: the
series are current vintages, not archived vintages, so later revisions (notably CES benchmark
revisions and Zillow methodology updates) are not reproduced.

**Permits ≠ completions.** A gamma-shaped lag kernel fitted to national 5+ unit permits and
completions (12-month sums) finds ~81% of permitted units are completed, with a mean lag of
~23 months. Applying it to metro permits gives estimated deliveries. ACS 5+ stock growth runs
about 1.5× these estimates, so treat them as a lower bound.

**Intervals.** Each model's native 80% interval is scored against a real-time conformal interval
(point + 10th/90th percentiles of the model's own errors that had already been realised by the
origin). The underwriting Monte Carlo draws year-1 rent growth from exactly that error
distribution, so forecast uncertainty enters the cash flows.

**Underwriting conventions** (all illustrative; see `src/config.py:UW`): 6.75% fixed-rate loan
with 30-year amortisation, $300/unit/yr reserves, 1.5% closing and 2% selling costs, 3% expense
growth, exit cap = going-in cap + 25 bp, non-recourse (equity proceeds at sale floored at zero).
Opex is fixed in dollars after year 1, so it does not fall when occupancy falls.

## Layout

```
src/            config, ingest, panel (real-time features), market, forecast, underwriting, db
tests/          underwriting arithmetic, saved results and forecast timing
dashboard/      app.py + pages/ (Price vs. Value; detail: Market Overview, Supply & Demand, Forecast & Risk, Investment Simulator)
reports/        memo.html, memo.pdf, memo_charts.py
data/           raw/ (downloads), interim/ (tidy sources), processed/ (analysis tables), export/ (CSV copies)
```
