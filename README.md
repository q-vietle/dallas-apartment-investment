# Should an investor buy this Dallas apartment building?

200 units, asking price $38.0 million. The building is a typical one with assumptions I chose. Everything about the market is real: Zillow rents, building permits, jobs, interest rates and population for 24 metro areas.

[Try the calculator](https://q-vietle.github.io/projects/dallas-underwriting/) · [Two-page memo (PDF)](reports/memo.pdf)

## A normal year depends on one boom

<p align="center"><img src="reports/figures/rent_growth.png" width="860" alt="Yearly rent growth in six cities: a spike in 2021 and 2022, then flat or falling"></p>

A typical Dallas apartment rented for $1,150 in November 2016 and $1,477 ten years later, which is 2.5% a year. But $299 of that $327 increase came in two years, up to November 2022. Since then rents have slipped by 1.1% a year. So the price depends first of all on what one believes about rents.

New supply is the main reason for the weakness. Permits for new apartments still equal 2.4% of the existing stock a year, and permits weigh on rents most about two and a half years later.

## How good is the rent forecast?

The forecast averages four models: ARIMA, a regression across cities, a random forest and XGBoost. In a backtest where each forecast only used data already published at the time, the average clearly beat the usual yardstick, each city's own past growth (p = 0.004).

A plainer yardstick is harder to beat: rents do not change.

<p align="center"><img src="reports/figures/yardsticks.png" width="820" alt="Forecast error by year for three methods. The no-change guess is as good as the model outside 2020 and 2021"></p>

Outside the boom, that guess is as good as the four models or better in every year but one. The usual yardstick was easy to beat because it carries the boom inside it. Over the whole period the forecast is still ahead of "no change", but the difference could be chance (p = 0.22).

It also misses in one direction:

<p align="center"><img src="reports/figures/forecast_dallas.png" width="820" alt="Forecast and actual rent growth for Dallas since 2018"></p>

Since mid-2022 it has been too high for Dallas by 2.3 points on average. So today's forecast of 0.0% for the next year (80% range -5.0% to +8.5%) is on the hopeful side.

## What that means for the price

Here is the purchase under four different futures for rents.

<p align="center"><img src="reports/figures/max_price.png" width="760" alt="Highest price that earns 10 percent a year: 36.2, 33.3, 31.8 and 29.2 million dollars, all below the asking price"></p>

**None of them reaches $38 million.** With my forecast the most a buyer can pay and still earn 10% a year is **$33.3 million**. If the forecast is as wrong as it has been lately, it is $31.8 million. To justify the asking price, rents would have to grow 3.7% every year for five years.

## Why a profitable building returns so little

The building takes in $2.17 million a year after expenses. Bought with cash, it would return 5.1% a year. But the loan costs 6.75%. Borrowing at 6.75% to own something that earns 5.1% loses money on every borrowed dollar, and with 60% borrowed the return falls to 2.7%.

<p align="center"><img src="reports/figures/futures.png" width="760" alt="Distribution of simulated returns: 29 percent reach 10 percent a year, 42 percent lose money"></p>

Across 10,000 simulated futures the buyer reaches 10% in 29% and loses money in 42%. For a 75% chance of reaching 10%, the price would have to be $28.3 million.

## What I would do

**Offer no more than $33 million, or walk away.** Among the six cities I would look at Atlanta next: permits are down 45% from their peak and it has the highest rent forecast.

Before any offer I would want the actual rent roll. A 5% error in current rent moves the return from -2.7% to 7.4%, more than anything else in the model. The other weak points: the data are today's revised figures and not the versions first published, and vacancy and permits describe the whole metro area and not a neighbourhood.

## What is in the repository

| Part | What | Where |
|---|---|---|
| Market research | Rent growth, supply, jobs, how long permits take to affect rents | `src/market.py` |
| Forecasts | Six methods, 6 and 12 months ahead, tested month by month since 2018 | `src/forecast.py` |
| Underwriting | Income, loan, returns, scenarios, simulation, highest price | `src/underwriting.py` |
| Dashboard | Streamlit, Plotly and PostgreSQL, five pages | `dashboard/` |
| Memo | Two pages for an investor | `reports/memo.html` |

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
