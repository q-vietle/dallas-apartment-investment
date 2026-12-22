# Methods

Every number in the README is written by `python -m reports.readme_figures` to `data/processed/readme_numbers.json`. The tables and charts of the memo are written by `python -m reports.memo_charts`.

## Data

| Source | Used for | Period |
|---|---|---|
| Zillow Observed Rent Index, multifamily, by metro | Rents | 2015 to November 2026, monthly, smoothed by Zillow, not seasonally adjusted |
| Census Building Permits Survey, by metro | Permits in buildings with 5 or more units | To October 2026 |
| Census New Residential Construction | How many permits become completed units, and when | National |
| Bureau of Labor Statistics | Jobs, hourly earnings, unemployment, consumer prices | To November 2026 |
| FRED, with Freddie Mac, US Treasury and New York Fed as substitutes | Mortgage rate, 10-year Treasury yield, federal funds rate | To December 2026 |
| American Community Survey, 1-year | Apartment stock, vacancy, income, population | 2021 to 2025 |

Downloads are cached in `data/raw/`, which is not tracked. `data/interim/rate_sources.json` records which publisher supplied each interest rate. Rent growth is 100 times the difference in logs, which is close to a percentage for small changes.

## Rent forecast

The forecast averages four models, fitted on 24 metros and evaluated on six:

- ARIMA, one per metro, on monthly rent growth. The order is chosen again each January by AIC.
- A linear regression with one intercept per metro, on past rent growth, jobs, permits, wages, prices and interest rates.
- A random forest and XGBoost on the same inputs.

### Test

The test repeats the forecast for every month from January 2018. A forecast made at the end of month T uses rents, jobs, wages and prices up to T−1, permits and unemployment up to T−2, and interest rates of month T (`PUB_LAG` in `src/config.py`). Survey data for a year enter in September of the next year. A past month joins the training data once its own outcome has been published. A unit test replaces everything published after a chosen month with noise and checks that the inputs stay the same.

Two limits remain. The data are today's revised series, since the versions first published are not archived. Apartment stock before 2021 is calculated back from the 2021 survey.

### Comparison with simple benchmarks

The Diebold–Mariano test asks whether two forecasts differ in squared error by more than chance. The 12-month forecasts of neighboring months overlap, so the variance allows for correlation over 11 months, and the p-value uses the small-sample correction of Harvey, Leybourne and Newbold (1997).

| 12-month forecasts, 576 city-months | RMSE | p against the average of four models |
|---|---|---|
| Average of four models | 5.5 | |
| City's own past average | 7.1 | 0.01 |
| No change in rents | 6.9 | 0.28 |

### Ranges

The 80% range adds the 10th and 90th percentiles of the model's own past errors to the forecast, using only errors known at the time. In the test it held 65% of outcomes: 15% to 25% for forecasts made from 2019 to 2021, about 75% in 2022 and 2023, and all of them in 2024 and 2025, when the errors of the boom had widened the range.

## Permits and rents

For each number of months k, rent growth k months later is regressed on permits of the last 12 months as a share of the existing stock, with job growth at the same date as a control. Two versions are reported 30 months after the permits:

| Model | Effect of one more point of permits | 95% interval |
|---|---|---|
| One intercept per metro | −1.2 points | −1.8 to −0.6 |
| One intercept per metro and per month | −0.5 points | −0.9 to 0.0 |

The first version includes the national cycle: permits and rents rose and fell in most metros together. The second compares metros within the same month and removes it. Standard errors are clustered by metro.

Permits differ from completions. A lag curve fitted to national data gives 81% of permitted units completed, after 23 months on average. The growth of the apartment stock in the survey is about 1.5 times what this curve implies across the 24 metros and 1.7 times for Dallas, so estimated completions are a lower bound.

## Cash flows and returns

- Income is rent times occupancy minus expenses. Expenses are set in year 1 and grow 3% a year whatever happens to occupancy.
- The going-in yield (cap rate) is first-year income divided by the price. The building is sold after five years at year-6 income divided by a resale yield (exit cap rate) of 5.95%. This yield stays fixed when the price changes.
- The return is the internal rate of return on the buyer's own money: the yearly rate that makes the discounted cash flows equal to the initial payment.
- The buyer borrows 60% of the price at a fixed 6.75% over 30 years. The loan has no recourse, so the buyer can lose the initial payment and no more at the sale.

## Simulation

Each of the 10,000 paths draws first-year rent growth from the forecast plus one of its past errors (the last 60 months of the test). Later years follow a first-order autoregression: growth returns toward the Dallas average of 2.5%, keeps 21% of last year's deviation, and receives a random shock with a standard deviation of 5.3 points. Both values are estimated on yearly growth in 24 metros, with a correction for the short sample (Nickell bias).

These settings have no data behind them and are marked `assumption` in `src/config.py`:

| Setting | Value |
|---|---|
| Occupancy change per point of rent growth above average | 0.35 points |
| Other variation in occupancy | 1 point |
| Variation of the resale yield, and its correlation with rent growth | 0.5 points, −0.3 |
| Variation of expense growth | 1 point a year |

`simulation_checks` in `src/underwriting.py` changes them one at a time. It also moves long-run rent growth by one standard error, 5.3 points divided by the square root of ten years.

The offer is the highest price, rounded down to $0.1 million, at which at least 75% of the paths return 10% a year. The 75% is a choice of the investor (`min_chance`).

## Reproducing the memo

```bash
python -m reports.readme_figures
python -m reports.memo_charts
google-chrome --headless --no-pdf-header-footer --print-to-pdf=reports/memo.pdf reports/memo.html
```

## Optional database

`docker compose up -d` starts PostgreSQL and `python run_pipeline.py --db` loads all tables into it. The dashboard reads the database when it runs and the files in `data/processed/` otherwise.
