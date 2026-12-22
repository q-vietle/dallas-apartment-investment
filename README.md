# Dallas apartment acquisition: a hypothetical underwriting case

A hypothetical 200-unit apartment building in Dallas is offered at $38.0 million, and the buyer wants to earn 10% a year. This project forecasts rents with public data on 24 metro areas (rents, building permits, jobs, interest rates) and simulates the purchase 10,000 times. At the asking price the buyer reaches 10% in 29% of the simulations and loses money in 42%. The recommendation is to decline, and to offer no more than $28.4 million.

[Two-page memo (PDF)](reports/memo.pdf) · [Calculator](https://q-vietle.github.io/projects/dallas-underwriting/) · [Methods](docs/methods.md)

The building, its price and the loan are assumptions. The market data are real. This is a case study and not investment advice.

## Recommendation

The rule is to pay no more than the highest price that gives at least a 75% chance of a 10% return.

| Price | Median return | Chance of 10% a year | Chance of a loss |
|---|---|---|---|
| $38.0M (asking) | 2.8% | 29% | 42% |
| $36.0M | 5.8% | 37% | 34% |
| $33.3M | 10.0% | 50% | 23% |
| $30.0M | 15.5% | 68% | 12% |
| $28.4M (offer) | 18.3% | 75% | 9% |

<p align="center"><img src="reports/figures/price_chances.png" width="760" alt="As the price rises from 26 to 40 million dollars, the chance of a 10 percent return falls from 85 to 22 percent and the chance of a loss rises from 5 to 51 percent"></p>

At $33.3 million the base-case calculation returns exactly 10%, but the buyer has only even odds of getting it. The 75% is a choice, and another investor could set it differently.

For the asking price to return 10%, rents would have to grow 3.7% in every one of the next five years. The rest of this page checks whether that is plausible.

## What Dallas rents have done

<p align="center"><img src="reports/figures/rent_growth.png" width="820" alt="Yearly apartment rent growth in six cities: a spike in 2021 and 2022, then growth near or below zero"></p>

The average Dallas apartment rented for $1,150 in November 2016 and $1,477 in November 2026. That is 2.5% a year, below the 3.7% needed. Of the $327 increase, $299 came between November 2020 and November 2022, and rents have slipped 1.1% a year since. The average therefore depends on one boom, and the years ahead need a forecast.

New supply is one possible reason for the weak rents. Across the 24 metros, one more point of permits relative to the existing stock goes with rent growth 1.2 points lower two and a half years later (95% interval 0.6 to 1.8). Many cities built more and then slowed at the same time, so part of this is the national cycle. Comparing cities within the same month leaves 0.5 points (0.0 to 0.9). Supply probably holds rents back, and the size of the effect is uncertain. Dallas still issues permits for 2.4% of its stock a year.

## The forecast and its track record

The forecast is the average of four models: ARIMA, a linear regression, a random forest and XGBoost. For the next 12 months it gives 0.0% rent growth in Dallas, with an 80% range of −5.0% to +8.6%.

To see how far to trust it, the forecast was repeated for every month since January 2018, each time with only the data published by then.

<p align="center"><img src="reports/figures/benchmarks.png" width="800" alt="Forecast error by year for the model average, the past average and the assumption of no change"></p>

Its typical error (RMSE) is 5.5 percentage points. Using each city's past average gives 7.1, and the difference is unlikely to be chance (p = 0.01). Assuming that rents do not change gives 6.9, and here the difference could be chance (p = 0.28). The forecast was better than "no change" in 2018, 2020, 2021 and 2024 and worse in the other four years.

<p align="center"><img src="reports/figures/forecast_dallas.png" width="800" alt="Forecast and actual 12-month rent growth for Dallas since 2018"></p>

In Dallas the forecast missed the boom, and since mid-2022 it has been 2.2 points too high on average. Across the six cities the 80% ranges held the outcome 65% of the time: they were too narrow before and during the boom and have been wide enough since 2024. The simulation draws from these past errors, boom included.

## What drives the return

The building earns $2.17 million a year after expenses, or 5.7% of the asking price. A buyer paying cash would earn 5.0% a year. With 60% of the price borrowed at 6.75%, the base-case return falls to 2.7%, because the loan costs more than the building earns.

The current rent matters most. If it is 5% lower than stated the return is −2.7%, and if it is 5% higher the return is 7.4%. The assumed $1,600 is 8% above the Dallas average, so the first document to request is the rent roll.

The simulation also needs settings that no data can supply here. The table shows how the chance of a 10% return moves when one of them changes.

| Change | At $38.0M | At $28.4M |
|---|---|---|
| Base case | 29% | 75% |
| Long-run rent growth of 0.8% instead of 2.5% | 18% | 62% |
| Long-run rent growth of 4.2% | 42% | 86% |
| Forecast as far off as in Dallas since mid-2022 | 22% | 68% |
| Occupancy reacts to rents twice as strongly | 29% | 74% |
| Resale yield varies twice as much | 32% | 74% |
| Expense growth varies twice as much | 29% | 75% |

Long-run rent growth matters most. It is an average of ten years, and the two values shown are one standard error away. The advice to decline at $38.0 million holds in every row. The offer of $28.4 million is less secure, and a buyer who doubts the 2.5% should go lower.

## Assumptions and limits

- Building: 200 units, 94% occupied, expenses of 40% of income growing 3% a year. The rental vacancy rate of the metro is 9.1%, so 94% needs proof.
- Sale after five years at a yield of 5.95%, a quarter point above the purchase yield at the asking price.
- Reactions of occupancy, resale yield and expenses to the market are set by hand and marked as assumptions in `src/config.py`.
- The forecast tests use today's revised data, because the figures first published are not archived.
- Rents, permits and vacancy describe the whole metro area. A real purchase would need data on the neighborhood.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py --skip-ingest --skip-backtest   # about 10 seconds, uses the saved data
python -m reports.readme_figures                       # figures and numbers of this page
streamlit run dashboard/app.py
python -m pytest
```

Without the two options the pipeline downloads the data again and repeats the forecast test.

| Folder | Content |
|---|---|
| `src/` | Data, forecasts, underwriting and simulation |
| `reports/` | Memo and figures |
| `dashboard/` | Streamlit pages for the market, the forecast and the deal |
| `data/processed/` | Results, including `readme_numbers.json` |
| `tests/` | Loan and return arithmetic, no use of future data, the offer rule |

Rent data: Zillow Observed Rent Index, Zillow Research. Other data: US Census Bureau, Bureau of Labor Statistics, FRED, Freddie Mac.
