# The first model

This page describes the project as first published. The [main page](../README.md) covers what came after.

**A neural network beat a no-change forecast on 19 of 26 dates. How did it still lose the season?**

I built ForecastLedger to predict weekly flu admissions across the 50 US states, Washington DC and Puerto Rico. The hardest forecast to explain came on January 7, 2026. For the week ending January 24, the model predicted a rise in every location. Admissions fell in 49. Simply repeating the latest count came closer in **all 52**.

![January 7 replay. The GRU forecast rose from 54,764 to 74,719 while admissions fell from 19,567 to 15,572. The no-change forecast stayed at 39,066.](january.svg)

*Each point sums 52 local medians or recorded counts. The three targets share one forecast date. These are retrospective forecasts reconstructed from dated releases.*

[Download the interactive dashboard](replay.html) · [Training notebook](../ForecastLedger.ipynb) · [Saved scores](../evaluation/overall.csv) · [Weekly job](operations.md)

## Replay the miss

Save the HTML file and open it locally in a browser. In **Explore predictions**, select January 7 and the second horizon. Look at New York before revealing the outcome. Then open **Where it failed** to see whether the same pattern holds elsewhere.

<details>
<summary>Dashboard preview</summary>

![ForecastLedger overview with the winter forecast history](first-model.png)

</details>

## What the season cost

I used the previous season to select the GRU and kept it as the primary model. The replay covers 26 Wednesdays from November 12, 2025 through May 13, 2026. Each method made 4,056 predictions across 52 locations and three targets, ending 10, 17 and 24 days after each Wednesday.

| Method | Mean absolute error | Weighted interval score | 95% interval coverage |
| --- | ---: | ---: | ---: |
| No change | **140.2** | **98.4** | 88.6% |
| Boosted trees | 171.3 | 118.2 | 63.5% |
| GRU ensemble | 180.3 | 123.2 | 69.4% |
| Same week last year | 231.8 | 293.2 | 97.1% |

Mean absolute error counts admissions missed per local prediction. Weighted interval score (WIS) also penalizes wide ranges and outcomes outside them. Lower is better for both. The 19 wins count dates with lower average WIS. The GRU had the closer median on 57.9% of individual predictions.

| Forecast dates | GRU mean absolute error | No change | GRU 95% coverage |
| --- | ---: | ---: | ---: |
| November through January | 369.4 | 261.4 | 53.6% |
| February through May | 41.6 | 51.3 | 81.0% |

The GRU missed by at least 1,000 admissions 174 times, including 43 misses of at least 2,000. Small wins in spring could never offset that winter.

- **61.1%** of total absolute error came from the five dates with the largest WIS losses to no change, December 31 through January 28.
- **63.5%** came from the five largest absolute-error totals. Ranking that way puts December 10 in place of January 28.

The [date-level scores](../evaluation/by_forecast_date.csv) show how concentrated the losses were. Locations and horizons share information, so 4,056 rows do not give us 4,056 independent trials. The [block bootstrap](../evaluation/bootstrap.csv) puts the GRU minus baseline WIS gap at +24.8 with bounds of −34.6 to +93.8. One winter leaves the ranking uncertain.

## What the model knew

The CDC revises admissions after the first report. Using the latest file for every historical forecast would give the model corrections it could never have seen. I rebuilt each input from the [archived releases](../evaluation/source_manifest.json) and scored against the first available count 28 to 42 days after the target week. The archive records nominal release dates. It cannot establish the exact publication hour.

```mermaid
flowchart TD
  A[Archived CDC release] --> B[12 weeks of counts, changes and missing flags]
  A --> C[Location and seasonal context]
  B --> D[GRU with 32 hidden units]
  D --> E[Quantile head]
  C --> E
  E --> F[Average three seeded forecasts]
  F --> G[Store five quantiles per target]
  H[Later release with mature counts] --> I[Score each saved prediction]
  G --> I
```

Each [GRU](../src/forecastledger/core.py) has 5,369 trainable parameters. A four-dimensional location embedding and eight context values join the final hidden state. The head predicts a median and positive steps out to the 25th, 75th, 2.5th and 97.5th percentiles. Training uses quantile loss. I average predictions in admission counts across seeds 17, 29 and 43. The two simple rules use historical errors to form their ranges.

The replay uses separate fitted bundles for the two evaluation blocks. The later approved bundle is for future runs. The live ledger starts empty. The weekly workflow is manual in this release.

## Check the numbers

The [replay table](../evaluation/replay.parquet) includes the four methods, three individual GRU seeds and matched outcomes. The audit recomputes WIS from quantile losses independently of the training code. No model download or training is required.

```bash
git clone https://github.com/leolaleo/ForecastLedger.git
cd ForecastLedger
python -m pip install numpy pandas pyarrow
python evaluation/check.py
```

For training, open [ForecastLedger.ipynb](../ForecastLedger.ipynb) and use the full run for evaluation. Smoke mode exercises the pipeline on a smaller sample. The [operations guide](operations.md) covers approval, rollback, ledger checks and the test suite. The [33 notebook checks](../evaluation/test_results.csv) are separate from the repository tests.

## What I would change in v2

The January forecasts look like a model carrying growth through a reversal. This replay cannot establish why. I would first test whether predicting a correction to the no-change forecast helps at turning points. Then I would compare 12, 26 and 52 weeks of history with the same data cutoffs.

I already tried [wider intervals and an equal blend](../evaluation/exploratory_candidates.csv) after seeing the outcomes. Their WIS values were 109.3 and 103.3. Neither beat 98.4. All 26 dates now count as exploratory for v2. The next comparison needs predictions saved before new outcomes arrive, with the model choice and scoring rules fixed in advance.

[Abhirami Kathirvel](https://abhirami-kathirvel.netlify.app/) · [CDC FluSight data](https://github.com/cdcepi/FluSight-forecast-hub) · Independent retrospective study. Unsuitable for staffing or clinical decisions.
