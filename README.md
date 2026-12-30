# ForecastLedger · v2.0.0

[**Open dashboard**](https://leolaleo.github.io/ForecastLedger/) · [**Watch the 42-second demo**](https://leolaleo.github.io/ForecastLedger/demo.html) · [**Download offline HTML**](https://github.com/leolaleo/ForecastLedger/raw/refs/heads/main/ForecastLedger.html) · [Video file](docs/demo.mp4)

**Can a model tell when a flu wave has turned?**

In a replay of January 7, 2026, my first model projected 63,998 flu hospital admissions for the week ending January 24. The recorded total across 52 places was 16,633. Every one of the 32 research entries with forecasts for all 52 places overshot that week. Only one was higher than mine.

I wanted to know which parts of the model I could trust the following winter. I rebuilt each Wednesday from archived CDC releases, tested alternative inputs and compared the forecasts with submissions to FluSight. Blending two models reduced the average error score by 5.4% to 7.9% across three periods. On January 24 it made an already large miss worse.

[Study notebook](ForecastLedger_Study.ipynb) · [Decision memo](research/DECISION.md) · [Verification](research/CHECKS.md)

[![Compare the predicted direction with the change hospitals recorded in each state](media/january-map.png)](https://leolaleo.github.io/ForecastLedger/demo.html)

*January 24, 2026. Pink marks an increase and blue marks a decline. The revised model expected a rise in 42 places. Admissions rose in three.*

<details>
<summary>Preview the model comparison</summary>

![Scores for the revised model, the blend and the CDC ensemble](docs/preview.png)

</details>

## What helped

I removed the calendar and last year's counts from the network. I also tried an older winter of training data. Both changes helped in the winter of 2025 to 2026. Both hurt the earlier winter. That led to a third experiment.

The network reads 12 weeks of local counts. A forest of randomized trees looks for similar trajectories across past weeks and places. The blend averages their five corresponding quantiles, giving each method half the weight.

| FluSight comparison | Issue dates | Forecasts per method | No change | Revised model | 50/50 blend | CDC ensemble |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Winter 2024 to 2025 | 20 | 3,016 | 187.87 | 117.38 | 111.04 | **108.18** |
| Winter 2025 to 2026 | 25 | 3,900 | 100.74 | 74.29 | 69.44 | **67.26** |
| Autumn 2026 | 6 | 780 | 54.63 | 36.44 | 33.55 | **27.47** |

The weighted interval score (WIS) penalizes errors in the median, wide ranges and observations outside them. The no-change forecast carries the latest count forward and builds ranges from past errors. Lower is better. Each available location, date and lead carries equal weight. Each row has both CDC reference forecasts and an outcome from the first release 28 to 42 days after the target week. The blend improved on the revised model in all three periods. The CDC ensemble scored lower than both throughout. [All scores](research/phase/scores.csv)

- **Point estimates.** Average misses fell from 173.2 to 171.1, 121.9 to 118.9 and 54.8 to 51.6 admissions. At 24 days the average miss increased in both winters.
- **Calibration.** The blend's 95% range covered 84.7%, 91.1% and 99.6% of observations. It was too narrow in the first winter and unusually wide in autumn.
- **Fragility.** The blend improved on the revised model in 40, 40 and 39 of 52 places. Removing one forecast date at a time preserved the score improvement. Removing four consecutive issue dates sometimes reversed it in both winters. [Sensitivity results](research/sensitivity/summary.csv)

## Where it still failed

I compared the rise and the decline at the same 17-day lead.

| Forecast made | Week ending | First model | Revised model | 50/50 blend | Recorded |
| --- | --- | ---: | ---: | ---: | ---: |
| Dec 17, 2025 | Jan 3, 2026 | 23,727 | 15,788 | 19,556 | 42,144 |
| Jan 7, 2026 | Jan 24, 2026 | 63,998 | 43,451 | 54,606 | 16,633 |

- **Rise.** The first model came closer. The revision increased the shortfall by about 7,939 admissions.
- **Decline.** The revised model came closer than the first. The blend added 11,155 to an estimate that was already high. Carrying the latest count forward gave 39,066. The CDC ensemble projected 37,144.

These totals add up local medians or counts for the 50 states, Washington DC and Puerto Rico. The sum of medians need not equal the median of a national forecast. The highest recorded total here was January 3. The [CDC's national report](https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html) places the national peak on December 27, 2025.

The original inputs also performed well in the first winter. With equal training time measured in epochs, that network scored **98.71** on the first period in the table. Model selection gave four winter blocks equal weight. The [decision memo](research/DECISION.md) explains why the revised network was retained for parallel weekly evaluation.

## How fair is the comparison?

The research groups forecast in real time. I ran historical replays. Both winters informed the revised model. The autumn results were available before the blend experiment. No untouched period remains for the blend.

Each head-to-head comparison uses the exact rows both sides forecast. An entry must cover at least 90% of that period's comparison rows. Several entries can come from the same group. CDC entries are references and excluded from the denominator.

| Period | Eligible research entries | Revised model had lower error than | Blend had lower error than |
| --- | ---: | ---: | ---: |
| Winter 2024 to 2025 | 22 | 14 | 16 |
| Winter 2025 to 2026 | 31 | 18 | 21 |
| Autumn 2026 | 42 | 19 | 26 |

**Why does another table say 18?** In autumn the revised model scored lower than 19 entries on shared rows. It ranked ahead of 18 by error relative to the CDC baseline. One entry, `NEU_ISI-FluBcast`, covered 724 of the 780 rows. On those rows the revised model scored 36.65 against 36.97. Using each model's own coverage, the respective baseline ratios were 0.6273 and 0.6245. Lower is better in both comparisons.

[Pair scores](research/phase/pairs.csv) · [Leave one date out](research/phase/head_to_head.csv) · [Earlier baseline ratios](research/teams/ranking.csv)

These are project comparisons. The [official CDC evaluation](https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html) uses different scoring and eligibility rules. In particular, I include Puerto Rico and report five quantiles on the scale of admission counts.

## How the forecasts are made

```mermaid
flowchart TD
    A[Archived Wednesday release] --> B[12 weeks of local counts]
    B --> C[Revised GRU]
    B --> D[Local and pooled changes]
    E[Older training weeks] --> F[Quantile forest]
    D --> F
    C --> G[Average matching quantiles]
    F --> G
    G --> H[Match place, issue date and target week]
    I[FluSight submissions] --> H
    J[Outcome released 28 to 42 days later] --> H
    H --> K[Score and inspect misses]
```

## Run it

1. **View the results.** Save [ForecastLedger.html](https://github.com/leolaleo/ForecastLedger/raw/refs/heads/main/ForecastLedger.html) from the repository root and open it locally. This file preserves the v2 release. The hosted dashboard uses [docs/index.html](docs/index.html). The six tabs work offline.
2. **Train in Colab.** Upload [ForecastLedger_Study.ipynb](ForecastLedger_Study.ipynb) into a new runtime and choose **Runtime > Run all**. The notebook downloads public data, trains the models and exports the dashboard and results. Run time depends on the hardware and network. A local checkout can replay matching saved neural weights. Set `REUSE = False` and pick a new `RUN_NAME` for a fresh fit.
3. **Verify locally.** Use Python 3.12. The repository includes the frozen inputs, weights and forecasts. The checks refit the forests and extended XGBoost models, then rebuild the headline comparisons directly from the dated input and archived forecasts.

```bash
python -m pip install -r requirements-dev.txt
export PYTHONPATH=src:research
python -m forecastledger export-core --check
python -m forecastledger verify
python -m pytest -q tests research/tests
python research/check_release.py
python research/check_study.py
python research/check_headlines.py
```

In Windows PowerShell use `$env:PYTHONPATH = "src;research"` in place of the export command. Four integration tests require the original full and smoke run archives. [Setup](docs/operations.md)

## Weekly record

Starting December 30, 2026, [Weekly forecast](https://github.com/leolaleo/ForecastLedger/actions/workflows/weekly.yml) runs twice each Wednesday evening in New York. The second attempt covers a late CDC release. Each issue saves the original and revised forecasts separately with timestamped receipts. [Check the live record](https://leolaleo.github.io/ForecastLedger/#live). The experimental blend stays in the study. A missed issue cannot be backfilled as a live forecast.

[Weekly service](src/forecastledger) · [Original notebook](ForecastLedger.ipynb) · [Study files](research/README.md) · [Methods](research/METHODS.md) · [Experiment plan](research/PHASE_PLAN.md)

[Original v1 release](https://github.com/leolaleo/ForecastLedger/releases/tag/v1.0.0) · [Full study](research/README.md) · [Abhirami Kathirvel](https://abhirami-kathirvel.netlify.app/)

## Data and credit

[CDC FluSight archive](https://github.com/cdcepi/FluSight-forecast-hub/tree/6757d7b6ea547088133c1ee5708bcd7cc43d29d0) · [Forecast authors and licenses](research/teams/ATTRIBUTION.md) · Barlow typeface under the SIL Open Font License.

Independent forecasting research. The estimates have not been validated for clinical or staffing decisions.
