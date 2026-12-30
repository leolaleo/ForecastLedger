# Experiment plan and procedure

## 1. What changed

The v1 forecast was especially high after the winter peak. Three explanations are plausible. The network may rely too much on the prior season, it may miss changes in recent momentum, or its loss may place too little weight on large absolute errors. Each comparison changes one part of the model or forecast.

```mermaid
flowchart TD
    A["Dated CDC releases"] --> B["Rebuild each Wednesday"]
    B --> C["Features visible at the time"]
    B --> D["Later outcome reports"]
    D --> E{"Known before refit?"}
    E -->|Yes| F["Fit on earlier dates"]
    C --> F
    F --> G["Save forecasts by key"]
    C --> G
    E -->|No| H["Keep apart for scoring"]
    G --> I["Join to eligible outcomes"]
    H --> I
    I --> J["Compare four blocks"]
    J --> K["Freeze eligible candidate"]
    J --> L["Report failures and uncertainty"]
```

## 2. Rebuild each forecast

- Use weekly flu hospital admissions. Exclude the separate US row to avoid counting it twice. Verify the two input digests in `results/plan.json`.
- Use the v1 release convention. Saturday source labels through July 5, 2025 map to the following Wednesday. Later source labels are Wednesdays. These are nominal issue dates. An archive label alone cannot prove a file was downloadable at a particular hour.
- Read only the snapshot associated with that Wednesday. The latest Saturday is four days earlier. The week-ending targets are 10, 17 and 24 days after the Wednesday.
- Take the first archived release 28 to 42 days after the target Saturday as the outcome. Keep an explicit unavailable status when that window has no release. Revised recent counts can differ from the eventual outcome.
- Train only when both the origin and the outcome release precede the refit boundary. Never fit transformations on future rows. New weekly features may change inside a block. The fitted parameters stay fixed.

For January 7, 2026, the anchor week ended January 3, and the middle target was January 24. The model could use the January 3 count visible on January 7. It could not use a revision published in February.

## 3. Chronological splits

| Block | Dates in the replay | Prior training rows | Wednesdays | Requested | Scored |
|---|---|---:|---:|---:|---:|
| D1 | Nov 20, 2024 to Jan 29, 2025 | 3,900 | 7 | 1,092 | 1,092 |
| D2 | Feb 5 to Apr 30, 2025 | 4,264 | 13 | 2,028 | 1,924 |
| A | Nov 12, 2025 to Jan 28, 2026 | 7,904 | 11 | 1,716 | 1,716 |
| B | Feb 4 to May 13, 2026 | 8,684 | 15 | 2,340 | 2,340 |

D1 lacks November 27, December 11, January 8 and January 22. A lacks December 3. No missing Wednesday is interpolated. D2 includes two forecast dates for the May 17, 2025 target with no qualifying outcome. Those 104 rows stay in the forecast file. Every new method has 7,176 requested rows and 7,072 scored. The archived v1 GRU covers A and B only.

## 4. Paired training

| Code | Input or training change | Direct comparison |
|---|---|---|
| C0 | Complete v1 GRU inputs, fixed training length | Matched control |
| C1 | Zero both annual sine and cosine inputs | C0 |
| C2 | Zero prior-season level and missing flag | C0 |
| C3 | Apply both masks | C1 and C2 |
| T1 | Add acceleration and distance below the four-week peak | C0 |
| T2 | Add the share declining elsewhere and its change | T1 |
| T3 | Combine all four trend signals with both masks | C3 |
| L1 | Optimize quantile errors in counts | C0 |
| L2 | Optimize quantile errors in counts with the T2 features | T2 |

**Model.** One GRU layer with 32 hidden units reads 12 steps of standardized log counts, changes and missing flags. A four-dimensional location embedding and a context vector enter a 32-unit SiLU head with 0.10 dropout. Positive distances from the median enforce ordered quantiles at 2.5%, 25%, 50%, 75% and 97.5%.

**Optimization.** AdamW, 0.001 learning rate, 0.0001 weight decay, batch size 128, gradient norm clip 1.0. Each of nine variants runs for 20 epochs in four blocks with seeds 17, 29 and 43. That gives 108 fits. The earlier published GRU used different per-seed budgets. C0 provides the matched comparison. The count-loss experiments divide by the training mean bounded below by one. All other neural fits optimize quantiles of log change. Convert to nonnegative counts before averaging corresponding quantiles across seeds.

**Missing observations.** Preserve genuine zeros. Carry forward visible history in the sequence, flag missing weeks and use zero for leading log gaps. Trend features use raw visible values. An unavailable feature gets a standardized zero and its own flag. Exclude the focal location from each breadth measure. Require 40 other valid locations. For the change in breadth, use the same contributors over all three weeks.

**Benchmarks.** Carry the latest count forward, use the count 364 days before the target, or fit the v1 depth-three XGBoost recipe. The first two methods use past errors to form intervals.

**Postprocessing.** If at least 60% of valid peers are declining and T2 still predicts growth, weight the T2 quantiles 25% and no change 75%. Separately, adjust the T2 interval endpoints with past out-of-time errors only. Each horizon needs 12 earlier dates and 300 rows whose labels have matured before the boundary. The median stays fixed. Neither intervention affects C3.

## 5. Model selection

Calculate means by date, then by block, then give the four blocks equal weight. WIS combines median error and interval penalties. The independent implementation computes twice the mean pinball loss over the five quantiles.

1. Reject invalid predictions or a smaller matched set. Check loss, gradient, weight changes and reload parity.
2. Keep candidates with MAE no higher than C0, lower MAE on block A and no more than 5% higher MAE on rising dates. Require at least three rising dates. A rising date has at least 40 valid locations with at least 75% rising. Falling uses the same rule in reverse.
3. Shortlist candidates within 1% of the best eligible WIS. Prefer fewer extra rules, fewer neural weights and lower overall MAE. The parameter count excludes trees. It cannot measure total complexity across model families. Resolve an exact tie in experiment order. Controls stay outside selection. No eligible candidate means no freeze.
4. Report A and B together for the direct comparison with v1. This view weights the 26 dates equally. It is part of the development sample.
5. For each difference, resample adjacent available dates separately within A and B, keeping the methods, horizons and places paired. Use 2,000 draws of four-date blocks, plus two and six as sensitivity checks. Blocks can straddle a missing calendar week. These are descriptive intervals conditional on the trained models.

## 6. What a future comparison would require

The separate C3 ensemble was fitted on 13,052 rows using labels available before December 23, 2026. Its latest eligible label is dated December 16. An isolated snapshot replay checks the interface. Its 156 rows carry the rehearsal flag.

Before any future series, lock the versions and start date, then compare the frozen candidate, v1 and no change on the next 26 eligible Wednesdays. Require durable receipts by 23:00 New York time on each issue date. Record missing or failed runs. Count a reversal only when broad growth is followed within four calendar weeks by broad decline. If no reversal occurs, leave that question open.

Proposed review conditions include at least 5% lower WIS than no change, lower WIS than v1, MAE no higher than either, 90% or higher empirical coverage of the 95% range and at most 5% higher rising-date MAE than no change. Review width and tail errors. If the paired interval includes zero, label the advantage inconclusive. No automatic promotion is enabled.

## 7. One more winter

The [extra winter settings](extra_winter/PLAN.md) describe this experiment. It uses reconstructed historical inputs for training. The code is [more_history.py](more_history.py).

The first archived release, from September 2023, lists weekly counts back to February 2022. They include the winter of 2022 to 2023, which peaked in early December. Training rows used to begin with that release, so no model had seen this winter.

- **Rows.** Wednesdays from May 4, 2022 to August 16, 2023, with 10,452 usable rows. Each one sees counts up to the Saturday four days earlier. Later weeks are removed before any feature is computed.
- **Answers.** The count in the September 2023 release, if the week had ended at least 28 days before it. All of them count as published on the day of that release, which is before every cutoff in this study.
- **Known weakness.** These older counts had already been corrected. They are used for training only, never for testing.
- **Unchanged.** Network, 20 epochs, seeds, four winter blocks and the autumn cutoff of September 30, 2026.

| Code | What it is |
| --- | --- |
| H0, H3, H5 | C0, C3 and T3 with the extra rows |
| G3 | The boosted trees without the seasonal inputs, with the extra rows |
| M1, M2 | Equal average of G3 with H3, and of G3 with H5 |

The winter rule in section 5 is applied again with these six additional candidates. G3 had the lowest eligible winter score. G3 scored worse than C3 in autumn, so I kept C3 for parallel evaluation. That decision uses autumn evidence. A new period is needed to evaluate it independently.

## 8. Comparison with research groups

The code is [teams.py](teams.py). Forecasts come from the `model-output` folder of the CDC hub at the same pinned commit as the counts.

- **Alignment.** A hub file is named after the Saturday that follows the Wednesday deadline. Hub horizons 1, 2 and 3 end 10, 17 and 24 days after that Wednesday, the same weeks as here. The archived submissions have a Wednesday deadline. The local forecasts were replayed later.
- **Input check.** The CDC baseline uses the newest public count as its median. It equals the count in the rebuilt files in 7,947 of 7,956 rows.
- **Rows.** 52 places, three horizons, and every study date that has hub files. The hub has none for November 12, 2025 and September 30, 2026. Outcomes are the ones used everywhere else in this study.
- **Score.** WIS from the five quantiles that everyone provides. The [CDC evaluation](https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html) uses other inclusion and scoring rules.
- **Ranking.** An entry needs at least 90% of the rows in a period. Its total WIS is divided by the total WIS of the CDC baseline on the same rows. A second ranking uses WIS on log counts, which gives small places more weight.
- **Who counts.** Entries made by the CDC, whose names begin with `FluSight-`, are scored but left out of the count. Several entries can come from one group.
- **First model.** The published forecast is used for winter 2025 to 2026. It was never made for the other periods. C0 stands in for winter 2024 to 2025 and the original recipe, trained again, stands in for autumn.
- **Uncertainty.** For the winters, runs of four neighboring dates are drawn again 2,000 times and the position is counted each time. Autumn has six comparable dates, too few for this.

This comparison was planned after C3 had been chosen, and it decided nothing. My forecasts are retrospective. The first model was designed on winter 2024 to 2025 and C3 was chosen with both winters in view. The autumn dates were a later check of C3. They were already known before the forest experiment.

## 9. Averaging quantiles

The [experiment settings](PHASE_PLAN.md) document the forest and mixing weight. The later 50/50 blend is `half_mix`. The earlier `blend` in `results/selection.csv` is the T2 fallback to no change described in section 4. The [training table](phase/training.csv) records the cutoffs. `forest` uses the original training rows. `forest_history` also uses 10,452 reconstructed rows. The first archived release contains corrected counts for those older weeks. They are a training aid and cannot support an as-issued backtest of that period.

For each of 160 trees, distribute its weight evenly across training observations in the query's leaf. Sum these weights across trees and take the weighted quantiles of log growth. Invert the transform and truncate negative admissions at zero. The blend is the arithmetic mean of corresponding quantiles from `forest_history` and C3. This differs from taking quantiles of a mixture distribution.

## 10. Reading the output tables

[Scores](phase/scores.csv) contain one row per sample, period, method and lead. Lead zero pools the three leads. The `wis` column weights rows equally. The `date_wis` column gives each available issue date one vote. The original selection score first averages dates within each winter block and then gives the four blocks equal weight.

| Sample | Inclusion | Autumn issue dates | Autumn rows |
| --- | --- | ---: | ---: |
| `study` | Every mature outcome in the project | 7 | 936 |
| `complete` | Only dates with all 52 places and all three leads | 5 | 780 |
| `hub` | Rows with the CDC baseline and ensemble | 6 | 780 |

The last two sets contain different dates despite the equal row counts. The hub omits September 30 and includes two partially observed dates in November. The complete set keeps September 30 and drops both partial dates.

- Coverage counts endpoints inside the range. Width averages the gap between the 2.5th and 97.5th percentiles. Bias is predicted median less observed count. Direction compares the sign of each change from the latest count, treating a tie separately.
- Each [head-to-head comparison](phase/pairs.csv) uses the intersection of entries on the four keys of issue date, target week, place and horizon. The score is twice the mean quantile loss. The sensitivity scale uses `log1p` of counts. The eligibility threshold is 90% of reference rows within the selected period and lead. Ties count separately.
- The full-coverage column drops every incomplete entry. The leave-one-date range keeps the eligible set fixed, then excludes one issue date from both sides. It measures sensitivity to test composition.
- [Stability](sensitivity/summary.csv) recomputes weighted interval scores from interval widths and misses. Gain is C3 error less blend error. The four-date check removes consecutive available Wednesdays as a unit. These checks describe the fitted models on this sample. They do not quantify training variation or provide independent test periods.
