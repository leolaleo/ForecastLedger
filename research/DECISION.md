# Decision memo | Keep C3, the revised model

C3 removes the annual sine and cosine, the count from the corresponding week a year earlier and its missing flag. It keeps recent admissions, location and forecast horizon. With the same training budget, those masks reduced average error in the later winter. At a 17-day lead the revised model still underestimated the January 3 high by more than the first model.

## What the comparison supports

| Equal-weight selection block | C0 WIS | C3 WIS | C0 mean absolute error | C3 mean absolute error |
|---|---:|---:|---:|---:|
| D1 | 173.74 | 240.01 | 271.39 | 338.85 |
| D2 | 56.13 | 47.78 | 92.22 | 79.13 |
| A | 282.71 | 149.21 | 406.22 | 243.71 |
| B | 24.65 | 16.47 | 40.82 | 27.90 |
| Four-block mean | 133.71 | 112.86 | 201.67 | 171.55 |

The earlier winter is the strongest counterexample. In D1, taking out both seasonal inputs made the forecast worse. In A it helped considerably. Across nine broadly rising dates, C3's MAE was 325.03 versus 318.83 for C0. The 1.9% increase passed the 5% screen but deserves attention.

Across the 26 later dates, C0 scored 133.83 WIS. Removing the calendar alone gave 117.46 and removing last year's count and flag alone gave 75.72. Removing both gave 72.63. The prior-season input is the more promising explanation for the later winter error. These comparisons cannot establish a cause that applies across seasons.

**Why keep C3 when T3 looks better in the dashboard?**  
T3 scored 72.19 on the later replay, slightly better than C3 at 72.63. The decision used four blocks. T3 scored 114.35 on that measure versus C3 at 112.86. Picking the two-block winner after inspecting the results would change the selection rule.

## Four forecasts at 17 days

| Forecast date | Week ending | Published v1 | C3 | No change | Recorded |
|---|---|---:|---:|---:|---:|
| Dec 17, 2025 | Jan 3, 2026 | 23,727 | 15,788 | 9,569 | 42,144 |
| Dec 31, 2025 | Jan 17, 2026 | 54,044 | 42,376 | 33,494 | 19,567 |
| Jan 7, 2026 | Jan 24, 2026 | 63,998 | 43,451 | 39,066 | 16,633 |
| Jan 14, 2026 | Jan 31, 2026 | 53,075 | 27,955 | 26,898 | 15,572 |

The forecasts are rounded sums of 52 local medians. The recorded column is a sum of the corresponding outcomes. These are diagnostic totals. The scorecard measures each location and horizon separately.

- **December 17.** Every location rose. C3 made the aggregate shortfall about 7,939 admissions larger than v1. This is the cost of reacting more cautiously.
- **December 31.** This was the only replay date on which C3 lost to no change on WIS averaged over all locations and horizons.
- **January 7.** C3 overshot the total by 26,818. The simpler no-change forecast was closer on this horizon. This date also had the largest C3 mean absolute error in A and B across all three horizons.
- **January 14.** At issue time, 51 locations had already declined. V1 still forecast growth in all 52. C3 forecast growth in 38. The outcome fell below the anchor in 43 locations. The change reduced the size of the miss but left a directional problem.

## How much trust to place in the result

The individual C3 seeds scored 73.58, 74.73 and 71.23 WIS over A and B. The ensemble scored 72.63. Each seed beat no change at 98.45. WIS for the ensemble uses the averaged quantiles. It need not equal the mean of the seed scores.

| C3 minus reference | Mean WIS difference | Four-date 95% resampling interval | Dates won |
|---|---:|---:|---:|
| No change | -25.82 | -39.53 to -14.56 | 25 of 26 |
| Published v1 | -50.58 | -119.95 to +4.78 | 22 of 26 |

Lower favors C3. Against no change, all three resampling lengths gave negative intervals. Dropping any one date left the mean difference between -27.79 and -24.24. Against v1, the four-date and six-date intervals include zero. Treat the size of that advantage as uncertain.

**The intervals remain too narrow for the intended coverage.** C3's 95% interval contained 85.6% of outcomes. About 8.1% fell below and 6.3% above. No change covered 88.6% with much wider intervals. Adjusting T2 raised coverage from 71.9% to 92.6%, but its median error stayed at 177.70. This experiment tested the adjustment on T2 only.

## Next decision

Freeze the C3 recipe and collect genuinely later forecasts alongside v1 and no change. A separate research experiment could test adjustment of the C3 intervals using strictly earlier out-of-time errors. That would create a new candidate and need its own evaluation. Keep the present results as a record of the original selection.

Evidence is in [selection](results/selection.csv), [block scores](results/by_block.csv), [diagnostic dates](results/cases.csv), [forecast scores](results/overall.csv), [seed scores](results/by_seed.csv) and [paired resampling](results/bootstrap.csv).

## Second decision | More history did not replace C3

The [second study](METHODS.md#7-one-more-winter) added the winter of 2022 to 2023 to the training rows. The same rule then picked G3, boosted trees without seasonal inputs.

| Model | Rule score on winters | Autumn error score | Autumn average miss |
|---|---:|---:|---:|
| G3 | **108.4** | 43.6 | 75.8 |
| C3 | 112.9 | **34.5** | **51.6** |
| H0, first model with one more winter | 117.5 | 38.5 | 69.4 |
| C0, first model | 133.7 | 48.9 | 84.4 |
| No change | 145.3 | 50.2 | 95.1 |

**C3 stays.** G3 won by 4% on dates that took part in the choice and lost by 26% on dates that did not.

**What the extra winter showed.** With it, C0 improved from 134 to 78 in the winter it had failed, and from 48.9 to 38.5 in autumn. In the winter before, its error score rose from 96 to 114. These results suggest the amount of training history also mattered. The experiment cannot isolate season effects from revisions in the older data. One added winter is still weak evidence for how a third would go.

**What to test next.** H3 has the best score of all in winter 2025 to 2026 and one of the worst in the winter before. A model that is steady across winters matters more here than the lowest single score. The live record is the next independent test.

## Third decision | Keep the blend in research

The [matched comparison](phase/scores.csv) favors the average of C3 and the extended forest on all three periods. On the winter 2025 to 2026 sample, omitting groups of four issue dates moves the gain from a loss of 1.92 points to a gain of 8.35. The advantage is sensitive to which part of the wave was included.

For the January 24 target the blend added 11,155 admissions to a forecast that was already too high. A better mean score does not answer the original question about turning points.

The weekly job is configured to record the original model and C3 side by side. Before any promotion, freeze a separate blend version with its training cutoff and issue date, collect timestamped forecasts on future Wednesdays, and apply the prospective protocol in [Methods](METHODS.md#6-what-a-future-comparison-would-require). Analyze rising, peak and falling weeks separately. Leave performance at a turn unresolved if the new sample has no reversal.
