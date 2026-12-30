# Forecasting near a turn

## Question

Can neighboring trends improve on the recent-history network without relying on the month or the previous winter's count? The existing scores and errors informed the question. Every evaluation period here has already been inspected. This is an exploratory study with no untouched test period.

## Experiment settings

1. Use the four existing winter blocks and the September 30 autumn cutoff. Keep the trained C3 predictions unchanged. Use identical outcomes, local forecast dates and lead times.
2. Model log growth from the latest local count with an offset of five admissions. Use a distribution of historical outcomes from similar trajectories. Features include one, two and four week changes, changes in momentum, distance from recent highs, local scale, horizon, aggregate growth and the fraction of locations falling. No calendar date, location ID, season or outcomes at prediction time.
3. Fit 160 randomized trees, minimum 18 examples per leaf, feature fraction 0.8 and seed 17. Each tree contributes equal probability mass. Each training outcome within its matching leaf has equal weight. Invert the empirical CDF at the five original probability levels. Clip negative counts at zero.
4. Compare a fit using the original training rows and a fit with the extra winter. The latter uses reconstructed, revised historical inputs. Also score a 50/50 average of the latter's five quantiles and C3's corresponding quantiles. Keep all three results.
5. Report equal-date winter WIS, pooled MAE and WIS per period, direction, interval coverage and width. Inspect the January 7 issue for the week ending January 24. Check horizon effects and complete autumn dates. Compare the model and ensemble on the same observations. Averages over locations are not independent replications.
6. Do not change the approved model or the recorded C3 comparison. A lower score here would justify testing on future releases. New predictions would need to be timestamped before the outcome became available.

