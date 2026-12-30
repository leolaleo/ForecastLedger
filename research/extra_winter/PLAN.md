# Adding an older winter to the training data

Date: December 29, 2026.

**Observation.** The first archived release, September 2023, already holds weekly counts back to February 2022. That includes the winter of 2022 to 2023, which peaked in early December. No model so far has trained on it, because training rows started with the first release. The original model had only seen winters that peaked at the end of December and in February.

**Question.** Did the original model fail because it uses the season, or because it had seen too few winters?

**Change.** Add training rows for Wednesdays from May 2022 to September 2023, rebuilt from the September 2023 release with later weeks removed. Their answers count as published on the day of that release. Nothing else changes: same network, 20 epochs, seeds 17, 29 and 43, same four blocks.

**Candidates.**
- H0: original inputs plus the extra winter
- H3: C3 plus the extra winter
- H5: T3 plus the extra winter
- G3: boosted trees without the seasonal inputs, plus the extra winter
- M1: equal average of H3 and G3
- M2: equal average of H5 and G3

**Choice.** The rule already in flstudy/compare.py, unchanged, with these candidates added to the old list. It uses the two winters only.

**Check.** The chosen candidate is scored once on the autumn dates, trained on answers published before September 30, 2026. Autumn plays no part in the choice.

**Context.** The FluSight comparisons use the intersection of available dates, places, horizons and quantiles for each pair. They are separate from the winter selection rule.

**Tie break.** The old rule breaks near ties by parameter count. An average counts the weights of its network. The recorded count measures neural weights only. Zero for trees says nothing about their complexity.
