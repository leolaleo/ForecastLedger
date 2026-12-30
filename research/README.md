# The study

| File or folder | What it holds |
| --- | --- |
| [METHODS.md](METHODS.md) | Data rules, splits, models, scoring, the extra winter and the comparison with research groups |
| [DECISION.md](DECISION.md) | Why the revised model was chosen, and why a better score on paper did not replace it |
| [CHECKS.md](CHECKS.md) | What is verified and how to repeat it |
| `flstudy/`, `run.py` | First study: nine variants, four winter blocks, three seeds |
| `later.py` | The same recipes on dates from September 30, 2026 |
| `more_history.py`, [extra_winter/](extra_winter) | Second study with the winter of 2022 to 2023 added |
| `teams.py`, [teams/](teams) | Forecasts of the research groups, the ranking, and [credits](teams/ATTRIBUTION.md) |
| [PHASE_PLAN.md](PHASE_PLAN.md), `phase.py` | Two forests and a fixed average with the revised model |
| `paired.py`, [phase/](phase) | Same-row scores, paired comparisons and errors at the turn |
| `stability.py`, [sensitivity/](sensitivity) | Location scores, individual dates and date omissions |
| `page_data.py` | Collects the numbers for the dashboard |
| `make_notebook.py` | Builds `ForecastLedger_Study.ipynb` from these modules |
| `inputs/`, `results/`, `later_results/` | Pinned CDC files, saved forecasts, scores and weights |

Names in the files: `C0` is the first model with an equal training budget, `C3` the revised model, `persistence` the rule that nothing changes. `results/` also keeps the report that the first study wrote at the time. The current one is [docs/index.html](../docs/index.html).

## Rebuild the experiment

Run the commands below from this folder with the dependencies in `../requirements-dev.txt` installed. These commands replace the study's derived tables. The forecast ledger stays separate.

```bash
python phase.py
python paired.py
python stability.py
python page_data.py
python check_study.py
python check_headlines.py
```

To fit all the neural models, use the [study notebook](../ForecastLedger_Study.ipynb) in a fresh working directory. The module cells contain the source used for each experiment. `make_notebook.py` regenerates a clean notebook without its outputs.
