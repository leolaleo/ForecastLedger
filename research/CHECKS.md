# What is checked, and how

Run these from the repository root after installing `requirements-dev.txt` and setting `PYTHONPATH=src:research`.

| Command | What it covers |
| --- | --- |
| `python -m forecastledger export-core --check` | The shared code still matches the first notebook |
| `python -m forecastledger verify` | Digests of the approved model, the second model and the whole record |
| `python -m pytest -q tests research/tests` | 114 tests. Four of them need the original run archives described in [operations](../docs/operations.md) and are skipped without them |
| `python research/check_release.py` | Notebook and module sources agree. All 108 winter networks are loaded and predict the saved forecasts. The first choice is repeated by separate code |
| `python research/check_study.py` | The 30 autumn networks and the 45 networks with the extra winter are loaded and predict the saved forecasts. Autumn scores and all positions against the research groups are recomputed with a second formula. All ten forests and the extended XGBoost forecasts are refitted. Location results, date omissions and page data must reproduce |
| `python research/check_headlines.py` | Rebuilds outcomes from the dated CDC snapshot table. Scores quantiles independently and checks 96 direct comparisons, the revised model's baseline rankings and both January examples |

## What the tests look for

- **Future information.** Changing later weeks, later releases or outcomes must not change a forecast. Outcomes are refused as inputs. The added rows from 2022 and 2023 stop at their own week.
- **Fair scoring.** The interval score is compared with a hand calculation and with the pinball loss. Every method is paired on the same rows.
- **Comparison with the groups.** Each entry has a license, the right target weeks and ordered quantiles. The CDC baseline and rebuilt anchors agree within half an admission on 7,947 of 7,956 overlapping rows. Nine differences are listed in [baseline_disagreements.csv](phase/baseline_disagreements.csv). The position of the revised model is computed again from the raw forecasts.
- **Choice.** Spoiling every autumn forecast must not change which model is picked.
- **Record.** Late forecasts, changed files, a second different forecast for a date and a damaged model are refused.
- **Page.** Numbers in sentences match the tables, and nothing is loaded from outside the file.

## Reproduction notes

- The saved [study notebook](../ForecastLedger_Study.ipynb) was executed locally on CPU with the repository inputs and matching saved neural weights. The checks cover 108 winter fits, 30 autumn fits and 45 fits with extra history. These 183 fits are repeated experiments with different seeds, date cutoffs or inputs.
- The independent audit combines three periods, four lead settings, two score scales and four methods. The four lead settings are the three individual leads and their pooled result. All share observations. They do not represent 96 independent trials.
- The [reference dependencies](requirements-tested.txt) use `xgboost-cpu` 3.1.2. The [earlier refit comparison](extra_winter/refit_audit.csv) records changes for 9,047 of 9,048 G3 predictions. It cannot establish the cause on its own. Keep results from each build together and compare the decisions if fitted values differ.
- These checks cover local execution and an offline browser. They do not establish a fresh download in hosted Colab, GPU equivalence or a live GitHub Actions forecast.
