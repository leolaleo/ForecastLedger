# How the forecast record works

On December 9, 2026 the CDC file listed 2,441 admissions in Texas for the week ending December 5. Two weeks later the same week read 2,652. A model tested on the second number would be told something nobody knew at the time. So each prediction is rebuilt from the dated file that was available that day.

## How the weekly job works

1. Check the approved model and the whole record. If anything was changed, stop.
2. Find the newest commit of the [CDC forecast hub](https://github.com/cdcepi/FluSight-forecast-hub) and check the file.
3. Look up answers that have matured. An answer is the first count published 28 to 42 days after the target week.
4. Run the approved model and any active study model on the same features. Store forecasts, inputs and a receipt together.
5. Compare the official method with the no-change rule over eight fully answered dates. Two bad windows in a row raise a warning, dated on the day the answers were known.
6. Log every Wednesday that passed 23:00 New York time without a forecast, and why.
7. Save, then publish the page and check that the public copy is the one just saved.

The job issues forecasts. The notebooks train models and produce previews. The record starts empty.

## Second forecast

- `shadow/active.json` pins the separate C3 bundle and makes December 30, 2026 its first eligible issue date. Training labels stop before December 23. This is the December model. The autumn evidence used an earlier September cutoff.
- The weekly service validates the extra weights and records them under `arm=shadow` with their own model version. Each receipt identifies the exact bundle. Archive the old model directory if changing the pointer. Keep its files in the repository to verify prior receipts.
- The service stops on a damaged bundle. It refuses changes to the study version for a date that was already issued. A missed date stays missed.
- The newest weekly table shows both forecasts for each location. The paired comparison uses only released outcomes common to the two forecasts and no change. Monitoring still follows the approved model.
- Building the dashboard cannot create a receipt. The notebooks only produce replays.

## What protects the record

- Everything is plain text. `records/log.jsonl` names each file with its digest, and each line carries the digest of the line before. A changed, missing or unlisted file stops the job.
- Before saving, the job compares the folder with the last commit. Files may be added and the log may grow. Nothing else may differ.
- SQLite is rebuilt from the text on every run. Its rules refuse a second, different forecast for a date, and those numbers are filed in `records/rejected`.
- A run that fails halfway leaves the folder as it found it.
- Someone who can rewrite the git history can still rewrite the record. The commit times on GitHub are the outside evidence.

## Set up on GitHub

1. The weekly job runs on Thursdays at 00:17 and 02:47 UTC. In New York these fall on Wednesday at 7:17 pm and 9:47 pm in winter, one hour later during daylight saving time. The first scheduled issue is December 30, 2026. GitHub can delay scheduled runs.
2. In **Settings > Pages**, set **Source** to **GitHub Actions**.
3. The dashboard publishes separately when the site changes. For a manual retry, open **Actions** and run **Weekly forecast** from main. Only an eligible Wednesday release before 11 pm Eastern can produce a new issue.

GitHub sends an email when a run fails. The job also fails on purpose, after saving, when a week was missed or a warning was raised.

## Commands

```
pip install -r requirements.txt
export PYTHONPATH=src
python -m forecastledger run          # run on a working copy, writes records
python -m forecastledger status       # SQL summary of the record
python -m forecastledger verify       # check the model and the record, repeat every issued forecast
python -m forecastledger approve ForecastLedger_Run.zip    # adopt a model trained by the notebook
python -m forecastledger rollback     # return to the model approved before
python -m forecastledger rehearse time-series.parquet      # play a past season through the job
python -m forecastledger export-core  # rewrite core.py after changing shared cells in the notebook
```

On Windows PowerShell, use `$env:PYTHONPATH = "src"` for the second line.

`approve` accepts only a full run whose checks all passed, with every file matching its manifest and all 52 places. It repeats the saved forecast for every place, horizon, method and quantile before it moves the pointer. On any error the old model stays.

## Tests

```
pip install -r requirements-dev.txt
export PYTHONPATH=src:research
python -m pytest -q tests research/tests
```

Four release checks need the two ZIP files that the notebook writes, one from a full run and one from a smoke run. Without them those four are skipped.

```
export FORECASTLEDGER_RUN=path/to/ForecastLedger_Run.zip
export FORECASTLEDGER_SMOKE=path/to/ForecastLedger_Run_SMOKE.zip
python -m pytest tests/test_forecastledger_release.py
```

## Folders

| Folder | Holds |
|---|---|
| `records` | issued forecasts, their inputs, receipts, answers, refusals and the log |
| `models` | the pointer to the approved model, and for each version its bundle, candidate rules, replay scores and report |
| `src/forecastledger` | `core.py` comes from the notebook, the rest is the weekly job |
| `sql` | the status queries |
| `docs` | the public page, the report as the notebook wrote it, and a status file |
| `tests` | nine archived releases and the failure cases |

Two older bundles in `models` were fitted for the evaluation. They serve rehearsals and tests and were never approved for live use.

## Limits

- One winter of evaluation. The difference between the neural network and the no-change rule is within its bootstrap limits.
- Retraining on another processor or PyTorch build moves the network's score a little. The weekly job never retrains. It loads the approved files and checks their digests.
- Release dates are the archive's own labels. They do not prove what was public at a given hour.

Independent research on public data. Not affiliated with the CDC and not medical advice.
