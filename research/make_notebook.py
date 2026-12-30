"""Build the study notebook from the modules used by the command line."""

from pathlib import Path
import hashlib
import nbformat as nb

root = Path(__file__).resolve().parent
out = root.parent / "ForecastLedger_Study.ipynb"
cells = []


def note(text):
    cells.append(nb.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nb.v4.new_code_cell(text.strip()))


def module(name, src=None):
    text = (root / (src or name)).read_text(encoding="utf8")
    cells.append(nb.v4.new_code_cell(f"%%writefile {name}\n{text}"))


import json

facts = json.loads((root.parent / "src/forecastledger/site/data.json").read_text(encoding="utf8"))["facts"]
note("""
# ForecastLedger | What happens when flu admissions turn?

I wanted to forecast how many people would enter US hospitals with flu 10, 17 and 24 days after a Wednesday release. The first network missed a sharp decline in January 2026. Here I trace the miss and test three changes.

1. Remove the time of year and the previous season's counts.
2. Include one older winter in training.
3. Combine a network with forecasts from similar past weeks.

The first two studies used the winters for model choice and checked the following autumn. **Both winters and autumn were already visible when I designed the blend.** I report it as an experiment. No results here count as live forecasts.

| Section | Question |
| --- | --- |
| 01 to 03 | What was known on each Wednesday? |
| 04 to 08 | Which inputs help, and when did the model fail? |
| 09 to 10 | Does the change hold up on later dates? |
| 11 | Was the season to blame, or too little experience? |
| 12 | How would the models have done against the CDC's groups? |
| 13 | Does averaging the forecasts help at a turn? |
| 14 to 15 | Can I reproduce the results and open the dashboard? |

**Run in Colab** with Runtime > Run all in a fresh session. The notebook fetches public inputs and fits the models. It needs internet access. A local copy of the full project can reuse the recorded neural weights if the settings match. Use a new run name and set `REUSE` to `False` to retrain from scratch.

**Saved run.** The displayed outputs use the repository's neural checkpoints and archived inputs. The notebook checks their predictions and refits the tree models. A standalone run trains fresh networks. Numerical differences can move totals slightly, so compare methods within the same run.

Each `%%writefile` cell writes one module into a working folder, so the code you read is the code that runs.
""".format(**facts))
note("""## 01 / Working directory

A local checkout can supply the archived inputs. In Colab the notebook checks each downloaded file against the recorded digest. Change `RUN_NAME` to start a separate experiment.""")
code("""
from pathlib import Path
import os
import sys
import importlib.util
import subprocess
import shutil
import json
import hashlib
from urllib.request import urlopen

RUN_NAME = "study_01"
DEVICE = "auto"
REUSE = True
home = globals().get("home", Path.cwd())
source = home / "research" if (home / "research" / "inputs").is_dir() else home
work = home / "ForecastLedger_work" / RUN_NAME
for folder in ("flstudy", "inputs", "tests", "results", "later_results", "teams", "extra_winter", "site"):
    (work / folder).mkdir(exist_ok=True, parents=True)
os.chdir(work)
sys.path.insert(0, str(work))
os.environ["PYTHONPATH"] = str(work) + os.pathsep + os.environ.get("PYTHONPATH", "")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

packages = {"torch":"torch>=2.5", "pyarrow":"pyarrow>=16", "numpy":"numpy>=1.26",
            "pandas":"pandas>=2.2,<3", "scipy":"scipy>=1.10", "sklearn":"scikit-learn>=1.5",
            "matplotlib":"matplotlib>=3.8", "pytest":"pytest>=8"}
needs = [v for k, v in packages.items() if importlib.util.find_spec(k) is None]
from importlib.metadata import version, PackageNotFoundError
xgb = "0"
for distro in ("xgboost-cpu", "xgboost"):
    try:
        xgb = version(distro)
        break
    except PackageNotFoundError:
        continue
if importlib.util.find_spec("pandas") is not None and int(version("pandas").split(".")[0]) >= 3:
    needs.append("pandas>=2.2,<3")
if xgb != "3.1.2":
    needs.append("xgboost==3.1.2")
    distro = "xgboost"
if needs:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needs])

import numpy as np
import pandas as pd
import torch
from contextlib import redirect_stdout
from IPython.display import display
import matplotlib.pyplot as plt
INK = {"recorded": "#ffffff", "first": "#f0652f", "revised": "#00a88f", "cdc": "#a06bf0", "groups": "#77818b", "flat": "#d9a514"}
plt.rcParams.update({"figure.facecolor": "#000", "axes.facecolor": "#000", "savefig.facecolor": "#000", "text.color": "#fff", "axes.labelcolor": "#b9c0c7",
                     "xtick.color": "#b9c0c7", "ytick.color": "#b9c0c7", "axes.edgecolor": "#3b4249", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 11, "figure.dpi": 110})
device = ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE
if device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Choose CPU or enable a GPU in Runtime settings.")
workers = 1
print("Workspace", work.relative_to(home))
print("Using archived inputs" if (source / "inputs").is_dir() else "Downloading the study inputs")
print("Device", device, "| PyTorch", torch.__version__)
""")
note("""## 02 / Reference implementation

The original notebook and the weekly service share a Python module. Keeping that code fixed makes the comparison easier to audit. The table below contains the published scores. Section 03 recomputes them from individual forecasts.""")
digest = hashlib.sha256((root / "flstudy/core.py").read_bytes()).hexdigest()
code(
    """
commit = "5324fb7c61b24e1dc74e2913a768d1289513dff7"
base = "https://raw.githubusercontent.com/leolaleo/ForecastLedger/" + commit
def reference(local, target, remote, expected):
    if local.exists():
        data = local.read_bytes()
    elif target.exists():
        data = target.read_bytes()
    else:
        with urlopen(base + "/" + remote, timeout=120) as f:
            data = f.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected reference file {remote}")
    target.write_bytes(data)

Path("flstudy/__init__.py").touch()
reference(source / "flstudy/core.py", Path("flstudy/core.py"),
          "src/forecastledger/core.py", "CORE_DIGEST")
for filename in ["time-series.parquet", "replay.parquet"]:
    local = source / "inputs" / filename
    if local.exists():
        shutil.copyfile(local, Path("inputs") / filename)
""".replace("CORE_DIGEST", digest)
)
module("inputs/overall.csv")
note("""## 03 / Rebuild a Wednesday forecast

- **Issue date** is the Wednesday associated with a release.
- **Target date** is the Saturday 10, 17 or 24 days later.
- **Outcome** is the first available count in the 28 to 42 day window after that Saturday.
- **Training cutoff** excludes outcomes released on or after the first forecast in a block.

A revised count can change the measured error. The primary comparison uses the same outcome version for every method.""")
module("flstudy/data.py")
module("flstudy/verify.py")
code("""
from flstudy.data import c, prepare, INPUTS, KEY, Q, audit
from flstudy.verify import verify, check_v1, manifest
from pathlib import Path

winter = work / "results"
autumn = work / "later_results"
panel, x, labels = prepare()
original = check_v1(INPUTS)
splits = audit(x, labels)
splits.to_csv(winter / "splits.csv", index=False)
display(splits)
display(original.groupby("model")[["MAE", "WIS"]].mean().round(2))
print("Last release", panel.calendar.origin.max().date())
""")
net = (root / "flstudy/core.py").read_text()
note(
    """## 04 / Predict a range

A gated recurrent unit reads a 12 week sequence. A location embedding and the remaining context enter the final layer. The network predicts a median plus four positive distances. This keeps the five quantiles in order.

The original architecture and loss are reproduced below from the pinned module. A low quantile pays a larger penalty for overprediction. A high quantile pays more for underprediction.

```python
"""
    + net[
        net.index("class QuantileGRU") : net.index(
            "@torch.inference_mode()", net.index("class QuantileGRU")
        )
    ].strip()
    + """
```"""
)
note("""## 05 / Change one input group at a time

| Variant | Inputs or loss |
| --- | --- |
| C0 | Original inputs with a matched training budget |
| C1 | Remove the calendar signals |
| C2 | Remove the prior season features |
| C3 | Remove both groups |
| T1, T2 | Add local changes, then changes across locations |
| T3 | Add both types of change to C3 |
| L1, L2 | Score errors in admission counts for C0 and T2 |

`arrays` applies the feature masks. `fit` updates the weights. A saved checkpoint has to reproduce its original predictions before a run can resume.""")
module("flstudy/fit.py")
code("""
from flstudy.fit import plan, train_all, VARIANTS
cfg = plan(False, device)
archive_plan = source / "results/plan.json"
cached = REUSE and archive_plan.exists() and json.loads(archive_plan.read_text()) == json.loads(json.dumps(cfg))
if cached:
    print("Replaying the saved networks. Each checkpoint must reproduce its predictions.")
    for dst, folder in [(winter, "fits"), (winter, "candidate"), (autumn, "fits")]:
        if not (dst / folder).exists():
            shutil.copytree(source / dst.name / folder, dst / folder)
else:
    print("Fitting networks or resuming checkpoints in", RUN_NAME)
plan_file = winter / "plan.json"
if plan_file.exists() and json.loads(plan_file.read_text()) != json.loads(json.dumps(cfg)):
    raise ValueError("Settings changed. Start with a different RUN_NAME and restart the kernel.")
c.write_json(plan_file, cfg)
print("Seeds", cfg["seeds"], "| Epochs per fit", cfg["epochs"])
with open("training.log", "a") as log, redirect_stdout(log):      # one line per network
    train_all(winter, x, labels, cfg, workers, variants=VARIANTS[:4])
print("Loaded and checked", len(list(winter.glob("fits/*/*/*/weights.pt"))), "networks")
""")
note("""## 06 / Fit the five alternatives

Use identical cutoffs and seeds for the remaining variants. The loss curves check optimization. The decision comes from forecasting later weeks.""")
code("""
with open("training.log", "a") as log, redirect_stdout(log):
    train_all(winter, x, labels, cfg, workers, variants=VARIANTS[4:])
print("Loaded and checked", len(list(winter.glob("fits/*/*/*/weights.pt"))), "networks")
""")
note("""## 07 / Select a candidate

The weighted interval score (WIS) combines median error and the penalties for wide or missed intervals. Lower is better. Mean absolute error (MAE) is the average distance from the median forecast to the recorded count, in admissions.

The selection rule gives dates equal weight within each block, then averages the four blocks. The gate checks winter misses, overall MAE and performance on rising dates. If candidates are within 1% of the lowest eligible WIS, the rule favors simpler models. The 26 dates in the second winter are part of this decision.""")
module("flstudy/compare.py")
code("""
from flstudy.compare import evaluate
replay, rank, winner = evaluate(winter, x, labels, cfg)
print("Selected on the two winters", winner)
display(rank[["model", "allowed", "wis", "abs_error", "rise", "parameters"]].round(2))

training = pd.read_csv(winter / "training.csv")
fig, ax = plt.subplots(figsize=(8, 3))
trend = training.query("model in ['C0', 'C3', 'T3']").groupby(["epoch", "model"]).loss.mean()
trend.unstack().rename(columns={"C0": "First model", "C3": "Revised model", "T3": "Revised model with trends"}).plot(ax=ax, color=[INK["first"], INK["revised"], INK["cdc"]], lw=2)
ax.legend(frameon=False, title=None)
ax.set(xticks=[1, 5, 10, 15, 20], xlabel="Epoch", ylabel="Mean training loss", title="Training history across blocks and seeds")
plt.tight_layout()
display(fig)
plt.close(fig)
""")
note("""## 08 / Inspect the winter mistakes

Read the chart by the week people entered the hospital. Each point uses a forecast issued 17 days earlier. A sum of local medians is a useful overview. The evaluation scores each location separately.""")
code("""
daily = pd.read_csv(winter / "by_origin.csv")
daily["season"] = daily.block.map({"D1":"2024 to 2025", "D2":"2024 to 2025",
                                    "A":"2025 to 2026", "B":"2025 to 2026"})
display(daily[daily.model.isin(["C0", "C3", "persistence"])].pivot_table(
    index="season", columns="model", values="WIS", aggfunc="mean").round(2))

forecasts = pd.read_parquet(winter / "forecasts.parquet")
truth = pd.read_parquet(winter / "labels.parquet")
sample = forecasts[forecasts.block.isin(["A", "B"]) & forecasts.horizon.eq(2)
                   & forecasts.model.isin(["v1", "C3", "persistence"])]
wide = sample.pivot(index=KEY, columns="model", values="q500").reset_index()
wide = wide.merge(truth[KEY + ["y"]], on=KEY, validate="one_to_one")
line = wide.groupby(["origin", "target_end"])[["y", "C3", "v1", "persistence"]].sum()
display(line.loc["2025-12-17":"2026-01-14"].round())
fig, ax = plt.subplots(figsize=(10, 4))
for field, label, ink in zip(line, ["Recorded", "Revised model", "First model", "Nothing changes"], ["recorded", "revised", "first", "flat"]):
    ax.plot(line.index.get_level_values("target_end"), line[field], label=label, color=INK[ink], lw=2.4)
ax.set(xlabel="Hospital week ending", ylabel="Admissions", title="Forecasts made 17 days ahead, 52 places added up")
ax.legend(frameon=False)
plt.tight_layout()
display(fig)
plt.close(fig)
""")
note("""The two January weeks tell different stories. At 17 days, the first network came closer to the high on January 3. The revised model came closer to the much lower count on January 24. These are sums over 52 places. The CDC reports its national series separately.""")
note("""## 09 / Move the cutoff back to September 30

Freeze C3 as the question to test. Even if a local refit selects a different winter candidate, this comparison still evaluates C3. Train the original recipe with its original epoch counts. Leave the 20 epoch C0 in the table as a separate control.

September uses freshly fitted weights. The December deployment candidate has seen later data and would invalidate this comparison.""")
module("later.py")
code("""
from later import fit_later, project, evaluate_later, period, CUT
train, target, test, observed = period(x, labels)
print("Training rows", len(train), "| Planned forecast rows", len(test))
print("Cutoff", CUT.date(), "| Last usable release", labels.loc[c.may_fit(x, labels, CUT), "label_vintage"].max().date())
with open("training.log", "a") as log, redirect_stdout(log):
    fit_later(autumn, x, labels, cfg, workers)
print("Loaded and checked", len(list(autumn.glob("fits/*/*/weights.pt"))), "networks")
project(autumn, panel, x, labels)
scores = evaluate_later(autumn)
""")
note("""## 10 / Count the available outcomes

Five forecast dates have complete outcomes at all three horizons. November 4 has two horizons and November 11 has one. The primary table pools location and horizon rows. The complete subset checks whether shorter horizons on the last two dates changed the conclusion. The latest available count can still change.

T3 is an exploratory comparison. Reviewing these results does not reopen the winter selection rule.""")
code("""
cols = ["model", "dates", "rows", "MAE", "WIS", "inside95", "width95", "wins_vs_v1", "wins_vs_flat"]
for group, title in [("mature","Mature outcomes"), ("complete","All horizons"),
                     ("latest","Sensitivity to later and provisional counts")]:
    print(title)
    show = scores[scores["sample"].eq(group)].sort_values("WIS")
    display(show[cols].round(3).reset_index(drop=True))

per_date = pd.read_csv(autumn / "mature_dates.csv")
display(per_date.pivot(index="origin", columns="model", values="WIS")[
    ["C3", "v1_refit", "persistence", "T3"]].round(2))
""")
note("""## 11 / The season, or too little experience?

Removing the seasonal inputs helped in one winter and hurt in the other. That leaves a second explanation: the network had only seen one or two winters when it was tested.

The first archived file, from September 2023, already lists weekly counts back to February 2022. They include the winter of 2022 to 2023, which peaked in early December. I had not used it. `more_history.py` rebuilds Wednesdays from that period, hides every later week, and adds them to the training rows. The network, training length, seeds and test dates stay the same.

I applied the same four-block selection rule to a larger set of candidates. The autumn results were already visible by this point, so this comparison is exploratory.

**Reproducing the trees.** The reference run uses `xgboost-cpu` 3.1.2. A different build can produce different fitted trees. Check the recorded package and compare the selection decision as well as the score.""")
module("more_history.py")
code("""
import more_history as mh

older, older_y = mh.earlier_rows(panel)
print("Added rows", len(older), "| Wednesdays", older.origin.min().date(), "to", older.origin.max().date(),
      "| peak week", older_y.groupby("target_end").y.sum().idxmax().date())
def history_run(blocks):
    if cached and distro == "xgboost-cpu" and (source / "extra_winter/weights.pt").is_file():
        return mh.restore(blocks, source / "extra_winter", panel, x, labels)
    return mh.run(blocks, mh.OUT, workers)

two = history_run(list(mh.BLOCKS))
print("Chosen on the two winters:", mh.choose(two[0])[1])
""")
code("""
last = history_run(["autumn"])
new = pd.concat([two[0], last[0]], ignore_index=True)
rank, later_scores, decision = mh.save(mh.OUT, new, {**two[1], **last[1]}, {**two[2], **last[2]})
print(decision)

names = {"C0": "First model", "C3": "No seasonal inputs", "H0": "First model, one more winter", "H3": "Both changes", "G3": "Boosted trees, one more winter", "persistence": "Nothing changes"}
seasons = pd.read_csv(mh.OUT / "by_winter.csv").pivot(index="model", columns="period", values="wis")
seasons["autumn_2026"] = later_scores.set_index("model").wis
display(seasons.loc[list(names)].rename(index=names).round(1))

share = 100 * seasons / seasons.loc["persistence"]
fig, ax = plt.subplots(figsize=(10, 3.4))
rows = {"winter_2024": 2, "winter_2025": 1, "autumn_2026": 0}
for model, ink, hollow in (("C0", "first", False), ("C3", "revised", False), ("H0", "first", True), ("H3", "revised", True)):
    ax.scatter([share.loc[model, r] for r in rows], [y + 0.12 * hollow for y in rows.values()], s=150, color="none" if hollow else INK[ink], edgecolor=INK[ink], linewidth=3, label=names[model], zorder=3)
ax.axvline(100, color="#8b949d", ls="--", lw=1)
ax.set(yticks=[2, 1, 0], yticklabels=["Winter 2024 to 2025", "Winter 2025 to 2026", "Autumn 2026"], ylim=(-0.5, 2.6),
       xlabel="Error score as a share of assuming that nothing changes (%)", title="One more winter helped where the first model had failed")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.22), fontsize=10)
display(fig)
plt.close(fig)
""")
note("""With one more winter, the first model improves a lot in the winter it had failed, and gives up ground in the winter before. So its seasonal inputs were not the whole problem.

The rule prefers boosted trees with the extra winter. They do worse than the revised model on the autumn dates, so the revised model stays. A better score on dates that helped to make the choice was not enough.""")
note("""## 12 / Beside the CDC's research groups

Each week research groups send forecasts to the CDC's FluSight challenge. These forecasts were submitted live. I replayed the corresponding Wednesdays afterwards. `teams.py` reads their files from the pinned archive and uses five common quantiles. An entry can omit some rows. Section 13 compares both forecasts directly on their intersection.

- The CDC's own baseline uses the newest public count as its median. Comparing it with the count in the rebuilt files checks one input. It cannot establish which data each team used.
- An entry is ranked if it covers at least 90% of the rows in a period. Its score is divided by the baseline's score on the same rows. The head-to-head table in section 13 instead compares each pair on their shared rows. Missing forecasts can change the ordering.
- Entries made by the CDC itself, such as the ensemble, are shown but not counted.
- The archive has no files for November 12, 2025 and September 30, 2026, so those dates drop out here.""")
module("teams.py")
code("""
import teams

saved_entries = source / "teams"
if (saved_entries / "forecasts.parquet").exists():
    for name in ("forecasts.parquet", "source.json", "entries.csv"):
        shutil.copyfile(saved_entries / name, Path("teams") / name)
    scored, table = teams.build()
else:
    scored, table = teams.build(cache=work / "hub")            # about two minutes, reads only the files it needs
print(json.loads(Path("teams/source.json").read_text()))
seen = json.loads(Path("teams/same_view.json").read_text())
print("CDC baseline equals the newest count in the rebuilt files:", seen["same"], "of", seen["rows"])

show = {"first": "First model", "revised": "Revised model", "cdc": "CDC ensemble"}
lines = []
for period, first in teams.FIRST.items():
    t = table[table.period.eq(period) & table.lead.eq(0)].set_index("name")
    for key, name in (("first", f"own:{first}"), ("revised", "own:C3"), ("cdc", "FluSight-ensemble")):
        r = t.loc[name]
        lines.append([period, show[key], r.relative, f"{r.ahead_of} of {r.entries}", r.miss])
display(pd.DataFrame(lines, columns=["period", "model", "error / baseline", "ahead by ratio", "average miss"]).round(2))
""")
code("""
fig, axes = plt.subplots(3, 1, figsize=(11, 6.2), sharex=True)
titles = {"winter_2024": "Winter 2024 to 2025", "winter_2025": "Winter 2025 to 2026", "autumn_2026": "Autumn 2026"}
rng = np.random.default_rng(4)
for ax, (period, first) in zip(axes, teams.FIRST.items()):
    t = table[table.period.eq(period) & table.lead.eq(0)].set_index("name")
    groups = t[t.kind.eq("entry")].relative
    ax.scatter(groups.clip(upper=1.5), rng.uniform(-0.5, 0.5, len(groups)), color=INK["groups"], s=42, label="Entry from a research group")
    for name, ink, label in (("FluSight-ensemble", "cdc", "CDC ensemble"), (f"own:{first}", "first", "First model"), ("own:C3", "revised", "Revised model")):
        ax.scatter(t.loc[name].relative, 0, color=INK[ink], s=190, edgecolor="#000", linewidth=2, zorder=3, marker="D" if ink == "cdc" else "o", label=label)
    ax.axvline(1, color="#8b949d", ls="--", lw=1)
    ax.set(yticks=[], ylim=(-1.1, 1.1), title=titles[period])
    ax.spines["left"].set_visible(False)
axes[-1].set_xlabel("Error compared with the CDC baseline. Further left is better. Values above 1.5 sit at the edge.")
axes[0].legend(frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1, 1.02), fontsize=10)
plt.tight_layout()
display(fig)
plt.close(fig)

day = scored[scored.origin.eq("2026-01-07") & scored.horizon.eq(2)]
total = day.groupby("name").agg(expected=("q500", "sum"), places=("location", "nunique"), recorded=("y", "sum")).query("places == 52")
groups = total[~total.index.str.startswith(("own:", "FluSight-"))].expected
print("January 7, for the week ending January 24:", round(total.recorded.iloc[0]), "recorded |", len(groups), "complete entries,", (groups > total.recorded.iloc[0]).sum(), "too high |",
      "first model", round(total.expected["own:v1"]), "| higher than that:", (groups > total.expected["own:v1"]).sum())
""")
note("""The first model would have beaten every entry in the winter it was designed on and almost none in the next. The revised model lands in the middle of the field each time. The CDC ensemble scored better than the revised model across all three periods.

Positions move a lot when the dates are drawn again, so read them as rough. `teams/rank_range.csv` holds the ranges for the winters.""")
code("""
display(pd.read_csv("teams/rank_range.csv"))
""")
note("""## 13 / Can similar weeks help at a turn?

The revised model is a network that reads a local sequence. A tree can also use changes across locations. At each issue date I calculate the size of the wave, recent growth, the change in growth and how many places have started to fall.

- Each tree finds historical weeks with a similar trajectory. Outcomes in its matching leaf share the tree's vote equally.
- I estimate five quantiles from those votes. The target is log growth relative to the latest count. Adding five to both counts keeps zeros finite.
- I fit a forest with and without the extra winter. The blend averages corresponding quantiles from the extended forest and the revised model. The 50/50 split gives each model one vote. All three periods were visible when I chose this experiment.
- The dates overlap in time. Dropping a Wednesday checks sensitivity to that date. It does not give an independent confidence interval.""")
module("phase.py")
module("paired.py")
code("""
import phase
import paired
forecasts = phase.run(prepared=(panel, x, labels))
tables = paired.build()
display(pd.read_csv("phase/training.csv"))
overall = tables["scores"].query("sample == 'hub' and lead == 0")
methods = ["C3", "forest", "forest_history", "half_mix", "FluSight-ensemble"]
columns = ["period", "model", "rows", "dates", "wis", "mae", "coverage", "width", "wins_vs_C3"]
display(overall.loc[overall.model.isin(methods),columns].round(3))
""")
note("""### Average error and the January reversal

The left plot scores all matched forecasts, including the ranges. The right plot adds the middle estimates across the 52 places for one forecast date. The sum of local medians is only an approximation to a national median.""")
code("""
compare_ids = ["C3", "half_mix", "FluSight-ensemble"]
by_period = overall.pivot(index="period", columns="model", values="wis")
turn = pd.read_csv("phase/turn.csv").query("origin == '2026-01-07'").set_index("model")
fig, (a, b) = plt.subplots(1,2,figsize=(12,4.2))
colors = [INK["revised"], "#f6c776", INK["cdc"]]
by_period.loc[list(titles),compare_ids].rename(index=dict(zip(titles, ["2024/25","2025/26","Autumn"])),
    columns=dict(zip(compare_ids, ["Revised","Blend","CDC ensemble"]))).plot.bar(ax=a, color=colors, rot=0, width=.76)
a.set(title="Error per matched forecast", ylabel="Weighted interval score", xlabel="")
a.legend(frameon=False, fontsize=9)
values = [turn.at["C3","q500"], turn.at["half_mix","q500"], turn.at["C3","y"]]
bars = b.bar(["Revised","Blend","Recorded"], values, color=colors[:2]+["#d4dee6"])
b.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=3)
b.set(title="Week ending January 24, 2026", ylabel="Flu admissions", ylim=(0,max(values)*1.20))
fig.tight_layout()
display(fig)
plt.close(fig)
""")
note("""### A direct comparison on the same forecasts

For each entry I keep only rows it shares with the model. I use untransformed counts for the main score. The log scale is a sensitivity check. These rules differ from the official FluSight evaluation. The CDC ensemble is a reference and is excluded from the entry count.

The data includes two partially observed autumn dates. Compare all scored dates with complete dates below. The hub sample also excludes the September 30 issue because it has no matching submissions.""")
code("""
direct = tables["head_to_head"].query("lead == 0 and scale == 'wis'")
display(direct[["period","model","entries","ahead","ties","low","high","full","ahead_full"]])
sensitivity = tables["scores"].query("period == 'autumn_2026' and lead == 0 and model in ['C3','half_mix']")
display(sensitivity[["sample","model","rows","dates","wis","mae","direction","coverage","width"]].round(3))
""")
note("""### How much rides on a few Wednesdays?

A single date contributes as many as 156 forecasts. Neighboring weeks often cover the same wave. I remove entire issue dates together, then remove each possible run of four dates in the winters. Positive gain means less error for the blend. If the range crosses zero, omitting a stretch of dates can change which model looks better.""")
module("stability.py")
code("""
import stability
omissions = stability.evaluate()
display(omissions.round(2))
""")
note("""A lower average does not resolve the January failure. The network and trees both projected too many admissions that week. The combined forecast remains outside the weekly record until it has a prospective evaluation plan and timestamped forecasts.""")
note("""## 14 / Recheck the saved files

Recompute each score, test the boundary dates, repeat the comparison with the groups by a second route, and reload the selected December candidate. This step writes a rehearsal. It cannot issue forecasts or update the public record.""")
module("flstudy/freeze.py")
module("tests/test_replay.py")
module("tests/test_teams.py")
module("tests/test_phase.py")
code("""
from flstudy.freeze import freeze
checks = verify(winter)
preview = freeze(winter, panel, x, labels, cfg)
checks["rehearsal_rows"] = len(preview) if preview is not None else 0
c.write_json(winter / "verification.json", checks)
subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "tests"], check=True)
manifest(winter, True)
print("Verified winter fits", checks["fits"], "| Training epochs", checks["epochs"])
print("Verified files", manifest(winter) + manifest(autumn))
""")
note("""## 15 / Open the dashboard

The page is one HTML file that works without a connection. Its numbers come from the tables written above. The archive holds the page, scored tables, fitted weights and check files. Results can move slightly between processors and library versions.""")
module("page_data.py")
module("page_build.py", "../src/forecastledger/page_build.py")
module("site/page.html", "../src/forecastledger/site/page.html")
module("site/style.css", "../src/forecastledger/site/style.css")
module("site/app.js", "../src/forecastledger/site/app.js")
code("""
import page_build
import page_data
from zipfile import ZipFile, ZIP_DEFLATED

fonts = source.parent / "src/forecastledger/site/fonts.css"
if fonts.exists():
    shutil.copyfile(fonts, Path("site/fonts.css"))
page_data.build(work / "site/data.json")
dashboard = work / "ForecastLedger.html"
dashboard.write_text(page_build.build_page(), encoding="utf8")
credit_file = Path("teams/ATTRIBUTION.md")
if (saved_entries / "ATTRIBUTION.md").exists():
    shutil.copyfile(saved_entries / "ATTRIBUTION.md", credit_file)
else:
    credit_file.write_text("FluSight entries and license terms are listed in entries.csv. "
        "This subset keeps five quantiles, three leads and 52 locations. Original forecasts at "
        f"https://github.com/cdcepi/FluSight-forecast-hub/tree/{teams.COMMIT}/model-output "
        "https://creativecommons.org/licenses/by/4.0/ and https://creativecommons.org/licenses/by-sa/4.0/")
archive = work / "ForecastLedger_results.zip"
with ZipFile(archive, "w", ZIP_DEFLATED) as z:
    z.write(dashboard, dashboard.name)
    for folder in ("results", "later_results", "extra_winter", "teams", "phase", "sensitivity"):
        for file in sorted((work / folder).rglob("*")):
            if file.is_file():
                z.write(file, file.relative_to(work).as_posix())
with ZipFile(archive) as z:
    assert z.testzip() is None
print("Wrote", dashboard.name, "and", archive.name, "in", work.relative_to(home))
if "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(archive))
""")
for i, cell in enumerate(cells):
    cell["id"] = f"study-{i:02d}"
doc = nb.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        }
    },
)
nb.validate(doc)
nb.write(doc, out)
print(out.name, len(cells), "cells")
