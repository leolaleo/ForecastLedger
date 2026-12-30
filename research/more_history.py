"""Give the same models one more winter to learn from. The plan was written first: extra_winter/PLAN.md

The first archived release, from September 2023, already lists weekly counts back to February 2022.
Those weeks include the winter of 2022 to 2023, which peaked in early December. No earlier model
used them, because training rows began with the first release.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import io
import json

import numpy as np
import pandas as pd
import torch

from flstudy import compare
from flstudy.data import BLOCKS, KEY, Q, c, features, prepare, split
from flstudy.fit import infer, fit, plan

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "extra_winter"
FIRST_DATE = "2022-05-04"                       # the first Wednesday with twelve reported weeks behind it
CUT, END = "2026-09-30", "2026-12-16"
NETS = {"H0": "C0", "H3": "C3", "H5": "T3"}      # new name: inputs copied from
TREES = "G3"
MIXES = {"M1": ("H3", TREES), "M2": ("H5", TREES)}
SEASONAL = {"log_season", "season_missing", "season_gap", "year_sin", "year_cos"}


# rows from before the archive began
def earlier_panel(panel):
    """Wednesdays before the first release, each cut off at the Saturday that would have been the newest."""
    first = panel.calendar.iloc[0]
    known = panel.snapshot(first.origin)
    dates = pd.date_range(FIRST_DATE, first.origin - 7 * c.DAY, freq="7D")
    calendar = pd.DataFrame({"source_as_of": first.source_as_of, "newest_week": dates - 4 * c.DAY, "origin": dates,
                             "reference_date": dates + 3 * c.DAY, "anchor": dates - 4 * c.DAY, "days_since_previous": 7.0})
    values = np.stack([np.where((panel.weeks <= last)[:, None], known, np.nan) for last in calendar.anchor])
    return c.Panel(calendar, panel.weeks, panel.locations, panel.names, values)


def earlier_rows(panel):
    """Inputs and answers. An answer is at least 28 days old in the first release and counts as published that day."""
    first = panel.calendar.iloc[0]
    old = earlier_panel(panel)
    x = pd.concat([features(old, day) for day in old.calendar.origin], ignore_index=True)
    counts = pd.DataFrame(panel.snapshot(first.origin), index=panel.weeks, columns=panel.locations).stack().rename("y")
    counts = counts.rename_axis(["target_end", "location"]).reset_index()
    y = x[KEY].merge(counts, on=["target_end", "location"], how="left", validate="many_to_one")
    y["label_vintage"] = first.origin
    keep = (y.target_end + 28 * c.DAY <= first.origin) & y.y.notna() & x.anchor_count.notna()
    return x[keep].reset_index(drop=True), y[keep].reset_index(drop=True)


def period(x, labels, block):
    if block != "autumn":
        train, y, test, _ = split(x, labels, block)
        return train, y, test
    keep = c.may_fit(x, labels, CUT)
    later = x.origin.between(CUT, END) & x.anchor_count.notna()
    return x[keep].reset_index(drop=True), labels.loc[keep, "y"].to_numpy(), x[later].reset_index(drop=True)


# fits
def one(job):
    name, block, seed, x, y, test, cfg = job
    torch.set_num_threads(1)
    net, meta = fit(x, y, NETS[name], seed, cfg)
    kept = dict(settings=meta["settings"], transforms=meta["transforms"], seconds=round(sum(e["seconds"] for e in meta["epochs"]), 1),
                first_loss=meta["epochs"][0]["loss"], last_loss=meta["epochs"][-1]["loss"], rows=len(y))
    return f"{block}/{name}/{seed}", net.state_dict(), kept, infer(net.eval(), meta, test)


def tree_forecast(x, y, test):
    t = c.fit_transforms(x)
    t["numeric"] = [n for n in t["numeric"] if n not in SEASONAL]
    model = c.fit_trees(x, y, t, c.TREE_TRIALS["depth3"], c.TREE_COMMON, 17, threads=1)
    return c.to_counts(c.predict_trees(model, test, t)[0], test.anchor_count)


def run(blocks, out, workers=2, epochs=None, seeds=None):
    """Train on the older rows plus the usual ones, then forecast the same dates as before."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    panel, x, labels = prepare()
    older, answers = earlier_rows(panel)
    cfg = plan(False, "cpu")
    cfg.update(epochs=epochs or cfg["epochs"], seeds=seeds or cfg["seeds"])
    parts, jobs = {}, []
    for block in blocks:
        train, y, test = period(x, labels, block)
        both = pd.concat([older, train], ignore_index=True)[train.columns]
        target = np.concatenate([answers.y.to_numpy(), y])
        parts[block] = (test, {TREES: [tree_forecast(both, target, test)]})
        jobs += [(name, block, seed, both, target, test, cfg) for name in NETS for seed in cfg["seeds"]]
        print(block, "training rows", len(train), "+", len(older), "| forecasts", len(test), flush=True)
    weights, notes = {}, {}
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    for key, state, note, q in (pool.map if pool else map)(one, jobs):
        block, name, _ = key.split("/")
        parts[block][1].setdefault(name, []).append(q)
        weights[key], notes[key] = state, note
        done = [k for k in notes if k.startswith(block + "/")]
        if len(done) == len(NETS) * len(cfg["seeds"]):
            print(block, "trained", len(done), "networks in", round(sum(notes[k]["seconds"] for k in done)), "s", flush=True)
    if pool:
        pool.shutdown()
    return assemble(parts, weights, notes)


def assemble(parts, weights, notes):
    rows = []
    for block, (test, seeds_of) in parts.items():
        mean = {name: np.mean(q, axis=0) for name, q in seeds_of.items()}
        mean.update({name: (mean[a] + mean[b]) / 2 for name, (a, b) in MIXES.items()})
        for name, q in mean.items():
            d = test[[*KEY, "anchor_count", "regime"]].assign(model=name, block=block)
            d[Q] = q
            rows.append(d)
    return pd.concat(rows, ignore_index=True), weights, notes


def restore(blocks, folder, panel, x, labels):
    """Rebuild predictions from the distributed weights, including a fresh tree fit."""
    folder = Path(folder)
    stored = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    log = json.loads((folder / "fits.json").read_text())
    older, answers = earlier_rows(panel)
    parts, weights, notes = {}, {}, {}
    for block in blocks:
        train, y, test = period(x, labels, block)
        both = pd.concat([older, train], ignore_index=True)[train.columns]
        target = np.concatenate([answers.y.to_numpy(), y])
        runs = {TREES: [tree_forecast(both, target, test)]}
        for name in NETS:
            runs[name] = []
            for seed in plan(False, "cpu")["seeds"]:
                key = f"{block}/{name}/{seed}"
                weights[key], notes[key] = stored[key], log[key]
                runs[name].append(predict_again(x, labels, weights, notes, key))
        parts[block] = (test, runs)
    rows, weights, notes = assemble(parts, weights, notes)
    saved = pd.read_parquet(folder / "forecasts.parquet")
    def values(d):
        return d[d.block.isin(blocks)].set_index(["model", *KEY])[Q].sort_index()
    pd.testing.assert_frame_equal(values(rows), values(saved), atol=0.001, rtol=1e-5)
    print("Verified", len(weights), "saved networks")
    return rows, weights, notes


def predict_again(x, labels, weights, notes, key):
    """Forecast from saved weights alone."""
    block, name, _ = key.split("/")
    net = c.QuantileGRU(**notes[key]["settings"])
    net.load_state_dict(weights[key])
    return infer(net.eval(), notes[key], period(x, labels, block)[2])


# choice
def choose(new, results=ROOT / "results"):
    """The selection rule of the first study, unchanged, with the new candidates added. Winters only."""
    old = pd.read_parquet(Path(results) / "forecasts.parquet")
    old = old[~old.model.str.contains(".", regex=False)]
    labels = pd.read_parquet(Path(results) / "labels.parquet")
    columns = [*KEY, *Q, "model", "block", "regime", "anchor_count"]
    rows = pd.concat([old[columns], new.loc[new.block.isin(BLOCKS), columns]], ignore_index=True)
    scored = compare.score(rows.assign(trigger=False, adjusted=False), labels)
    log = pd.read_csv(Path(results) / "training.csv")[["model", "parameters"]]
    size = log.groupby("model").parameters.max()
    same = {**NETS, **{name: NETS[a] for name, (a, _) in MIXES.items()}}
    log = pd.concat([log, pd.DataFrame([dict(model=m, parameters=size[k]) for m, k in same.items()])])
    before = compare.ORDER
    try:
        compare.ORDER = (*before, *NETS, TREES, *MIXES)
        rank, winner = compare.choose(scored, log)
    finally:
        compare.ORDER = before
    seasons = scored.assign(period=np.where(scored.block.isin(["D1", "D2"]), "winter_2024", "winter_2025"))
    seasons = seasons.groupby(["model", "period", "origin"])[["wis", "abs_error"]].mean().groupby(["model", "period"]).mean()
    return rank, winner, seasons.reset_index()


def autumn(new):
    old = pd.read_parquet(ROOT / "later_results/forecasts.parquet")
    truth = pd.read_parquet(ROOT / "later_results/outcomes.parquet")[[*KEY, "y"]].dropna()
    rows = pd.concat([old[[*KEY, *Q, "model"]], new.loc[new.block.eq("autumn"), [*KEY, *Q, "model"]]])
    d = rows.merge(truth, on=KEY, validate="many_to_one")
    s = c.score_rows(d.y.to_numpy(), d[Q].to_numpy()).reset_index(drop=True)
    d = d[["model", "origin"]].join(s)
    return d.groupby("model").agg(rows=("wis", "size"), wis=("wis", "mean"), abs_error=("abs_error", "mean"), in_95=("in_95", "mean")).reset_index().sort_values("wis")


def save(out, new, weights, notes):
    out = Path(out)
    new.to_parquet(out / "forecasts.parquet", index=False, compression="zstd")
    buffer = io.BytesIO()
    torch.save(weights, buffer)
    (out / "weights.pt").write_bytes(buffer.getvalue())
    (out / "fits.json").write_text(json.dumps(notes, indent=1) + "\n")
    rank, winner, seasons = choose(new)
    rank.round(6).to_csv(out / "selection.csv", index=False)
    seasons.round(6).to_csv(out / "by_winter.csv", index=False)
    later = autumn(new)
    later.round(6).to_csv(out / "autumn.csv", index=False)
    score = later.set_index("model").wis
    decision = dict(chosen_on_winters=winner, chosen_autumn_score=round(float(score[winner]), 4), current="C3", current_autumn_score=round(float(score["C3"]), 4),
                    outcome="keep C3" if score[winner] >= score["C3"] else f"{winner} did better on the later dates")
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    return rank, later, decision


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/extra_winter"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    winters = run(list(BLOCKS), args.out, args.workers)
    print("Chosen on the two winters:", choose(winters[0])[1])
    later = run(["autumn"], args.out, args.workers)
    everything = pd.concat([winters[0], later[0]], ignore_index=True)
    print(save(args.out, everything, {**winters[1], **later[1]}, {**winters[2], **later[2]})[2])
