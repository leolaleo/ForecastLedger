"""Replay a later period with an earlier training cutoff and a fixed model list."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from flstudy.data import c, KEY, Q, prepare
from flstudy.fit import plan, task, load, infer, VARIANTS
from flstudy.verify import independent, require, manifest

CUT = pd.Timestamp("2026-09-30")
END = pd.Timestamp("2026-12-16")
EPOCHS = {17: 14, 29: 16, 43: 28}
FOCUS = ["C3", "v1_refit", "persistence"]


def period(x, labels):
    keep = c.may_fit(x, labels, CUT)
    selected = x.origin.between(CUT, END) & x.anchor_count.notna()
    train = x[keep].reset_index(drop=True)
    y = labels.loc[keep, "y"].to_numpy()
    test = x[selected].reset_index(drop=True)
    if (
        len(train) != 12272
        or len(test) != 12 * 156
        or labels.loc[keep, "label_vintage"].max() >= CUT
    ):
        raise ValueError("Unexpected release history")
    return (
        train,
        y,
        test,
        labels.loc[selected, KEY + ["y", "label_vintage", "label_status"]].reset_index(
            drop=True
        ),
    )


def fit_later(root, x, labels, cfg, workers=1):
    train, y, test, _ = period(x, labels)
    base = dict(
        cfg, blocks={"E": [str(CUT.date()), str(END.date())]}, experiment="later-1"
    )
    specs = [(v, s, cfg["epochs"]) for v in VARIANTS for s in cfg["seeds"]]
    specs += [
        ("v1_refit", s, EPOCHS[s] if cfg["mode"] == "full" else 2) for s in cfg["seeds"]
    ]
    meta = dict(
        base,
        recipes=specs,
        train=len(y),
        last_label=str(
            labels.loc[c.may_fit(x, labels, CUT), "label_vintage"].max().date()
        ),
    )
    jobs = []
    for name, seed, epochs in specs:
        fitcfg = dict(base, epochs=epochs)
        fp = c.digest_of(
            [
                fitcfg,
                name,
                seed,
                train.v2_hash.tolist(),
                y.tolist(),
                test.v2_hash.tolist(),
            ]
        )
        variant = "C0" if name == "v1_refit" else name
        jobs.append(
            (
                root / "fits" / name / str(seed),
                "E",
                variant,
                seed,
                fitcfg,
                fp,
                train,
                y,
                test,
            )
        )
    if workers > 1:
        if cfg["device"] == "cuda":
            raise ValueError("Only one worker per GPU")
        with ProcessPoolExecutor(workers) as pool:
            for name in pool.map(task, jobs):
                print(name, flush=True)
    else:
        for job in jobs:
            print(task(job), flush=True)
    c.write_json(root / "settings.json", meta)


def project(root, panel, x, labels):
    import torch

    torch.set_num_threads(1)
    train, y, test, observed = period(x, labels)
    meta = json.loads((root / "settings.json").read_text())
    methods = {}
    for name in [*VARIANTS, "v1_refit"]:
        members = []
        for s in meta["seeds"]:
            path = root / "fits" / name / str(s)
            model, receipt = load(path)
            expected = (
                EPOCHS[s]
                if name == "v1_refit" and meta["mode"] == "full"
                else meta["epochs"]
            )
            require(
                receipt["seed"] == s
                and receipt["block"] == "E"
                and len(receipt["epochs"]) == expected,
                "Wrong weights",
            )
            pred = infer(model, receipt, test)
            np.testing.assert_allclose(
                pred, np.load(path / "check.npy"), rtol=1e-5, atol=0.001
            )
            members.append(pred)
        methods[name] = np.mean(members, axis=0)
    methods["persistence"] = c.predict_baseline(
        test, c.fit_baselines(train, y), "persistence"
    )
    trans = c.fit_transforms(train)
    trees = c.fit_trees(
        train, y, trans, c.TREE_TRIALS["depth3"], c.TREE_COMMON, 17, threads=2
    )
    methods["trees"] = c.to_counts(
        c.predict_trees(trees, test, trans)[0], test.anchor_count
    )
    forecasts = []
    for name, q in methods.items():
        rows = test[KEY + ["v2_hash", "regime", "anchor_count"]].copy()
        rows["model"] = name
        rows[Q] = q
        forecasts.append(rows)
    pd.concat(forecasts, ignore_index=True).to_parquet(
        root / "forecasts.parquet", index=False
    )
    # Keep the last visible count separate from the first mature outcome.
    last = panel.calendar.origin.max()
    latest = pd.DataFrame(
        panel.snapshot(last), index=panel.weeks, columns=panel.locations
    )
    recent = (
        latest.stack()
        .rename("latest")
        .rename_axis(["target_end", "location"])
        .reset_index()
    )
    ans = observed.merge(
        recent, on=["target_end", "location"], how="left", validate="many_to_one"
    )
    ans.to_parquet(root / "outcomes.parquet", index=False)


def summarize(d, by):
    return d.groupby(by, as_index=False).agg(
        rows=("y", "size"),
        dates=("origin", "nunique"),
        WIS=("WIS", "mean"),
        MAE=("MAE", "mean"),
        inside95=("cover95", "mean"),
        width95=("width", "mean"),
        bias=("error", "mean"),
    )


def evaluate_later(root):
    f = pd.read_parquet(root / "forecasts.parquet")
    ans = pd.read_parquet(root / "outcomes.parquet")
    require(
        not f.duplicated(["model"] + KEY).any()
        and f.model.nunique() == 12
        and len(f) == 12 * 12 * 156,
        "Forecast pairing",
    )
    d = f.merge(ans, on=KEY, validate="many_to_one")
    seen = d.y.notna()
    require(
        (d.label_vintage[seen] - d.target_end[seen]).dt.days.between(28, 42).all(),
        "Wrong label age",
    )
    scored = independent(d[seen].copy())
    counts = scored[scored.model == "C3"].groupby("origin").size()
    require(counts.tolist() == [156] * 5 + [104, 52], "Incomplete horizon accounting")
    complete = counts.index[counts.eq(156)]
    latest = independent(
        d.dropna(subset=["latest"]).drop(columns="y").rename(columns={"latest": "y"})
    )
    groups = {
        "mature": scored,
        "complete": scored[scored.origin.isin(complete)],
        "latest": latest,
    }
    results = []
    for title, part in groups.items():
        part = part.assign(width=part.q975 - part.q025, error=part.q500 - part.y)
        per = summarize(part, ["origin", "model", "regime"])
        p = per.pivot(index="origin", columns="model", values="WIS")
        overall = summarize(part, ["model"])
        overall["date_WIS"] = overall.model.map(p.mean())
        overall["wins_vs_v1"] = overall.model.map(p.lt(p.v1_refit, axis=0).sum())
        overall["wins_vs_flat"] = overall.model.map(p.lt(p.persistence, axis=0).sum())
        results.append(overall.assign(sample=title))
        per.to_csv(root / (title + "_dates.csv"), index=False)
    full = pd.concat(results, ignore_index=True)
    full.to_csv(root / "summary.csv", index=False)
    summarize(
        scored.assign(width=scored.q975 - scored.q025, error=scored.q500 - scored.y),
        ["horizon", "model"],
    ).to_csv(root / "by_horizon.csv", index=False)
    c.write_json(
        root / "scope.json",
        dict(
            cutoff=str(CUT.date()),
            used_to_choose=False,
            live=False,
            rows=936,
            complete_dates=5,
            dates=7,
            snapshot="2026-12-23",
            pending=936,
        ),
    )
    manifest(root, True)
    return full


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/september"))
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    p, x, l = prepare()
    fit_later(a.out, x, l, plan(False, "cpu"), a.workers)
    project(a.out, p, x, l)
    print(
        evaluate_later(a.out).query("model in @FOCUS").round(3).to_string(index=False)
    )
