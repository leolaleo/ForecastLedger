"""Independent scoring and evidence checks. No torch or training imports."""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

K = ["origin", "location", "horizon", "target_end"]
Q = ["q025", "q250", "q500", "q750", "q975"]
LEVELS = np.array([0.025, 0.25, 0.5, 0.75, 0.975])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def independent(data):
    p = data[Q].to_numpy()
    y = data.y.to_numpy()
    require(
        np.isfinite(p).all() and (p >= 0).all() and (np.diff(p, axis=1) >= 0).all(),
        "Invalid quantile order",
    )
    d = y[:, None] - p
    return data.assign(
        WIS=2 * np.maximum(d * LEVELS, d * (LEVELS - 1)).mean(axis=1),
        MAE=abs(d[:, 2]),
        cover95=(d[:, 0] >= 0) & (d[:, 4] <= 0),
        cover50=(d[:, 1] >= 0) & (d[:, 3] <= 0),
        lower=d[:, 0] < 0,
        upper=d[:, 4] > 0,
    )


def check_v1(inputs):
    raw = pd.read_parquet(inputs / "replay.parquet")
    scores = independent(raw)
    expected = pd.read_csv(inputs / "overall.csv").set_index("model")
    for m, r in expected.iterrows():
        sample = scores[scores.model == m]
        require(len(sample) == 4056 and not sample.duplicated(K).any(), "Bad v1 keys")
        np.testing.assert_allclose(
            sample[["WIS", "MAE", "cover95"]].mean(),
            r[["WIS", "MAE", "cover_95"]],
            rtol=0,
            atol=1e-8,
        )
    require(
        len(raw.drop_duplicates(["target_end", "location"])) == 1508,
        "Unexpected v1 pairs",
    )
    return scores


def verify(root):
    root = Path(root)
    df = pd.read_parquet(root / "forecasts.parquet")
    labels = pd.read_parquet(root / "labels.parquet")
    cfg = json.loads((root / "plan.json").read_text())
    require(not df.duplicated(K + ["model"]).any(), "Duplicate forecast")
    require(len(labels) == 7176 and labels.y.notna().sum() == 7072, "Missing outcomes")
    require(
        (labels.label_status.eq("observed") == labels.y.notna()).all(),
        "Bad outcome status",
    )
    observed = labels.dropna(subset=["y"])
    require(
        (observed.label_vintage - observed.target_end).dt.days.between(28, 42).all(),
        "Outcome age",
    )
    require(
        (df.target_end - df.origin).dt.days.eq(df.horizon * 7 + 3).all(),
        "Wrong horizon",
    )
    require((df.origin - df.anchor).dt.days.eq(4).all(), "Wrong anchor")
    require(df.groupby(K).v2_hash.nunique().eq(1).all(), "Different information sets")
    require(
        set(df.model)
        == {
            "v1",
            "persistence",
            "seasonal",
            "trees",
            "blend",
            "calibrated",
            *cfg["variants"],
            *(f"{v}.{s}" for v in cfg["variants"] for s in cfg["seeds"]),
        },
        "Missing variant",
    )
    keys = labels.set_index(K).index
    for name, part in df.groupby("model"):
        idx = (
            keys[keys.get_level_values("origin") >= pd.Timestamp("2025-11-12")]
            if name == "v1"
            else keys
        )
        require(
            idx.symmetric_difference(part.set_index(K).index).empty,
            f"Missing requests in {name}",
        )
    scored = independent(df.merge(observed, on=K, validate="many_to_one"))
    facts = []

    def check_table(file, sample, by):
        reference = pd.read_csv(root / (file + ".csv"))
        if "origin" in by:
            reference.origin = pd.to_datetime(reference.origin)
        grouped = sample.groupby(by)
        actual = grouped.agg(
            WIS=("WIS", "mean"),
            MAE=("MAE", "mean"),
            cover50=("cover50", "mean"),
            cover95=("cover95", "mean"),
            rows=("y", "size"),
            below=("lower", "mean"),
            above=("upper", "mean"),
        )
        reported = reference.set_index(by)
        require(
            actual.index.symmetric_difference(reported.index).empty
            and reported.index.is_unique,
            file,
        )
        diff = (actual - reported[actual.columns]).abs().to_numpy().max()
        require(diff < 1e-8, f"Score discrepancy in {file}")
        facts.append(dict(table=file, groups=len(actual), max_difference=float(diff)))

    seed = scored.model.str.contains(".", regex=False)
    whole = scored[~seed]
    later = whole[whole.block.isin(["A", "B"])]
    check_table("overall", later, ["model"])
    check_table("by_horizon", later, ["model", "horizon"])
    check_table("by_block", whole, ["model", "block"])
    check_table("by_origin", whole, ["model", "block", "origin"])
    check_table("by_seed", scored[seed], ["model", "block"])

    check_table("by_regime", later, ["model", "regime"])
    check_table("by_volume", later, ["model", "volume"])
    check_table(
        "by_location",
        later.assign(location=later.location.astype(int)),
        ["model", "location"],
    )
    check_table(
        "by_month",
        later.assign(month=later.origin.dt.strftime("%Y-%m")),
        ["model", "month"],
    )
    card = pd.read_csv(root / "selection.csv").set_index("model")
    daily = (
        whole[whole.model.ne("v1")]
        .groupby(["model", "block", "origin", "regime"])[["WIS", "MAE"]]
        .mean()
        .reset_index()
    )
    four = daily.groupby(["model", "block"])[["WIS", "MAE"]].mean()
    np.testing.assert_allclose(
        card[["wis", "abs_error"]], four.groupby(level=0).mean().loc[card.index]
    )
    np.testing.assert_allclose(card.winter, four.xs("A", level=1).loc[card.index].MAE)
    rise = daily[daily.regime.eq("rising")]
    np.testing.assert_allclose(
        card.rise, rise.groupby("model").MAE.mean().loc[card.index]
    )
    stats = pd.read_csv(root / "overall.csv").set_index("model")
    for name, rows in later.groupby("model"):
        row = stats.loc[name]
        err = rows.q500 - rows.y
        np.testing.assert_allclose(
            [row.bias, row.width95, row.width50, row.over1000, row.over2000],
            [
                err.mean(),
                (rows.q975 - rows.q025).mean(),
                (rows.q750 - rows.q250).mean(),
                (err.abs().round(6) >= 1000).sum(),
                (err.abs().round(6) >= 2000).sum(),
            ],
            atol=1e-8,
        )
    runs = later.groupby(["origin", "model"]).WIS.mean().unstack()
    for line in pd.read_csv(root / "bootstrap.csv").itertuples():
        diff = runs[line.model] - runs[line.reference]
        require(int((diff < -1e-6).sum()) == line.dates_won, "Date wins")
        np.testing.assert_allclose(diff.mean(), line.mean, atol=1e-9)
    for row in pd.read_csv(root / "cases.csv").itertuples():
        window = later[
            (later.model == row.model)
            & (later.origin == row.origin)
            & (later.horizon == 2)
        ]
        require(len(window) == 52, "Diagnostic coverage")
        np.testing.assert_allclose(
            [row.forecast_sum, row.outcome_sum, row.MAE],
            [window.q500.sum(), window.y.sum(), window.MAE.mean()],
            atol=1e-8,
        )

    def q(m):
        return df[df.model == m].sort_values(K)[Q].to_numpy()

    for v in cfg["variants"]:
        np.testing.assert_allclose(
            q(v), np.mean([q(f"{v}.{s}") for s in cfg["seeds"]], axis=0), rtol=1e-10
        )
    np.testing.assert_array_equal(q("T2")[:, 2], q("calibrated")[:, 2])
    t = df[df.model == "T2"].sort_values(K)
    active = (t.decline_share.to_numpy() >= 0.60) & (
        t.q500.to_numpy() > t.anchor_count.to_numpy()
    )
    np.testing.assert_allclose(
        q("blend"),
        np.where(active[:, None], q("T2") * 0.25 + q("persistence") * 0.75, q("T2")),
    )
    audit = pd.read_csv(root / "splits.csv")
    require((audit.latest_label < audit.fit_before).all(), "Training used a late label")
    logs = pd.read_csv(root / "training.csv")
    require(
        len(logs) == len(cfg["variants"]) * len(cfg["seeds"]) * 4 * cfg["epochs"],
        "Incomplete training log",
    )
    require(
        np.isfinite(logs[["gradient", "loss", "weight_change"]]).all().all()
        and (logs.weight_change > 0).all(),
        "Bad training trace",
    )
    for f in (root / "fits").glob("*/*/*/fit.json"):
        require(
            sha(f.with_name("weights.pt"))
            == json.loads(f.read_text())["weights_sha256"],
            "Checkpoint digest",
        )
    decision = json.loads((root / "decision.json").read_text())
    require(not decision["live"] and not decision["published"], "Invalid replay scope")
    if cfg["mode"] == "smoke":
        require(decision["challenger"] is None, "A smoke result cannot be promoted")
    return dict(
        scores=facts,
        fits=logs.groupby(["block", "model", "seed"]).ngroups,
        epochs=len(logs),
        requests=len(labels),
        scored_per_variant=len(observed),
        rows=len(df),
        unscored_per_variant=len(labels) - len(observed),
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(root, write=False):
    root = Path(root)
    path = root / "manifest.json"
    sig = {
        f.relative_to(root).as_posix(): sha(f)
        for f in sorted(root.rglob("*"))
        if f.is_file() and f != path
    }
    if write:
        path.write_text(json.dumps(sig, indent=2), encoding="utf-8")
    else:
        require(sig == json.loads(path.read_text()), "Evidence files changed")
    return len(sig)


if __name__ == "__main__":
    import sys

    path = Path(sys.argv[1])
    print("Verified files", manifest(path))
    print(json.dumps(verify(path), indent=2))
