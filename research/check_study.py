"""Rebuild the autumn predictions and check the tables using interval widths and misses."""

from pathlib import Path
import hashlib
import json
import tempfile
import numpy as np
import pandas as pd
import more_history
import page_data
import teams
import torch
from flstudy.data import EXTRA, KEY, Q, c, prepare
from flstudy.verify import manifest, require
from later import CUT, project, evaluate_later

ROOT = Path(__file__).resolve().parent
NEW = ROOT / "later_results"


def interval_score(d):
    """Write WIS as the sum of weighted interval widths and outside distances."""
    score = 0.5 * (d.q500 - d.y).abs()
    for alpha, low, high in [(0.5, d.q250, d.q750), (0.05, d.q025, d.q975)]:
        score += (alpha / 2) * (high - low)
        score += (low - d.y).clip(lower=0) + (d.y - high).clip(lower=0)
    return score / 2.5


def rescore(root):
    forecast = pd.read_parquet(root / "forecasts.parquet")
    y = pd.read_parquet(root / "outcomes.parquet")
    totals = pd.read_csv(root / "summary.csv")
    keys = ["model", *KEY]
    require(not forecast.duplicated(keys).any(), "Duplicate forecasts")
    require(forecast.groupby(KEY).model.nunique().eq(12).all(), "Inconsistent coverage")
    require(forecast.groupby(KEY).v2_hash.nunique().eq(1).all(), "Different inputs")
    require(
        (forecast.target_end - forecast.origin)
        .dt.days.eq(3 + 7 * forecast.horizon)
        .all(),
        "Lead time",
    )
    require(y.origin.min() == CUT and y.target_end.dt.weekday.eq(5).all(), "Dates")
    require(
        (y.label_vintage - y.target_end).dt.days.dropna().between(28, 42).all(),
        "Outcome age",
    )
    joined = forecast.merge(y, on=KEY, how="left", validate="many_to_one")
    mature = y.dropna(subset=["y"])
    counts = mature.groupby("origin").size()
    require(counts.tolist() == [156] * 5 + [104, 52], "Outcome counts")
    for sample, n in [("mature", 936), ("complete", 780), ("latest", 1560)]:
        d = joined.copy()
        if sample == "complete":
            d = d[d.origin.isin(counts.index[counts.eq(156)])].copy()
        if sample == "latest":
            d["y"] = d.latest
        d = d.dropna(subset=["y"]).copy()
        require(len(d) == n * 12, "Wrong denominator")
        d["WIS"] = interval_score(d)
        d["MAE"] = (d.q500 - d.y).abs()
        d["width95"] = d.q975 - d.q025
        d["inside95"] = d.y.between(d.q025, d.q975)
        d["bias"] = d.q500 - d.y
        fields = ["WIS", "MAE", "inside95", "width95", "bias"]
        saved = totals[totals["sample"] == sample].set_index("model").sort_index()
        recomputed = d.groupby("model")[fields].mean()
        pd.testing.assert_frame_equal(saved[fields], recomputed, atol=1e-8, rtol=0)
        daily = d.groupby(["origin", "model"])[fields].mean()
        published = (
            pd.read_csv(root / f"{sample}_dates.csv", parse_dates=["origin"])
            .set_index(["origin", "model"])
            .sort_index()
        )
        pd.testing.assert_frame_equal(daily, published[fields], atol=1e-8, rtol=0)
        table = daily.WIS.unstack("model")
        for col, ref in [("wins_vs_flat", "persistence"), ("wins_vs_v1", "v1_refit")]:
            np.testing.assert_array_equal(
                (table - table[[ref]].values < 0).sum().values, saved[col].values
            )
        np.testing.assert_allclose(
            table.mean().values, saved["date_WIS"].values, rtol=0, atol=1e-8
        )
        print(sample, n, "rows per method, interval and point scores agree")


def extra_winter(x, labels):
    """Predict again from the 45 saved networks, then repeat the choice and the autumn check."""
    torch.set_num_threads(1)
    folder = more_history.OUT
    weights = torch.load(folder / "weights.pt", weights_only=True)
    notes = json.loads((folder / "fits.json").read_text())
    saved = pd.read_parquet(folder / "forecasts.parquet")
    for block in ("D1", "D2", "A", "B", "autumn"):
        for name in more_history.NETS:
            q = [more_history.predict_again(x, labels, weights, notes, f"{block}/{name}/{seed}") for seed in c.SEEDS]
            rows = saved[saved.block.eq(block) & saved.model.eq(name)]
            np.testing.assert_allclose(np.mean(q, axis=0), rows[Q], rtol=1e-5, atol=1e-3)
    decision = json.loads((folder / "decision.json").read_text())
    require(more_history.choose(saved)[1] == decision["chosen_on_winters"], "Wrong choice")
    later = more_history.autumn(saved).set_index("model").wis
    require(abs(later["C3"] - decision["current_autumn_score"]) < 1e-3 and later[decision["chosen_on_winters"]] > later["C3"], "Wrong autumn result")
    print("Matched", len(weights), "extra winter fits. Chosen on winters:", decision["chosen_on_winters"], "| kept after autumn:", decision["current"])


def groups():
    """Score every entry again with the width and distance formula and compare the positions."""
    rows, y = teams.own_forecasts()
    entries = pd.read_parquet(ROOT / "teams/forecasts.parquet").rename(columns={"entry": "name"})
    everything = pd.concat([entries, rows.assign(name="own:" + rows.model)[[*entries.columns]]], ignore_index=True)
    everything[Q] = everything[Q].astype(float)
    d = everything.merge(y, on=KEY, validate="many_to_one")
    d["score"] = interval_score(d)
    d = d.merge(d.loc[d.name.eq(teams.BASELINE), [*KEY, "score"]].rename(columns={"score": "base"}), on=KEY)
    saved = pd.read_csv(ROOT / "teams/ranking.csv")
    for period, (start, end) in teams.PERIODS.items():
        g = d[d.origin.between(start, end)].groupby("name")
        ratio = (g.score.sum() / g.base.sum())[g.size() >= teams.SHARE * g.size()[teams.BASELINE]]
        table = saved[saved.period.eq(period) & saved.lead.eq(0)].set_index("name")
        require(set(ratio.index) == set(table.index), "Different entries")
        np.testing.assert_allclose(ratio.loc[table.index], table.relative, atol=1e-5)
        other = ratio[~ratio.index.str.startswith(("own:", teams.CDC))]
        require(all((other > ratio[n]).sum() == table.ahead_of[n] for n in ("own:C3", "own:" + teams.FIRST[period])), "Different positions")
        print(period, len(other), "entries, scores and positions agree")


def replay_hashes(panel, frame):
    """Check native fingerprints, then reproduce the release's integer-count logs.

    NumPy's log1p can differ by one bit across CPU implementations. The release
    used values matching log(count + 1). Only the digest uses this representation.
    """
    result = frame.copy()
    for origin, group in frame.groupby("origin"):
        dates = pd.date_range(end=group.anchor.iloc[0], periods=4, freq="7D")
        raw = c.counts_on(panel.snapshot(origin), panel.weeks, dates)
        shared = c.digest_of([panel.locations, hashlib.sha256(raw.tobytes()).hexdigest()])

        def fingerprints(values):
            return [
                c.digest_of([shared, tag, origin, h, EXTRA, row])
                for tag, h, row in zip(group.input_hash, group.horizon, values.tolist())
            ]

        logs = group[c.LAGS].to_numpy()
        require(fingerprints(logs) == group.v2_hash.tolist(), "Invalid replay fingerprint")
        counts = np.rint(np.expm1(logs))
        canonical = np.log(counts + 1.0)
        np.testing.assert_array_max_ulp(logs, canonical, maxulp=1)
        result.loc[group.index, "v2_hash"] = fingerprints(canonical)
    return result


def verify():
    import shutil

    manifest(NEW)
    settings = json.loads((NEW / "settings.json").read_text())
    require(
        settings["train"] == 12272 and pd.Timestamp(settings["last_label"]) < CUT,
        "Training cutoff",
    )
    require(len(settings["recipes"]) == 30, "Incomplete model list")
    rescore(NEW)
    panel, x, labels = prepare()
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        shutil.copytree(NEW / "fits", tmp / "fits")
        shutil.copyfile(NEW / "settings.json", tmp / "settings.json")
        project(tmp, panel, replay_hashes(panel, x), labels)
        evaluate_later(tmp)
        for file in ["outcomes.parquet", "forecasts.parquet"]:
            pd.testing.assert_frame_equal(
                pd.read_parquet(tmp / file),
                pd.read_parquet(NEW / file),
                rtol=1e-5,
                atol=1e-3,
            )
        for file in [
            "summary.csv",
            "by_horizon.csv",
            "mature_dates.csv",
            "complete_dates.csv",
            "latest_dates.csv",
        ]:
            pd.testing.assert_frame_equal(
                pd.read_csv(tmp / file), pd.read_csv(NEW / file), rtol=1e-5, atol=1e-3
            )
    print("Matched 30 autumn fits and 22,464 forecast rows")
    import paired, phase
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        regenerated = phase.run(tmp, (panel, x, labels))
        pd.testing.assert_frame_equal(regenerated, pd.read_parquet(phase.OUTPUT / "forecasts.parquet"), atol=1e-6, rtol=1e-6)
        paired.build(tmp)
        for table in phase.OUTPUT.glob("*.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(tmp / table.name), pd.read_csv(table), atol=1e-6, rtol=1e-6)
        require(json.loads((tmp / "settings.json").read_text()) == json.loads((phase.OUTPUT / "settings.json").read_text()), "Forest settings changed")
        print("Refitted ten forests and verified all paired tables")
    import stability
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        stability.evaluate(tmp)
        for file in ["summary.csv","by_place.csv","by_issue.csv","omissions.csv"]:
            pd.testing.assert_frame_equal(pd.read_csv(tmp/file), pd.read_csv(stability.OUT/file))
    print("Matched all date omissions and location scores")
    more_history.restore([*more_history.BLOCKS, "autumn"], more_history.OUT, panel, x, labels)
    print("Refitted the five extended XGBoost models and checked both mixtures")
    extra_winter(x, labels)
    groups()
    require(
        json.loads(json.dumps(page_data.build(None))) == json.loads(page_data.TARGET.read_text(encoding="utf8")),
        "The page data is out of date. Run page_data.py",
    )
    print("Page data rebuilt exactly")


if __name__ == "__main__":
    verify()
