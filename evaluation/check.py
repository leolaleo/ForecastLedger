"""Recompute v1 scores from saved quantiles without importing the training code."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["origin", "location", "horizon"]
Q = ["q025", "q250", "q500", "q750", "q975"]


def scores(model):
    rows = model.sort_values(KEY).set_index(KEY, verify_integrity=True).copy()
    assert len(rows) == 4056 and rows.y.notna().all()
    q = rows[Q].to_numpy()
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    delta = rows.y.to_numpy()[:, None] - q
    levels = np.array([.025, .25, .5, .75, .975])
    rows["WIS"] = 2 * np.maximum(levels * delta, (levels - 1) * delta).mean(axis=1)
    rows["MAE"] = abs(rows.y - rows.q500)
    rows["cover_95"] = rows.y.between(rows.q025, rows.q975)
    return rows


def main():
    data = pd.read_parquet(ROOT / "replay.parquet")
    expected = pd.read_csv(ROOT / "overall.csv", index_col="model")
    methods = {}
    for name in expected.index:
        rows = scores(data[data.model == name])
        methods[name] = rows
        for metric in ["WIS", "MAE", "cover_95"]:
            np.testing.assert_allclose(rows[metric].mean(), expected.loc[name, metric], atol=1e-9)
        print(name, rows[["WIS", "MAE", "cover_95"]].mean().to_dict())

    g, p = methods["gru"], methods["persistence"]
    pd.testing.assert_frame_equal(g[["target_end", "y"]], p[["target_end", "y"]])
    by_date = g.MAE.groupby(level="origin").sum().nlargest(5)
    print("Five largest dates", by_date, "Share", by_date.sum() / g.MAE.sum())
    gap = (g.WIS - p.WIS).groupby(level="origin").mean().nlargest(5)
    total = g.MAE.groupby(level="origin").sum()
    print("Five largest WIS deficits", gap, "Share", total.loc[gap.index].sum() / total.sum())
    print("GRU closer", (g.MAE < p.MAE).mean())
    print("Misses of at least 1000 and 2000", (g.MAE >= 1000).sum(), (g.MAE >= 2000).sum())
    print("Dates with lower GRU WIS", (g.WIS.groupby(level=0).mean() < p.WIS.groupby(level=0).mean()).sum())
    jan = g.assign(baseline=p.q500, closer=p.MAE < g.MAE).loc["2026-01-07"]
    print(jan.groupby("target_end")[["q500", "y", "baseline", "closer"]].sum())
    print(g.groupby("block").MAE.mean(), p.groupby("block").MAE.mean())


if __name__ == "__main__":
    main()
