"""Estimate a distribution of future growth from comparable past weeks."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesRegressor

from flstudy.data import c, KEY, Q, prepare, BLOCKS
from more_history import earlier_rows, period, CUT
from flstudy.verify import require
from teams import own_forecasts

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "phase"
OFFSET = 5.0
PARAMS = dict(
    n_estimators=160, min_samples_leaf=18, max_features=0.8, random_state=17, n_jobs=1
)
VARIANTS = ("forest", "forest_history", "half_mix")


def describe(rows):
    """Each set of peer signals uses one Wednesday and one horizon only."""
    if set(rows).intersection({"y", "label_vintage", "latest"}):
        raise ValueError("Remove outcomes before building predictors")
    if rows.duplicated(KEY).any():
        raise ValueError("Duplicate input")
    counts = np.expm1(rows[c.LAGS].to_numpy(dtype=float))
    z = np.log(counts + OFFSET)
    d = pd.DataFrame(index=rows.index)
    d["horizon"] = rows.horizon
    d["size"] = z[:, -1]
    d["gaps"] = rows[c.FLAGS].sum(axis=1)
    for k in (1, 2, 4, 8):
        d[f"growth{k}"] = z[:, -1] - z[:, -1 - k]
    d["acceleration"] = 2 * d.growth1 - d.growth2
    d["below_high"] = z[:, -1] - z.max(axis=1)
    d["above_low"] = z[:, -1] - z.min(axis=1)
    d["volatility"] = np.diff(z, axis=1).std(axis=1)
    groups = [rows.origin, rows.horizon]
    pooled = pd.DataFrame(counts, index=rows.index).groupby(groups).transform("sum")
    g = np.log(pooled.to_numpy() + OFFSET)
    for k in (1, 2, 4):
        d[f"pooled{k}"] = g[:, -1] - g[:, -1 - k]
    d["pooled_accel"] = 2 * d.pooled1 - d.pooled2
    d["falling"] = (d.growth1 < 0).groupby(groups).transform("mean")
    d["relative"] = d.growth1 - d.pooled1
    if not np.isfinite(d.to_numpy()).all():
        raise ValueError("Invalid model inputs")
    return d


def leaf_matrix(nodes, offsets, width):
    """One nonzero per tree. The offsets keep leaf IDs unique across trees."""
    n, trees = nodes.shape
    return csr_matrix(
        (np.ones(n * trees), (nodes + offsets).ravel(), np.arange(n + 1) * trees),
        shape=(n, width),
    )


def distribution(model, train, future, growth):
    """Give each tree the same vote, split evenly among observations in its leaf."""
    order = np.argsort(growth, kind="stable")
    values = growth[order]
    endpoints = np.cumsum([est.tree_.node_count for est in model.estimators_])
    offsets = np.r_[0, endpoints[:-1]]
    width = endpoints[-1]
    hist = leaf_matrix(model.apply(train)[order], offsets, width)
    count = np.asarray(hist.sum(axis=0)).ravel()
    scale = 1 / (len(endpoints) * np.maximum(1, count))
    hist = hist.T.multiply(scale[:, None]).tocsr()
    nodes = model.apply(future)
    result = []
    # Bound the dense working array on machines with limited memory.
    for i in range(0, len(nodes), 96):
        query = leaf_matrix(nodes[i : i + 96], offsets, width)
        cdf = (query @ hist).toarray()
        np.cumsum(cdf, axis=1, out=cdf)
        np.testing.assert_allclose(cdf[:, -1], 1, atol=1e-9)
        result.extend(values[np.searchsorted(row, c.QUANTILES)] for row in cdf)
    return np.asarray(result)


def predict(train, outcomes, future, params=None):
    past = describe(train)
    now = describe(future)
    growth = np.log((outcomes + OFFSET) / (train.anchor_count.to_numpy() + OFFSET))
    forest = ExtraTreesRegressor(**(PARAMS if params is None else params))
    forest.fit(past, growth)
    q = distribution(forest, past, now, growth)
    return np.maximum(
        0, np.exp(q) * (future.anchor_count.to_numpy()[:, None] + OFFSET) - OFFSET
    )


def run(out=OUTPUT, prepared=None):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    panel, x, labels = prepare() if prepared is None else prepared
    history, answers = earlier_rows(panel)
    saved, _ = own_forecasts()
    ref = saved[saved.model.eq("C3")][KEY + Q]
    parts, audit = [], []
    for block in [*BLOCKS, "autumn"]:
        cut = pd.Timestamp(CUT if block == "autumn" else BLOCKS[block][0])
        train, y, test = period(x, labels, block)
        seen = labels.loc[c.may_fit(x, labels, cut)]
        require(
            train[KEY].equals(seen[KEY].reset_index(drop=True)), "Training alignment"
        )
        np.testing.assert_array_equal(y, seen.y)
        newest = max(seen.label_vintage.max(), answers.label_vintage.max())
        require(newest < cut <= test.origin.min(), "Future outcome at fit time")
        require(
            not set(history.origin).intersection(train.origin),
            "Repeated historical rows",
        )
        pred = {"forest": predict(train, y, test)}
        extended = pd.concat([history, train], ignore_index=True)
        pred["forest_history"] = predict(extended, np.r_[answers.y.to_numpy(), y], test)
        c3 = (
            test[KEY]
            .merge(ref, how="left", on=KEY, validate="one_to_one")[Q]
            .to_numpy()
        )
        pred["half_mix"] = (pred["forest_history"] + c3) / 2
        for name, values in pred.items():
            require(
                np.isfinite(values).all() and (np.diff(values, axis=1) >= 0).all(),
                "Invalid quantiles",
            )
            part = test[KEY].copy()
            part[Q] = values
            parts.append(part.assign(model=name, block=block))
        audit.append(
            dict(
                block=block,
                fit_before=cut.date(),
                latest_label=newest.date(),
                train=len(train),
                extra=len(history),
                requests=len(test),
            )
        )
        print(block, len(test), "requests per method", flush=True)
    result = pd.concat(parts, ignore_index=True)
    result.to_parquet(out / "forecasts.parquet", index=False, compression="zstd")
    pd.DataFrame(audit).to_csv(out / "training.csv", index=False)
    c.write_json(
        out / "settings.json",
        dict(offset=OFFSET, trees=PARAMS, quantiles=list(c.QUANTILES)),
    )
    return result


if __name__ == "__main__":
    run()
