"""Checks against a slow forest calculation and explicit matched forecast rows."""

import numpy as np
import pandas as pd
import pytest
import paired
import phase
from flstudy.data import Q, KEY, c
from sklearn.ensemble import ExtraTreesRegressor


def test_same_release_features_only():
    rows = pd.DataFrame(
        {
            "origin": pd.to_datetime(["2026-01-07"] * 2 + ["2026-01-14"] * 2),
            "location": ["01", "02"] * 2,
            "horizon": [1] * 4,
        }
    )
    rows["target_end"] = rows.origin + pd.Timedelta(days=10)
    rows[c.LAGS] = np.log1p(np.arange(48).reshape(4, 12))
    rows[c.FLAGS] = 0
    before = phase.describe(rows)
    rows.loc[2:, c.LAGS] = 10
    pd.testing.assert_frame_equal(before.iloc[:2], phase.describe(rows).iloc[:2])
    with pytest.raises(ValueError):
        phase.describe(rows.assign(y=1))
    with pytest.raises(ValueError):
        phase.describe(pd.concat([rows, rows]))


def test_sparse_quantiles_match_tree_by_tree():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(131, 3))
    y = rng.normal(size=len(x))
    q = rng.normal(size=(8, 3))
    fit = ExtraTreesRegressor(n_estimators=11, min_samples_leaf=6, random_state=9).fit(
        x, y
    )
    actual = phase.distribution(fit, x, q, y)
    order = y.argsort()
    for i, nodes in enumerate(fit.apply(q)):
        hit = fit.apply(x) == nodes
        weights = (hit / hit.sum(axis=0)).mean(axis=1)
        assert weights.sum() == pytest.approx(1)
        for j, prob in enumerate(c.QUANTILES):
            value = y[order][np.searchsorted(weights[order].cumsum(), prob)]
            assert actual[i, j] == pytest.approx(value)


def test_no_reward_for_missing_an_expensive_forecast():
    df = pd.DataFrame(
        {
            "own": [100] + [1] * 9,
            "peer": [np.nan] + [2] * 9,
            "same": [100] + [1] * 9,
            "short": [np.nan] * 2 + [1] * 8,
        }
    )
    df.index.name = "origin"
    counts, detail = paired.paired_counts(df, "own", ["peer", "same", "short"])
    assert (counts["ahead"], counts["ties"], counts["entries"], counts["full"]) == (
        1,
        1,
        2,
        1,
    )
    assert detail.set_index("entry").loc["peer", "model_score"] == 1


def test_negative_counts_or_crossed_bounds_rejected():
    with pytest.raises(ValueError):
        paired.losses([[0, 1, 3, 2, 4]], [2])
    with pytest.raises(ValueError):
        paired.losses([[-1, 1, 2, 3, 4]], [2])


def test_fit_dates_and_average():
    report = pd.read_csv(phase.OUTPUT / "training.csv")
    assert len(report) == 5 and (report.latest_label < report.fit_before).all()
    actual = pd.read_parquet(phase.OUTPUT / "forecasts.parquet")
    base, y = paired.teams.own_forecasts()

    def quantiles(rows, model):
        return rows[rows.model == model].set_index(KEY)[Q].sort_index()

    mix = quantiles(actual, "half_mix")
    tree = quantiles(actual, "forest_history")
    net = quantiles(base, "C3").loc[mix.index]
    np.testing.assert_allclose(mix, (tree + net) / 2, atol=1e-5)
    assert (np.diff(mix.to_numpy(), axis=1) >= 0).all()
    assert mix.index.is_unique and len(mix) == report.requests.sum()


def test_autumn_comparison_from_raw_files():
    _, y = paired.teams.own_forecasts()
    rows = pd.read_parquet(phase.OUTPUT / "forecasts.parquet")
    entries = pd.read_parquet(paired.HERE / "teams/forecasts.parquet")
    start, end = paired.PERIODS["autumn_2026"]

    def error(frame):
        d = frame.merge(y, on=KEY, validate="one_to_one")
        d = d[d.origin.between(start, end)].set_index(KEY)
        loss = (d.q500 - d.y).abs() / 2
        for alpha, l, u in [(0.05, d.q025, d.q975), (0.5, d.q250, d.q750)]:
            loss += (
                (u - l) * alpha / 2 + (l - d.y).clip(lower=0) + (d.y - u).clip(lower=0)
            )
        return loss / 2.5

    own = error(rows[rows.model == "half_mix"])
    key = error(entries[entries.entry == paired.BASELINE]).index
    pairs = pd.read_csv(phase.OUTPUT / "pairs.csv").query(
        "period=='autumn_2026' and model=='half_mix' and scale=='wis' and lead==0"
    )
    assert len(pairs) > 0
    for row in pairs.itertuples():
        peer = error(entries[entries.entry == row.entry])
        shared = own.index.intersection(peer.index).intersection(key)
        assert row.pairs == len(shared)
        assert own.loc[shared].mean() == pytest.approx(row.model_score)
        assert peer.loc[shared].mean() == pytest.approx(row.entry_score)
