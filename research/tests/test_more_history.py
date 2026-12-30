import io
import json

import numpy as np
import pandas as pd
import pytest
import torch

import more_history as mh
from flstudy.data import BLOCKS, KEY, Q, c, prepare


@pytest.fixture(scope="module")
def data():
    return prepare()


@pytest.fixture(scope="module")
def older(data):
    return mh.earlier_rows(data[0])


def test_older_inputs_stop_at_their_own_week(data):
    panel = data[0]
    old = mh.earlier_panel(panel)
    for i, last in enumerate(old.calendar.anchor):
        assert not np.isfinite(old.values[i][panel.weeks > last]).any()
    day = pd.Timestamp("2022-11-30")
    changed = mh.earlier_panel(panel)
    row = changed.row(day)
    changed.values[row][panel.weeks > day] = 1e6            # a later week must not matter
    with pytest.raises(ValueError):
        c.features_for_origin(changed, day)
    before = c.features_for_origin(old, day)
    edited = panel.values.copy()
    edited[0][panel.weeks > pd.Timestamp("2022-11-26")] *= 3
    after = c.features_for_origin(mh.earlier_panel(c.Panel(panel.calendar, panel.weeks, panel.locations, panel.names, edited)), day)
    pd.testing.assert_frame_equal(before, after)


def test_older_answers_were_public_and_settled(data, older):
    first = data[0].calendar.origin.iloc[0]
    x, y = older
    assert len(x) == 10452 and x[KEY].equals(y[KEY])
    assert x.origin.min() == pd.Timestamp("2022-05-04") and (y.target_end + 28 * c.DAY).max() <= first
    assert y.label_vintage.eq(first).all() and all(first < pd.Timestamp(start) for start, _ in BLOCKS.values())
    assert not set(x.origin) & set(data[1].origin)
    december = y[y.target_end.eq("2022-12-03")].drop_duplicates("location").y.sum()
    assert december > 20000                                 # the early peak that no model had seen


def test_saved_weights_repeat_the_forecasts(data):
    weights = torch.load(io.BytesIO((mh.OUT / "weights.pt").read_bytes()), weights_only=True)
    notes = json.loads((mh.OUT / "fits.json").read_text())
    saved = pd.read_parquet(mh.OUT / "forecasts.parquet")
    assert len(weights) == 45 and set(weights) == set(notes)
    for block, name in (("A", "H0"), ("autumn", "H3")):
        q = np.mean([mh.predict_again(*data[1:], weights, notes, f"{block}/{name}/{seed}") for seed in c.SEEDS], axis=0)
        rows = saved[saved.block.eq(block) & saved.model.eq(name)]
        np.testing.assert_allclose(q, rows[Q], rtol=1e-5, atol=1e-3)


def test_choice_uses_winters_only():
    new = pd.read_parquet(mh.OUT / "forecasts.parquet")
    rank, winner, _ = mh.choose(new)
    spoiled = new.copy()
    spoiled.loc[spoiled.block.eq("autumn"), Q] = 1e6
    assert mh.choose(spoiled)[1] == winner == "G3"
    old = pd.read_csv(mh.ROOT / "results/selection.csv").set_index("model").wis
    np.testing.assert_allclose(rank.set_index("model").wis.loc[old.index], old, atol=1e-8)
    decision = json.loads((mh.OUT / "decision.json").read_text())
    assert decision["chosen_on_winters"] == winner and decision["outcome"] == "keep C3"
    assert decision["chosen_autumn_score"] > decision["current_autumn_score"]
