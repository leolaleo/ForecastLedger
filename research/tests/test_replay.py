import numpy as np
import pandas as pd
import pytest
import torch

from flstudy.data import (
    c,
    INPUTS,
    BLOCKS,
    KEY,
    Q,
    audit,
    features,
    signals,
    prepare,
    split,
)
from flstudy.fit import arrays, settings, count_quantiles
from flstudy.compare import blend, check, correction
from flstudy.verify import check_v1, manifest
from flstudy.freeze import record
from copy import deepcopy


@pytest.fixture(scope="module")
def data():
    return prepare()


def test_reference():
    assert len(check_v1(INPUTS)) == 28392


def test_calendar_and_labels(data):
    p, x, y = data
    assert len(p.locations) == 52 and "US" not in p.locations
    assert audit(x, y).train.tolist() == [3900, 4264, 7904, 8684]
    assert (x.target_end - x.origin).dt.days.eq(3 + 7 * x.horizon).all()
    cutoff = y.label_vintage.dropna().iloc[0]
    assert not c.may_fit(x, y, cutoff)[y.label_vintage.eq(cutoff)].any()


def test_future_changes_nothing(data):
    p, _, _ = data
    day = pd.Timestamp("2026-01-07")
    trimmed = p.through(day)
    pd.testing.assert_frame_equal(features(p, day), features(trimmed, day))


def test_neighbor_fingerprint(data):
    p, _, _ = data
    day = pd.Timestamp("2026-01-07")
    panel = deepcopy(p.through(day))
    before = features(panel, day)
    i = panel.weeks.get_loc(day - 4 * c.DAY)
    neighbor = panel.values[-1, i - 1, 0]
    panel.values[-1, i, 0] = 0 if panel.values[-1, i, 0] >= neighbor else neighbor + 1
    after = features(panel, day)
    assert before.decline_share.iloc[1] != after.decline_share.iloc[1]
    assert before.v2_hash.iloc[1] != after.v2_hash.iloc[1]
    assert before.decline_share.iloc[0] == after.decline_share.iloc[0]


def test_flat_zero_and_missing():
    values = np.zeros((4, 52))
    f = signals(values)
    assert (f.decline_share == 0).all() and (f.off_high == 0).all()
    values[-1, :12] = np.nan
    s = signals(values)
    assert s.neighbors.iloc[-1] == 39 and np.isnan(s.decline_share.iloc[-1])
    assert s.neighbors.iloc[0] == 40 and s.decline_share.iloc[0] == 0
    assert np.isnan(s.acceleration.iloc[0])
    values = np.array([[2, 3, 5, 4]] * 52).T
    z = signals(values)
    assert z.decline_share.eq(1).all() and z.decline_change.eq(1).all()
    assert z.acceleration.iloc[0] == pytest.approx(
        np.log(5) - 2 * np.log(6) + np.log(4)
    )


@pytest.mark.parametrize("day", ["2024-12-18", "2026-01-14"])
def test_release_by_hand(data, day):
    p, _, _ = data
    date = pd.Timestamp(day)
    view = p.snapshot(date)
    raw = view[
        p.weeks.get_loc(date - 4 * c.DAY) - 3 : p.weeks.get_loc(date - 4 * c.DAY) + 1
    ]
    a = features(p, date).iloc[0]
    changes = np.diff(np.log1p(raw[:, 0]))
    assert a.acceleration == pytest.approx(changes[-1] - changes[-2])
    assert a.off_high == pytest.approx(np.log1p(raw[-1, 0]) - np.log1p(raw[:, 0].max()))
    observed = [r for r in raw.T[1:] if np.isfinite(r[-2:]).all()]
    assert a.decline_share == pytest.approx(
        sum(r[-1] < r[-2] for r in observed) / len(observed)
    )


def test_masks_and_order(data):
    _, x, y = data
    tr, _, z, _ = split(x, y, "A")
    for v in ("C0", "C1", "C2", "C3", "T1", "T2", "T3", "L1", "L2"):
        t = settings(tr, v)
        a = arrays(z, t)
        if v in ("C3", "T3"):
            assert np.count_nonzero(a["context"][:, 3:7]) == 0
        b = arrays(z.iloc[::-1], t)
        np.testing.assert_array_equal(a["context"], b["context"][::-1])
        with pytest.raises(ValueError):
            arrays(z.assign(y=10), t)


def test_count_gradient():
    z = torch.tensor([[-0.5, -0.2, 0.0, 0.2, 0.5]], requires_grad=True)
    q = count_quantiles(z, torch.tensor([100.0]))
    loss = c.pinball_loss(q, torch.tensor([90.0]))
    loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_calibration_excludes_cutoff(data):
    _, x, y = data
    earlier = y[y.origin.between(*BLOCKS["D1"])].copy()
    earlier[Q] = np.ones((len(earlier), 5))
    assert all(
        not cfg["active"]
        for cfg in correction(earlier, y, pd.Timestamp("2025-02-05")).values()
    )
    edge = earlier.label_vintage.min()
    assert sum(z["rows"] for z in correction(earlier, y, edge).values()) == 0


def test_blend():
    x = pd.DataFrame(
        {"anchor_count": [10] * 4, "decline_share": [0.6, 0.59, np.nan, 0.8]}
    )
    base = np.array([[5, 7, 10, 12, 15]] * 4)
    raw = base * 2
    raw[-1] = 0
    result, mask = blend(x, raw, base)
    assert mask.tolist() == [True, False, False, False]
    assert result[0, 2] == 12.5
    assert np.all(np.diff(result, axis=1) >= 0)


@pytest.mark.parametrize("broken", ["crossed", "duplicate", "infinite", "negative"])
def test_quality_guard(broken):
    a = pd.read_parquet(INPUTS / "replay.parquet").iloc[:1].copy()
    if broken == "duplicate":
        a = pd.concat([a, a])
    else:
        a.loc[:, "q250"] = {"crossed": 1e8, "infinite": np.inf, "negative": -1}[broken]
    with pytest.raises(ValueError):
        check(a)


def test_atomic_rehearsal(tmp_path):
    path = tmp_path / "preview"
    with pytest.raises(TypeError):
        record(path, {"x": b"ok", "y": None})
    assert not path.exists()
    record(path, {"x": b"ok"})
    record(path, {"x": b"ok"})
    with pytest.raises(ValueError):
        record(path, {"x": b"changed"})
    assert (path / "x").read_bytes() == b"ok"


def test_changed_receipt(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"1")
    manifest(tmp_path, True)
    path.write_bytes(b"2")
    with pytest.raises(ValueError):
        manifest(tmp_path)


def test_cache_identity(tmp_path):
    from flstudy.fit import task

    c.write_json(tmp_path / "fit.json", {"fingerprint": "old"})
    with pytest.raises(ValueError, match="Stale"):
        task((tmp_path, "A", "C0", 17, {}, "changed", None, None, None))


def test_exact_thousand_after_log_inverse():
    from flstudy.compare import score

    ref = pd.read_parquet(INPUTS / "replay.parquet").iloc[:1]
    pred = ref[KEY + Q + ["anchor_count"]].copy()
    pred[Q] = np.nextafter(1000.0, 0.0)
    labels = ref[KEY].assign(y=0, label_status="observed")
    assert score(pred, labels).big.item()
    pred[Q] = 999.99
    assert not score(pred, labels).big.item()


def test_later_releases_cannot_change_prediction(data):
    from flstudy.fit import infer

    p, x, y = data
    day = pd.Timestamp("2026-01-14")
    other = deepcopy(p)
    other.values[p.calendar.origin.to_numpy() > day.to_datetime64()] = 99999
    before = features(p, day)
    after = features(other, day)
    tr, _, _, _ = split(x, y, "A")
    meta = {"transforms": settings(tr, "T2")}
    model = c.QuantileGRU(len(p.locations), 16).eval()
    pd.testing.assert_frame_equal(before, after)
    np.testing.assert_array_equal(infer(model, meta, before), infer(model, meta, after))


def test_outcomes_cannot_be_features(data):
    _, x, y = data
    tr, _, z, _ = split(x, y, "A")
    with pytest.raises(ValueError, match="Outcomes"):
        arrays(z.assign(y=0), settings(tr, "C0"))
