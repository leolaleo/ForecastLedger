"""All forecasts here use a disposable ledger and a simulated clock."""

from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from forecastledger import core, weekly, shadow, rehearsal
from forecastledger.records import Records

ROOT = Path(__file__).resolve().parents[1]
DAY = "2026-12-30"


@pytest.fixture(scope="module")
def archive():
    release = weekly.read_archive(ROOT / "research/inputs/time-series.parquet")
    last = release.loc[release.as_of.eq(release.as_of.max())].copy()
    # Create future releases only inside this fixture to exercise settlement and retries.
    frames = [last]
    for n in range(1, 9):
        copy = last.copy()
        copy["as_of"] += pd.Timedelta(weeks=n)
        copy["target_end_date"] += pd.Timedelta(weeks=n)
        frames.append(copy)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def folder(tmp_path):
    for part in ("shadow", "models", "sql"):
        shutil.copytree(ROOT / part, tmp_path / part)
    return tmp_path


def test_cutoff_and_frozen_parity(archive, folder):
    assert shadow.active(folder, "2026-12-23") is None
    digest = shadow.active(folder, DAY)
    view = core.build_panel(archive)
    rows = core.features_for_origin(view, "2026-12-23")
    now = shadow.table(folder, rows, digest)
    ref = pd.read_csv(
        ROOT / "research/results/rehearsal/2026-12-23/preview.csv",
        dtype={"location": str},
    )
    np.testing.assert_allclose(now[core.QCOLS], ref[core.QCOLS], rtol=1e-5, atol=0.001)
    with pytest.raises(ValueError):
        shadow.table(folder, rows.assign(origin=pd.Timestamp("2026-12-16")), digest)


def test_double_run_and_replay(folder, archive):
    a = rehearsal.one_week(folder, archive, DAY)
    assert a["status"] == "issued" and a["study_rows"] == 156
    records = Records(folder)
    before = records.lines()
    b = rehearsal.one_week(folder, archive, DAY)
    assert b["status"] == "already issued" and before == records.lines()
    receipt = records.receipts()[0]
    assert receipt["study_manifest"] == shadow.active(folder, DAY)
    df = records.table(folder / "records/forecasts" / (DAY + ".csv"))
    candidate = df[df.arm.eq("shadow")]
    assert len(candidate) == 156 and not candidate.is_champion.astype(int).any()
    assert len(df[df.is_champion.astype(int) == 1]) == 156
    assert candidate.issued_at.nunique() == 1 and df.issued_at.nunique() == 1
    assert set(candidate.model_version) == {receipt["study_manifest"][:12]}
    report, problems = weekly.verify(folder)
    assert not problems and all(report.values())
    (folder / "shadow/active.json").unlink()
    with pytest.raises(weekly.Blocked, match="already fixed"):
        rehearsal.one_week(folder, archive, DAY)
    assert records.lines() == before
    report, problems = weekly.verify(folder)
    assert not problems and all(report.values())


def test_bad_shadow_never_issues(folder, archive):
    seed = next((folder / "shadow").glob("*/17/weights.pt"))
    seed.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="bundle changed"):
        rehearsal.one_week(folder, archive, DAY)
    assert not Records(folder).receipts()
    assert weekly.verify(folder)[1]


def test_cannot_backfill(folder, archive):
    cfg = folder / "shadow/active.json"
    active = cfg.read_bytes()
    cfg.unlink()
    assert rehearsal.one_week(folder, archive, DAY)["status"] == "issued"
    cfg.write_bytes(active)
    with pytest.raises(weekly.Blocked, match="already fixed"):
        rehearsal.one_week(folder, archive, DAY)
    assert "study_manifest" not in Records(folder).receipts()[0]


def test_maturing_outcomes(folder, archive):
    rehearsal.one_week(folder, archive, DAY)
    rehearsal.one_week(folder, archive, "2027-02-17")
    records = Records(folder)
    store = records.open_store()
    from forecastledger.page import page_data

    ui = page_data(folder, records, store)
    assert len(ui["newest"]["study"]) == 52
    assert [row[0] for row in ui["paired"]] == [
        "Approved",
        "Recent history",
        "No change",
    ]
    assert len(set(row[3] for row in ui["paired"])) == 1
    view = core.read_ledger(store)
    store.close()
    day = view[view.origin.eq(DAY)]
    a = day[day.arm.eq("shadow")].sort_values(["location", "horizon"])
    b = day[day.is_champion.eq(1)].sort_values(["location", "horizon"])
    assert len(a) == len(b) == 156
    assert a.status.eq("scored").sum() > 0
    pd.testing.assert_frame_equal(
        a[["y", "status"]].reset_index(drop=True),
        b[["y", "status"]].reset_index(drop=True),
    )
    report, problems = weekly.verify(folder)
    assert not problems and all(report.values())
