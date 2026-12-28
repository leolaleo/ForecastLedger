"""The weekly job on a few archived releases. Nothing here touches the network or the real record."""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from forecastledger import core, rehearsal, weekly
from forecastledger.records import Records

ROOT = Path(__file__).resolve().parents[1]
FIRST = "2026-02-04"


@pytest.fixture(scope="module")
def archive():
    return weekly.read_archive(ROOT / "tests" / "releases.parquet")


@pytest.fixture
def project(tmp_path):
    folder = rehearsal.prepare(ROOT, tmp_path / "project")
    core.point_to(folder / "models", rehearsal.newest_model_before(folder / "models", FIRST), "approved")
    return folder


def digest(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for part in ("records", "docs") for p in sorted((folder / part).rglob("*")) if p.is_file()}


def test_a_retry_changes_nothing(project, archive):
    assert rehearsal.one_week(project, archive, FIRST)["status"] == "issued"
    before = digest(project)
    assert rehearsal.one_week(project, archive, FIRST, hour=22)["status"] == "already issued"
    assert digest(project) == before


def test_answers_arrive_later_and_forecasts_stay(project, archive):
    rehearsal.one_week(project, archive, FIRST)
    first = {k: v for k, v in digest(project).items() if FIRST in k}
    seen = {}
    for release in [d for d in sorted(archive.as_of.unique()) if d > pd.Timestamp(FIRST)]:
        seen[f"{release:%Y-%m-%d}"] = rehearsal.one_week(project, archive, release)["new outcomes"]
    assert [day for day, n in seen.items() if n][0] == "2026-03-18" and set(seen.values()) == {0, 52}
    assert {k: v for k, v in digest(project).items() if FIRST in k} == first
    view = core.read_ledger(Records(project).open_store(), f"origin = '{FIRST}' AND is_champion = 1")
    assert view.status.eq("scored").all() and len(view) == 156


def test_too_late_is_recorded_as_missed(project, archive):
    rehearsal.one_week(project, archive, FIRST)
    late = rehearsal.one_week(project, archive, "2026-02-11", hour=30)          # 01:00 in New York on Thursday
    assert late["status"] == "preview" and not (project / "records" / "forecasts" / "2026-02-11.csv").exists()
    assert [line["event"] for line in Records(project).log()] == ["issued", "missed"]


def test_another_model_cannot_replace_an_issued_forecast(project, archive):
    rehearsal.one_week(project, archive, FIRST)
    kept = (project / "records" / "forecasts" / f"{FIRST}.csv").read_bytes()
    earlier = rehearsal.newest_model_before(project / "models", "2025-12-31")
    core.point_to(project / "models", earlier, "approved")
    for _ in range(2):
        assert rehearsal.one_week(project, archive, FIRST, hour=22)["status"] == "rejected"
    assert (project / "records" / "forecasts" / f"{FIRST}.csv").read_bytes() == kept
    assert len(list((project / "records" / "rejected").glob("*.csv"))) == 1
    store = Records(project).open_store()
    assert store.execute("SELECT COUNT(*) FROM rejected").fetchone()[0] == 156
    assert store.execute("SELECT SUM(forecasts) FROM status_counts WHERE status = 'rejected'").fetchone()[0] == 156
    assert core.roll_back(project / "models") != earlier
    assert rehearsal.one_week(project, archive, FIRST, hour=22)["status"] == "already issued"


def test_an_edited_record_stops_the_job(project, archive):
    rehearsal.one_week(project, archive, FIRST)
    path = project / "records" / "forecasts" / f"{FIRST}.csv"
    path.write_text(path.read_text().replace(",gru,", ",gru,", 1).replace("0.", "1.", 1))
    assert Records(project).problems()
    with pytest.raises(weekly.Blocked, match="record was changed"):
        rehearsal.one_week(project, archive, "2026-02-11")


def test_a_missing_jurisdiction_blocks_issuing(project, archive):
    with pytest.raises(weekly.Blocked, match="forecast keys missing"):
        rehearsal.one_week(project, archive.loc[archive.location.ne("48")], FIRST)
    assert not Records(project).receipts()


def test_a_missing_seed_blocks_issuing(project, archive):
    version = json.loads((project / "models" / "approved.json").read_text())["current"]
    (project / "models" / version / "gru_seed_17.pt").unlink()
    with pytest.raises(ValueError, match="gru_seed_17.pt"):
        rehearsal.one_week(project, archive, FIRST)
    assert not Records(project).receipts()


def test_a_stale_archive_issues_nothing(project, archive):
    old = archive.loc[archive.as_of.le(FIRST)]
    rehearsal.one_week(project, old, FIRST)
    before = digest(project)
    assert rehearsal.one_week(project, old, "2026-02-11")["status"] == "on record"
    assert digest(project) == before


def test_issued_forecasts_repeat_from_their_stored_inputs(project, archive):
    rehearsal.one_week(project, archive, FIRST)
    results, problems = weekly.verify(project)
    assert all(results.values()) and not problems and len(results) == 2


def test_the_real_record_is_intact():
    results, problems = weekly.verify(ROOT)
    assert all(results.values()), problems
