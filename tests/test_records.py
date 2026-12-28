"""What happens to the record when files change, a run breaks, or a Wednesday passes without a forecast."""
import hashlib
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from forecastledger import core, rehearsal, weekly
from forecastledger.export import core_matches
from forecastledger.records import RecordChanged, Records

ROOT = Path(__file__).resolve().parents[1]
FIRST, SETTLES = "2026-02-04", "2026-03-18"


@pytest.fixture(scope="module")
def archive():
    return weekly.read_archive(ROOT / "tests" / "releases.parquet")


@pytest.fixture(scope="module")
def settled(archive, tmp_path_factory):
    folder = rehearsal.prepare(ROOT, tmp_path_factory.mktemp("settled") / "project")
    core.point_to(folder / "models", rehearsal.newest_model_before(folder / "models", FIRST), "approved")
    for release in (FIRST, SETTLES):
        rehearsal.one_week(folder, archive, release)
    return folder


@pytest.fixture
def project(settled, tmp_path):
    """One issued date, a second one, and the first 52 answers."""
    return Path(shutil.copytree(settled, tmp_path / "project"))


@pytest.fixture
def empty(tmp_path):
    folder = rehearsal.prepare(ROOT, tmp_path / "project")
    core.point_to(folder / "models", rehearsal.newest_model_before(folder / "models", FIRST), "approved")
    return folder


def digest(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for part in ("records", "docs", "models") for p in sorted((folder / part).rglob("*")) if p.is_file()}


def answers(project):
    return project / "records" / "outcomes" / f"{SETTLES}-1.csv"


def test_a_clean_record_passes(project):
    results, problems = weekly.verify(project)
    assert all(results.values()) and not problems


@pytest.mark.parametrize("name", ["outcomes/{s}-1.csv", "outcomes/{s}-1.receipt.json", "inputs/{f}.csv", "forecasts/{f}.csv", "forecasts/{f}.receipt.json"])
@pytest.mark.parametrize("change", ["edit", "delete"])
def test_every_file_is_watched(project, name, change):
    path = project / "records" / name.format(f=FIRST, s=SETTLES)
    path.write_text(path.read_text().replace("1", "2", 1)) if change == "edit" else path.unlink()
    results, problems = weekly.verify(project)
    assert problems and not all(results.values())
    with pytest.raises(RecordChanged):
        Records(project).open_store()


def test_an_unlisted_file_is_refused(project):
    shutil.copy(answers(project), answers(project).with_name(f"{SETTLES}-2.csv"))
    assert any("not in the log" in p for p in Records(project).problems())


def test_a_dropped_or_edited_log_line_breaks_the_chain(project):
    log = project / "records" / "log.jsonl"
    lines = log.read_text().splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["issued", "settled", "issued", "missed", "missed", "missed", "missed", "missed"]
    log.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
    assert any("does not follow" in p for p in Records(project).problems())
    log.write_text("\n".join([lines[0].replace("issued", "Issued")] + lines[1:]) + "\n")
    assert any("does not follow" in p for p in Records(project).problems())


def test_answers_that_are_due_cannot_be_left_out(project):
    """Even with a consistent log, an issued date implies the answers that were due by then."""
    records = Records(project)
    keep = [line for line in records.log() if line["event"] != "settled"]
    for path in (project / "records" / "outcomes").glob(f"{SETTLES}*"):
        path.unlink()
    previous, lines = "start", []
    for entry in keep:
        lines.append(json.dumps({**entry, "previous": previous}))
        previous = hashlib.sha256(lines[-1].encode()).hexdigest()
    records.log_file.write_text("\n".join(lines) + "\n")
    assert records.problems() == [f"52 outcomes were due by {SETTLES} and are not on record, such as ('01', '2026-02-14')"]


def test_git_history_catches_a_rewritten_record(project):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    git = lambda *a: subprocess.run(["git", "-C", str(project), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], check=True, capture_output=True)
    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "saved")
    records = Records(project)
    records.note("missed", "2030-01-02", reasons=["an ordinary new line"])
    assert records.history_problems() == []
    # someone removes the newest events and their files, and leaves a consistent older record
    lines = records.lines()
    records.log_file.write_text(lines[0] + "\n")
    for path in [*(project / "records" / "outcomes").glob("*-1.*"), *(project / "records").glob(f"*/{SETTLES}*")]:
        path.unlink(missing_ok=True)
    assert records.problems() == [] and len(records.history_problems()) == 6


def test_a_run_that_breaks_leaves_no_trace(empty, archive, monkeypatch):
    before = digest(empty)

    def broken(*args):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(weekly, "write_page", broken)
        with pytest.raises(OSError):
            rehearsal.one_week(empty, archive, FIRST)
    assert digest(empty) == before
    assert rehearsal.one_week(empty, archive, FIRST, hour=22)["status"] == "issued"


def test_each_missed_wednesday_has_a_reason(empty, archive):
    rehearsal.one_week(empty, archive, FIRST)
    without = archive.loc[archive.as_of.ne("2026-02-11")]
    result = rehearsal.one_week(empty, without, "2026-02-25")
    assert list(result["missed"]) == ["2026-02-11", "2026-02-18"]
    assert "no release" in result["missed"]["2026-02-11"] and "release was there" in result["missed"]["2026-02-18"]
    assert rehearsal.one_week(empty, without, "2026-02-25", hour=22)["missed"] == {}


def test_a_new_project_is_not_blamed_for_older_weeks(empty, archive):
    result = rehearsal.one_week(empty, archive, FIRST, hour=5 * 24)
    assert result["status"] == "preview" and result["missed"] == {} and not Records(empty).log()


@pytest.mark.parametrize("recursive", [True, False])
def test_no_connection_can_replace_a_row(project, tmp_path, recursive):
    """Pending and scored rows, on the ledger's own connection settings and on a plain one."""
    path = tmp_path / "ledger.sqlite"
    Records(project).open_store(path).close()
    db = sqlite3.connect(path)
    db.execute(f"PRAGMA recursive_triggers = {'ON' if recursive else 'OFF'}")
    tables = {t: db.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall() for t in ("forecasts", "outcomes", "scores")}
    assert {r[0] for r in db.execute("SELECT DISTINCT status FROM forecast_status WHERE is_champion = 1")} == {"pending", "scored"}
    rest = ", ".join(core.FORECAST_FIELDS[1:])
    other = rest.replace("model_version", "'other'")
    for sql in (f"INSERT OR REPLACE INTO forecasts SELECT forecast_id, {rest} FROM forecasts", f"INSERT OR REPLACE INTO forecasts SELECT 'x' || forecast_id, {rest} FROM forecasts",
                f"INSERT OR REPLACE INTO forecasts SELECT 'x' || forecast_id, {other} FROM forecasts WHERE is_champion = 1", "UPDATE forecasts SET q500 = 0", "DELETE FROM forecasts",
                "UPDATE outcomes SET y = 0", "DELETE FROM scores"):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(sql)
    db.execute("INSERT OR REPLACE INTO outcomes SELECT outcome_id, location, target_end, label_policy, label_vintage, status, y + 1000, source_commit, received_at, settled_order FROM outcomes")
    db.execute("INSERT OR REPLACE INTO scores SELECT forecast_id, outcome_id, score_version, 0, 0, 1, 1, 0, 0 FROM scores")
    assert {t: db.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall() for t in tables} == tables
    db.close()


def test_changed_candidate_rules_block_the_job(empty, archive):
    version = json.loads((empty / "models" / "approved.json").read_text())["current"]
    rules = empty / "models" / "candidates" / f"{version}.json"
    rules.write_text(rules.read_text().replace('"q975": ', '"q975": 1', 1))
    with pytest.raises(weekly.Blocked, match="candidates"):
        rehearsal.one_week(empty, archive, FIRST)
    assert not weekly.verify(empty)[0]["the approved model and the record are complete and unchanged"]


def test_core_is_what_the_notebook_says():
    assert core_matches(ROOT)
