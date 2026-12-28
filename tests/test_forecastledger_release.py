"""Release checks for ForecastLedger. Run from the repository root with PYTHONPATH=src.

All edits happen in temporary directories. Set FORECASTLEDGER_RUN to the path
of a full notebook export and FORECASTLEDGER_SMOKE to the smoke export.
The storage test executes the issue cell of the trusted repository notebook.
"""

import csv
import json
import os
import sqlite3
import zipfile
from pathlib import Path

import pytest

from forecastledger import core, rehearsal, weekly
from forecastledger.__main__ import adopt
from forecastledger.records import Records

ROOT = Path(core.__file__).resolve().parents[2]
FIRST = "2026-02-04"


@pytest.fixture(scope="module")
def archive():
    return weekly.read_archive(ROOT / "tests" / "releases.parquet")


@pytest.fixture
def project(tmp_path):
    folder = rehearsal.prepare(ROOT, tmp_path / "project")
    version = rehearsal.newest_model_before(folder / "models", FIRST)
    core.point_to(folder / "models", version, "approved")
    return folder


def score(folder):
    with Records(folder).open_store() as store:
        rows = core.read_ledger(store, "status = 'scored' AND is_champion = 1")
    assert len(rows)
    return rows.wis.mean()


def verification_failed(folder):
    try:
        checks, problems = weekly.verify(folder)
    except (ValueError, FileNotFoundError, weekly.Blocked):
        return True
    return bool(problems) or not all(checks.values())


def test_changed_outcome_fails_verification(project, archive):
    rehearsal.one_week(project, archive, FIRST)
    rehearsal.one_week(project, archive, "2026-03-18")
    assert not verification_failed(project)
    before = score(project)
    outcome = next((project / "records" / "outcomes").glob("*.csv"))
    with outcome.open(newline="") as source:
        rows = list(csv.reader(source))
    column = rows[0].index("y")
    rows[1][column] = str(float(rows[1][column]) + 1000)
    with outcome.open("w", newline="") as out:
        csv.writer(out, lineterminator="\n").writerows(rows)
    if not verification_failed(project):
        pytest.fail(f"Changed outcome accepted. Mean WIS went from {before:.4f} to {score(project):.4f}.")


def test_missing_outcome_file_fails_verification(project, archive):
    rehearsal.one_week(project, archive, FIRST)
    rehearsal.one_week(project, archive, "2026-03-18")
    assert not verification_failed(project)
    next((project / "records" / "outcomes").glob("*.csv")).unlink()
    assert verification_failed(project), "The verifier missed a deleted outcome file."


def test_first_late_run_is_recorded_once(project, archive):
    for hour in (30, 31):
        result = rehearsal.one_week(project, archive, FIRST, hour=hour)
        assert result["status"] == "preview"
    records = Records(project)
    assert not records.receipts()
    missed = [line["key"] for line in records.log() if line["event"] == "missed"]
    assert missed == [FIRST], "The first missed deadline should leave one dated event."


def test_pending_champion_survives_a_different_id(project, archive):
    rehearsal.one_week(project, archive, FIRST)
    with Records(project).open_store() as store:
        sql = "SELECT * FROM forecasts WHERE is_champion = 1 LIMIT 1"
        original = store.execute(sql).fetchone()
        modified = list(original)
        modified[core.FORECAST_FIELDS.index("forecast_id")] = "different-id"
        modified[core.FORECAST_FIELDS.index("model_version")] = "different-version"
        modified[core.FORECAST_FIELDS.index("q975")] += 1
        marks = ",".join(["?"] * len(modified))
        try:
            store.execute(f"INSERT OR REPLACE INTO forecasts VALUES ({marks})", modified)
        except sqlite3.IntegrityError:
            pass
        saved = store.execute("SELECT * FROM forecasts WHERE forecast_id = ?", (original[0],)).fetchone()
        assert saved == original, "A replacement on the unique champion key removed a pending forecast."


@pytest.fixture
def run_zip():
    supplied = os.environ.get("FORECASTLEDGER_RUN")
    if not supplied:
        pytest.skip("Set FORECASTLEDGER_RUN to the full ForecastLedger_Run.zip")
    path = Path(supplied)
    assert path.is_file()
    return path


def test_valid_full_run_can_be_approved(project, run_zip):
    version = adopt(project, run_zip)
    assert core.approved_bundle(project / "models")[1] == version


def test_failed_approval_keeps_the_old_model(project, tmp_path, run_zip):
    pointer = project / "models" / "approved.json"
    before = json.loads(pointer.read_text())["current"]
    damaged = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(run_zip) as source, zipfile.ZipFile(damaged, "w") as out:
        assert "models/candidates.json" in source.namelist()
        for name in source.namelist():
            if name != "models/candidates.json":
                out.writestr(name, source.read(name))
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError, SystemExit)):
        adopt(project, damaged)
    after = json.loads(pointer.read_text())["current"]
    assert after == before, f"Failed approval switched the active model from {before} to {after}."


def test_last_horizon_is_checked_during_approval(project, run_zip, tmp_path):
    """Keep the file digest consistent to exercise prediction parity itself."""
    import hashlib
    import io

    bad = tmp_path / "changed_prediction.zip"
    name = "predictions/final_model_forecast.csv"
    with zipfile.ZipFile(run_zip) as source, zipfile.ZipFile(bad, "w") as out:
        manifest = json.loads(source.read("manifest.json"))
        rows = list(csv.reader(io.StringIO(source.read(name).decode("utf8"))))
        model, horizon = rows[0].index("model"), rows[0].index("horizon")
        selected = manifest["selected"]
        row = next(r for r in rows[1:] if r[model] == selected and int(r[horizon]) == 3)
        upper = rows[0].index("q975")
        row[upper] = str(float(row[upper]) + 1000)
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        data = buf.getvalue().encode("utf8")
        manifest["files"][name].update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        for path in source.namelist():
            if path not in ("manifest.json", name):
                out.writestr(path, source.read(path))
        out.writestr("manifest.json", json.dumps(manifest))
        out.writestr(name, data)
    with pytest.raises((ValueError, RuntimeError, SystemExit)):
        adopt(project, bad)


def test_smoke_run_cannot_be_approved(project):
    supplied = os.environ.get("FORECASTLEDGER_SMOKE")
    if not supplied:
        pytest.skip("Set FORECASTLEDGER_SMOKE to ForecastLedger_Run_SMOKE.zip")
    with zipfile.ZipFile(supplied) as source:
        assert json.loads(source.read("manifest.json"))["run_mode"] == "smoke"
    before = core.approved_bundle(project / "models")[1]
    with pytest.raises((ValueError, RuntimeError, SystemExit)):
        adopt(project, Path(supplied))
    assert core.approved_bundle(project / "models")[1] == before


def test_failed_proof_copy_does_not_issue_a_forecast(project, archive, monkeypatch):
    """Run the trusted notebook's issue cell with two local folders standing in for Colab and Drive."""
    import ast
    import shutil
    from datetime import timezone

    import pandas as pd

    notebook = json.loads((ROOT / "ForecastLedger.ipynb").read_text(encoding="utf8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    storage = next(s for s in cells if "def mirror(path):" in s)
    issue = next(s for s in cells if "def live_rows(issued_at):" in s)
    mirror_node = next(node for node in ast.parse(storage).body
                       if isinstance(node, ast.FunctionDef) and node.name == "mirror")

    work, drive = project / "local", project / "drive"
    run = work / "run"
    for folder in (run / "models", run / "checks", run / "predictions", work / "live", drive):
        folder.mkdir(parents=True, exist_ok=True)

    panel = core.build_panel(archive.loc[archive.as_of.le(FIRST)])
    origin = panel.calendar.origin.iloc[-1]
    instant = (origin + pd.Timedelta(hours=20)).to_pydatetime().replace(tzinfo=timezone.utc)
    monkeypatch.setattr(core, "utc_now", lambda: instant)
    bundle, version = core.approved_bundle(project / "models")
    shutil.copytree(project / "models" / version, run / "models" / "final")
    rules = json.loads((project / "models" / "candidates" / f"{version}.json").read_text())
    rows = core.features_for_origin(panel, origin)
    forecasts = core.forecast_table(rows, core.predict_block(bundle, rows)[0])
    candidates = core.candidate_forecasts(forecasts, rules["range_correction"], rules["selected"], rules["partner"])

    namespace = dict(vars(core))
    namespace.update(WORK=work, DRIVE=drive, RUN=run, SOURCE_MODE="latest", SMOKE=False,
                     SOURCE=dict(received_at=instant.isoformat(), offline_replay=False, commit="fixture"),
                     PATHS={"file": ROOT / "tests" / "releases.parquet"}, scope_panel=panel,
                     ISSUE_ORIGIN=origin, VERSION={"final": version}, SELECTED=bundle["selected"],
                     final_table=forecasts, candidate_rows=candidates, RUN_ID="fixture",
                     RUN_STARTED_AT=instant, CONFIG={}, VERSIONS={}, LABEL={}, LOCATION="48",
                     display=lambda *args: None, shutil=shutil)
    exec(compile(ast.Module(body=[mirror_node], type_ignores=[]), "notebook-mirror", "exec"), namespace)
    mirror = namespace["mirror"]

    def fail_folder_copy(path):
        if Path(path).is_dir():
            raise OSError("Simulated interruption while saving the evidence folder")
        mirror(path)

    namespace["mirror"] = fail_folder_copy
    exec(compile(issue, "notebook-issue", "exec"), namespace)
    remote = drive / "live" / "live_ledger.sqlite"
    count = 0
    if remote.exists():
        with sqlite3.connect(remote) as db:
            count = db.execute("SELECT COUNT(*) FROM forecasts WHERE mode = 'prospective'").fetchone()[0]
    if namespace["RECEIPT"]["status"] == "preview":
        assert count == 0, f"Preview left {count} prospective rows on the remote copy."
    else:
        assert (drive / "live" / FIRST / "receipt.json").is_file() and count > 0
