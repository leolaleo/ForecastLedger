"""The notebook's issue cell with two local folders standing in for Colab and Drive, stopped at different points."""
import ast
import json
import shutil
import sqlite3
from datetime import timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from forecastledger import core, rehearsal, weekly

ROOT = Path(__file__).resolve().parents[1]
FIRST = "2026-02-04"


@pytest.fixture(scope="module")
def cells():
    notebook = json.loads((ROOT / "ForecastLedger.ipynb").read_text(encoding="utf8"))
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    storage = ast.parse(next(s for s in code if "def mirror(path):" in s))
    mirror = next(n for n in storage.body if isinstance(n, ast.FunctionDef) and n.name == "mirror")
    return compile(ast.Module(body=[mirror], type_ignores=[]), "mirror", "exec"), compile(next(s for s in code if "def live_rows(issued_at):" in s), "issue", "exec")


@pytest.fixture
def session(tmp_path, monkeypatch, cells):
    """Returns a function that runs one notebook session and reports what Drive holds afterwards."""
    archive = weekly.read_archive(ROOT / "tests" / "releases.parquet")
    panel = core.build_panel(archive.loc[archive.as_of.le(FIRST)])
    version = rehearsal.newest_model_before(ROOT / "models", FIRST)
    bundle, rows = core.load_bundle(ROOT / "models" / version), core.features_for_origin(panel, FIRST)
    table = core.forecast_table(rows, core.predict_block(bundle, rows)[0])
    rules = json.loads((ROOT / "models" / "candidates" / f"{version}.json").read_text())
    extra = core.candidate_forecasts(table, rules["range_correction"], rules["selected"], rules["partner"])
    drive, count = tmp_path / "drive", iter(range(100))
    drive.mkdir()

    def play(fail=None):
        number = next(count)
        now = (pd.Timestamp(FIRST) + pd.Timedelta(hours=20)).to_pydatetime().replace(tzinfo=timezone.utc) + timedelta(minutes=10 * number)
        monkeypatch.setattr(core, "utc_now", lambda: now)
        work = tmp_path / f"session{number}"
        for name in ("run/models", "run/checks", "run/predictions", "live"):
            (work / name).mkdir(parents=True)
        shutil.copytree(ROOT / "models" / version, work / "run" / "models" / "final")
        space = dict(vars(core), WORK=work, DRIVE=drive, RUN=work / "run", SOURCE_MODE="latest", SMOKE=False, SOURCE=dict(received_at=now.isoformat(), offline_replay=False, commit="fixture"),
                     PATHS={"file": ROOT / "tests" / "releases.parquet"}, scope_panel=panel, ISSUE_ORIGIN=pd.Timestamp(FIRST), VERSION={"final": version}, SELECTED=bundle["selected"],
                     final_table=table, candidate_rows=extra, RUN_ID=f"session{number}", RUN_STARTED_AT=now, CONFIG={}, VERSIONS={}, LABEL={}, LOCATION="48", display=lambda *a: None, shutil=shutil)
        exec(cells[0], space)
        real = space["mirror"]

        def mirror(path):
            if fail == Path(path).name:
                raise OSError("interrupted")
            real(path)

        space["mirror"] = mirror
        exec(cells[1], space)
        ledger, rows = drive / "live" / "live_ledger.sqlite", []
        if ledger.exists():
            with sqlite3.connect(ledger) as db:
                rows = db.execute("SELECT issued_at FROM forecasts WHERE mode = 'prospective'").fetchall()
        return space["RECEIPT"], len(rows), {r[0] for r in rows}

    play.drive = drive
    return play


@pytest.mark.parametrize("step", [FIRST, "live_ledger.sqlite"])
def test_an_interrupted_save_is_not_issued_and_the_retry_is(session, step):
    receipt, rows, _ = session(fail=step)
    assert (receipt["status"], receipt["issued_at"], rows) == ("preview", None, 0)
    receipt, rows, times = session()
    assert receipt["status"] == "issued" and rows == 936 and times == {receipt["issued_at"]}
    evidence = json.loads((session.drive / "live" / FIRST / "receipt.json").read_text())
    assert evidence["issued_at"] == receipt["issued_at"]
    again, rows, _ = session()
    assert (again["status"], again["issued_at"], rows) == ("already issued", receipt["issued_at"], 936)


def test_damaged_evidence_stops_the_notebook(session):
    session()
    path = session.drive / "live" / FIRST / "forecast.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(RuntimeError, match="does not match its evidence"):
        session()
    shutil.rmtree(path.parent)
    with pytest.raises(RuntimeError, match="has no evidence"):
        session()
