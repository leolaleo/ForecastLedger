"""A model may only be approved from a complete, full, passing run. Any error leaves every file as it was.

The run ZIP is built here from an evaluation bundle in the repository, so these tests need no download.
"""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from forecastledger import approval, core, rehearsal, weekly
from forecastledger.approval import adopt, go_back

ROOT = Path(__file__).resolve().parents[1]
NEWEST = "2026-04-01"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(folder):
    return {p.relative_to(folder).as_posix(): sha(p.read_bytes()) for part in ("models", "docs", "records") for p in sorted((folder / part).rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def parts():
    """The files of a small but complete run, by name."""
    models = ROOT / "models"
    version = rehearsal.newest_model_before(models, NEWEST)
    beside = approval.beside(models, version)
    bundle = core.load_bundle(models / version)
    panel = core.build_panel(weekly.read_archive(ROOT / "tests" / "releases.parquet"))
    rows = core.features_for_origin(panel, NEWEST)
    table = core.forecast_table(rows, core.predict_block(bundle, rows)[0])
    rules = json.loads(beside["candidates"].read_text())
    scores = pd.DataFrame(json.loads(beside["scores"].read_text())).T.rename_axis("model")
    config = {"seeds": core.SEEDS, "horizons": core.HORIZONS, "quantiles": core.QUANTILES, "lookback": core.LOOKBACK, "features": core.NUMERIC}
    files = {f"models/final/{p.name}": p.read_bytes() for p in (models / version).iterdir()}
    files |= {"models/candidates.json": json.dumps({**rules, "range_correction": {"final": rules["range_correction"]}}).encode(), "metrics/overall.csv": scores.to_csv().encode(),
              "predictions/final_model_forecast.csv": table.to_csv(index=False).encode(), "data/fixture.parquet": (ROOT / "tests" / "releases.parquet").read_bytes(),
              "report.html": b'<!DOCTYPE html><title>test run</title><script type="application/json" id="live">null</script>', "config.json": json.dumps(config).encode(), "checks/test_results.csv": b"name,status\none,passed\ntwo,passed\n"}
    manifest = {"run": "test-run", "run_mode": "full", "label": "", "selected": bundle["selected"], "newest_release": NEWEST, "source_commit": "test",
                "jurisdictions": sorted(approval.places(models)), "checks": {"passed": 2, "failed": 0, "not applicable": 0}}
    return version, files, manifest


@pytest.fixture
def project(parts, tmp_path):
    """An older model is approved and the offered one is not on the shelf yet."""
    version = parts[0]
    folder = rehearsal.prepare(ROOT, tmp_path / "project")
    shutil.rmtree(folder / "models" / version)
    for path in approval.beside(folder / "models", version).values():
        path.unlink(missing_ok=True)
    core.point_to(folder / "models", rehearsal.newest_model_before(folder / "models", "2025-12-31"), "approved")
    return folder


def pack(path, files, manifest, listed=None):
    manifest = {**manifest, "files": {n: {"sha256": sha(d), "bytes": len(d)} for n, d in (listed or files).items()}}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr("manifest.json", json.dumps(manifest))
    return path


def test_a_complete_run_is_approved_and_can_be_rolled_back(project, parts, tmp_path):
    version, files, manifest = parts
    earlier = core.approved_bundle(project / "models")[1]
    assert adopt(project, pack(tmp_path / "run.zip", files, manifest)) == version == core.approved_bundle(project / "models")[1]
    assert not approval.model_problems(project / "models") and (project / "docs" / "replay.html").read_bytes() == files["report.html"]
    after = digest(project)
    assert adopt(project, tmp_path / "run.zip") == version and digest(project) == after         # offering it again changes nothing
    assert go_back(project) == earlier == core.approved_bundle(project / "models")[1]
    assert (project / "models" / version).exists()


def edited(files, name, change):
    return {**files, name: change(files[name])}


def forecast_rows(change):
    def apply(data):
        from io import BytesIO
        return change(pd.read_csv(BytesIO(data), dtype={"location": str})).to_csv(index=False).encode()
    return apply


def nudge(model, horizon, column):
    def apply(table):
        row = table.index[table.model.eq(model) & table.horizon.eq(horizon)][-1]
        table.loc[row, column] += 1
        return table
    return forecast_rows(apply)


FORECAST = "predictions/final_model_forecast.csv"
CASES = {
    "smoke run": lambda f, m: (f, {**m, "run_mode": "smoke", "label": "SMOKE TEST"}, "Only a full run"),
    "failed check": lambda f, m: (edited(f, "checks/test_results.csv", lambda d: d.replace(b"two,passed", b"two,failed")), {**m, "checks": {"passed": 1, "failed": 1}}, "did not pass"),
    "failed check, hidden in the manifest": lambda f, m: (edited(f, "checks/test_results.csv", lambda d: d.replace(b"two,passed", b"two,failed")), m, "do not match the manifest"),
    "fewer jurisdictions": lambda f, m: (f, {**m, "jurisdictions": m["jurisdictions"][:4]}, "covers 4 jurisdictions"),
    "other seeds": lambda f, m: (edited(f, "config.json", lambda d: json.dumps({**json.loads(d), "seeds": [1, 2, 3]}).encode()), m, "other seeds"),
    "no candidate rules": lambda f, m: ({n: d for n, d in f.items() if n != "models/candidates.json"}, m, "lacks"),
    "rules for two horizons": lambda f, m: (edited(f, "models/candidates.json", lambda d: json.dumps({**(r := json.loads(d)), "range_correction": {"final": {h: r["range_correction"]["final"][h] for h in "12"}}}).encode()), m, "incomplete"),
    "a missing row": lambda f, m: (edited(f, FORECAST, forecast_rows(lambda t: t.iloc[:-1])), m, "missing or extra"),
    "an extra row": lambda f, m: (edited(f, FORECAST, forecast_rows(lambda t: pd.concat([t, t.tail(1).assign(horizon=4)]))), m, "missing or extra"),
    "a repeated row": lambda f, m: (edited(f, FORECAST, forecast_rows(lambda t: pd.concat([t, t.tail(1)]))), m, "repeated"),
    "last horizon, upper end": lambda f, m: (edited(f, FORECAST, nudge("gru", 3, "q975")), m, "not repeated"),
    "another method": lambda f, m: (edited(f, FORECAST, nudge("trees", 2, "q250")), m, "not repeated"),
    "a missing seed": lambda f, m: ({n: d for n, d in f.items() if n != "models/final/gru_seed_29.pt"}, m, "gru_seed_29.pt"),
    "fitted on later data": lambda f, m: (f, {**m, "newest_release": "2026-01-28"}, "fitted on data after"),
}


@pytest.mark.parametrize("case", CASES)
def test_a_bad_run_changes_nothing(project, parts, tmp_path, case):
    version, files, manifest = parts
    files, manifest, message = CASES[case](files, manifest)
    before = digest(project)
    with pytest.raises(ValueError, match=message):
        adopt(project, pack(tmp_path / "run.zip", files, manifest))
    assert digest(project) == before


def test_files_must_match_the_manifest(project, parts, tmp_path):
    version, files, manifest = parts
    before = digest(project)
    for changed, message in ((edited(files, "report.html", lambda d: d + b" "), "does not match the manifest"), ({**files, "extra.txt": b"x"}, "does not hold the files")):
        with pytest.raises(ValueError, match=message):
            adopt(project, pack(tmp_path / "run.zip", changed, manifest, listed=files))
    with zipfile.ZipFile(tmp_path / "unsafe.zip", "w") as z:
        z.writestr("../outside.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        adopt(project, tmp_path / "unsafe.zip")
    assert digest(project) == before


@pytest.mark.parametrize("step", ["shelve", "write_beside", "point_to", "show_report"])
def test_an_interruption_at_any_step_changes_nothing(project, parts, tmp_path, monkeypatch, step):
    """The step does its work and then the machine fails. The next attempt succeeds."""
    version, files, manifest = parts
    archive, before, real, calls = pack(tmp_path / "run.zip", files, manifest), digest(project), getattr(approval, step), []

    def fails_once(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append(step)
        if len(calls) == 1:
            raise OSError("interrupted")
        return result

    monkeypatch.setattr(approval, step, fails_once)
    with pytest.raises(OSError):
        adopt(project, archive)
    assert digest(project) == before
    assert adopt(project, archive) == version
