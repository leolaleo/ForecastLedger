"""Which model may issue forecasts, and what has to be true before that changes.

One version means four things kept together under its name: the bundle, its candidate rules, its replay scores and its replay report.
The pointer in `models/approved.json` is moved last.
"""
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from .core import (FLU, HISTORY, HORIZONS, KEYS, LOOKBACK, MODELS, NUMERIC, QCOLS, QUANTILES, SEEDS, SIDES, build_panel, bundle_version, check_bundle,
                   features_for_origin, file_digest, forecast_table, input_problems, load_bundle, np, point_to, predict_block, read_table, roll_back, shelve, utc_now)

REQUIRED = {"manifest.json", "config.json", "report.html", "models/candidates.json", "metrics/overall.csv", "predictions/final_model_forecast.csv",
            "data/fixture.parquet", "checks/test_results.csv"}


class NotApproved(ValueError):
    """The offered run did not meet the conditions. Nothing was changed."""


def need(condition, message):
    if not condition:
        raise NotApproved(message)


def places(models):
    return json.loads((Path(models) / "places.json").read_text())


def beside(models, version):
    """Where the companions of a bundle live."""
    models = Path(models)
    return {"candidates": models / "candidates" / f"{version}.json", "scores": models / "scores" / f"{version}.json",
            "report": models / "reports" / f"{version}.html", "approval": models / "approvals" / f"{version}.json"}


def read_archive_table(path):
    table = read_table(path, HISTORY)
    return table.loc[table.target.eq(FLU) & table.location.ne("US")].reset_index(drop=True)


def unpack(archive, folder):
    """Extract a run ZIP after comparing it with its own manifest, file by file."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        need(len(names) == len(set(names)) and not any(n.startswith(("/", "\\")) or ":" in n or ".." in Path(n).parts for n in names), "The ZIP has unsafe or repeated names")
        need(z.testzip() is None, "The ZIP is damaged")
        need("manifest.json" in names, "The ZIP has no manifest")
        manifest = json.loads(z.read("manifest.json"))
        listed = manifest.get("files", {})
        need(set(names) - {"manifest.json"} == set(listed), f"The ZIP does not hold the files its manifest lists, such as {sorted((set(names) - {'manifest.json'}) ^ set(listed))[:3]}")
        need(REQUIRED <= set(names), f"The ZIP lacks {sorted(REQUIRED - set(names))}")
        for name, entry in listed.items():
            need(hashlib.sha256(z.read(name)).hexdigest() == entry["sha256"], f"{name} does not match the manifest")
        z.extractall(folder)
    return manifest


def check_run(folder, manifest, expected_places):
    """Everything a run has to show before its model may issue forecasts. Returns the companions, ready to be written."""
    folder, read = Path(folder), lambda name: json.loads((folder / name).read_text())
    need(manifest.get("run_mode") == "full" and not manifest.get("label"), f"Only a full run can be approved. This one is {manifest.get('run_mode')}")
    results = pd.read_csv(folder / "checks" / "test_results.csv")
    tally = results.status.value_counts().to_dict()
    need({k: v for k, v in manifest["checks"].items() if v} == tally, "The check results do not match the manifest")
    need(tally.get("passed", 0) > 0 and set(tally) <= {"passed", "not applicable"}, f"The run has checks that did not pass: {tally}")
    need(set(manifest["jurisdictions"]) == set(expected_places), f"The run covers {len(manifest['jurisdictions'])} jurisdictions and the weekly job needs {len(expected_places)}")

    config = read("config.json")
    recipe = {"seeds": list(SEEDS), "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "lookback": LOOKBACK, "features": list(NUMERIC)}
    differs = [k for k, v in recipe.items() if config.get(k) != v]
    need(not differs, f"The run used other {', '.join(differs)} than this package")

    bundle = load_bundle(folder / "models" / "final")                      # refuses missing, extra and changed files
    need(set(bundle["transforms"]["locations"]) == set(expected_places), "The model was not trained on every jurisdiction")
    need(set(bundle["gru"]) == set(SEEDS) and bundle["selected"] == manifest["selected"], "The bundle does not match the run it came with")
    need(str(bundle["fit_before"]) <= manifest["newest_release"], "The model was fitted on data after the newest release")

    # Repeat the saved forecast in full: every jurisdiction, horizon, method and quantile, with nothing missing and nothing extra.
    panel = build_panel(read_archive_table(folder / "data" / "fixture.parquet"))
    origin = pd.Timestamp(manifest["newest_release"])
    rows = features_for_origin(panel, origin)
    blocking, omitted = input_problems(rows, sorted(expected_places))
    need(not blocking, f"The stored release cannot be used: {', '.join(blocking)}")
    rows = rows.loc[rows.anchor_count.notna()].reset_index(drop=True)
    fresh = forecast_table(rows, predict_block(bundle, rows)[0])
    dates = ["origin", "target_end"]
    saved = pd.read_csv(folder / "predictions" / "final_model_forecast.csv", dtype={"location": str}, parse_dates=dates)
    saved[dates] = saved[dates].astype("datetime64[ns]")
    keys = KEYS + ["model"]
    need(not saved.duplicated(keys).any() and set(saved.model) == set(fresh.model) >= set(MODELS), "The saved forecast has repeated rows or other methods")
    both = fresh[keys + QCOLS].merge(saved[keys + QCOLS], on=keys, how="outer", suffixes=("", "_saved"), indicator=True)
    odd = both.loc[both._merge.ne("both")]
    need(odd.empty, f"{len(odd)} forecast rows are missing or extra")
    new, old = both[QCOLS].to_numpy(float), both[[q + "_saved" for q in QCOLS]].to_numpy(float)
    wrong = ~np.isclose(new, old, rtol=1e-5, atol=1e-3).all(axis=1)
    need(not wrong.any(), f"{int(wrong.sum())} saved forecasts are not repeated by the model, such as {both.loc[wrong, ['location', 'horizon', 'model']].head(1).to_dict('records')}")

    rules = read("models/candidates.json")
    need(rules["selected"] == bundle["selected"] and rules["partner"] in MODELS and "final" in rules["range_correction"], "The candidate rules belong to another model")
    moves = rules["range_correction"]["final"]
    need(set(moves) == {str(h) for h in HORIZONS} and all(np.isfinite(moves[h][q]) and moves[h][q] >= 0 for h in moves for q in SIDES), "The candidate rules are incomplete")
    scores = pd.read_csv(folder / "metrics" / "overall.csv").set_index("model")[["WIS", "cover_95"]]
    need(set(MODELS) <= set(scores.index) and np.isfinite(scores.to_numpy()).all(), "The replay scores are incomplete")
    chosen = both.loc[both.model.eq(bundle["selected"])].set_index(["location", "horizon"])
    expected = np.vstack([chosen.loc[(r.location, r.horizon), QCOLS].to_numpy(float) for r in rows[["location", "horizon"]].itertuples()])
    need('id="live">null</script>' in (folder / "report.html").read_text(encoding="utf8"), "The report has no place for the weekly record. Run the current notebook")
    return {"rows": rows, "expected": expected, "forecasts": len(both), "omitted": omitted,
            "candidates": {**rules, "range_correction": moves}, "scores": scores.round(4).to_dict("index")}


def write_beside(models, version, candidates, scores, report=None, **facts):
    """Write the companions of a shelved bundle and a note that ties them together."""
    models, paths = Path(models), beside(models, version)
    texts = {"candidates": json.dumps(candidates, indent=2) + "\n", "scores": json.dumps(scores, indent=2) + "\n"}
    if paths["approval"].exists():                                         # the same weights are already on the shelf
        need(all(paths[k].read_text(encoding="utf8") == text for k, text in texts.items()), "This model is on the shelf with other rules or scores")
        return
    if report is not None:
        texts["report"] = report
    for name, text in texts.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        paths[name].write_text(text, encoding="utf8", newline="\n")
    note = {"version": version, "at": utc_now().isoformat(timespec="seconds"), **facts, "files": {paths[n].relative_to(models).as_posix(): file_digest(paths[n]) for n in texts}}
    paths["approval"].parent.mkdir(parents=True, exist_ok=True)
    paths["approval"].write_text(json.dumps(note, indent=2) + "\n", encoding="utf8", newline="\n")


def model_problems(models, version=None):
    """Whether a version, by default the approved one, is complete, unchanged and covers every jurisdiction."""
    models = Path(models)
    try:
        version = version or json.loads((models / "approved.json").read_text())["current"]
        check_bundle(models / version)
        note = json.loads(beside(models, version)["approval"].read_text())
        found = [f"{name} was changed or is missing" for name, digest in note["files"].items() if not (models / name).exists() or file_digest(models / name) != digest]
        trained = set(json.loads((models / version / "transforms.json").read_text())["locations"])
        if trained != set(places(models)):
            found.append(f"the model knows {len(trained)} jurisdictions and the job needs {len(places(models))}")
        return found
    except (OSError, KeyError, ValueError) as error:
        return [f"{type(error).__name__}: {error}"]


def show_report(root):
    """Copy the approved version's replay report to the public folder. Drawn again by every weekly run."""
    root = Path(root)
    pointer = root / "models" / "approved.json"
    if pointer.exists():
        report = beside(root / "models", json.loads(pointer.read_text())["current"])["report"]
        target = root / "docs" / "replay.html"
        if report.exists() and (not target.exists() or file_digest(target) != file_digest(report)):
            part = target.with_name(".replay.part")
            shutil.copyfile(report, part)
            part.replace(target)


def adopt(root, archive):
    """Take the final model out of a full notebook run and make it the approved one. On any error everything stays as it was."""
    root, models = Path(root), Path(root) / "models"
    with tempfile.TemporaryDirectory() as folder:
        manifest = unpack(archive, folder)
        run = check_run(folder, manifest, places(models))
        candidate = Path(folder) / "models" / "final"
        version = bundle_version(candidate)
        single = [models / "approved.json", root / "docs" / "replay.html", *beside(models, version).values()]
        before, shelved = {p: p.read_bytes() if p.exists() else None for p in single}, (models / version).exists()
        try:
            shelve(candidate, models, run["rows"], run["expected"])
            write_beside(models, version, run["candidates"], run["scores"], (Path(folder) / "report.html").read_text(encoding="utf8"),
                         run=manifest["run"], zip_sha256=file_digest(archive), source_commit=manifest["source_commit"], checks=manifest["checks"], forecasts_repeated=run["forecasts"])
            need(not model_problems(models, version), f"The shelved copy is not complete: {model_problems(models, version)}")
            point_to(models, version, "approved")                          # last
            show_report(root)
        except BaseException:
            for path, content in before.items():
                path.unlink(missing_ok=True) if content is None else path.write_bytes(content)
            if not shelved:
                shutil.rmtree(models / version, ignore_errors=True)
            raise
    return version


def go_back(root, version=None):
    """Return to an earlier approved version, with its rules, scores and report."""
    models = Path(root) / "models"
    if version is not None:
        need(not model_problems(models, version), f"{version} is not complete")
    version = roll_back(models, version)
    show_report(root)
    return version
