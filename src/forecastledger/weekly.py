"""One weekly run: fetch, check, settle old forecasts, issue the new one, look for trouble, redraw the page.

Running it twice on the same release changes nothing. A run that fails leaves the record as it found it.
"""
import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import torch
import xgboost

from .approval import beside, model_problems, places, read_archive_table
from .core import (CUTOFF_HOUR, HISTORY, MODELS, QCOLS, WEEK, Panel, approved_bundle, build_panel, candidate_forecasts, features_for_origin, fetch_file,
                   file_digest, forecast_table, input_problems, issue_decision, issue_forecast, ledger_rows, load_bundle, np, predict_block, quality_alerts,
                   read_ledger, resolve_latest, settle_forecasts, utc_now)
from .page import write_page
from .records import Records
from . import shadow

read_archive = read_archive_table
INPUT_WEEKS = 70          # enough history to rebuild every model input from the record alone


class Blocked(RuntimeError):
    """The run stopped before issuing anything."""


def fetch(commit=None, folder=None):
    """The dated archive from one commit of the CDC repository."""
    commit = commit or resolve_latest()
    folder = Path(folder or tempfile.mkdtemp())
    try:
        path, url, received, _ = fetch_file(commit, HISTORY, folder)
    except FileNotFoundError:
        path, url, received, _ = fetch_file(commit, "time-series.csv", folder)
    return path, {"source_commit": commit, "url": url, "received_at": received, "sha256": file_digest(path)}


def visible_counts(panel, origin):
    """What could be seen on that date, small enough to keep."""
    counts = pd.DataFrame(panel.snapshot(origin), index=panel.weeks, columns=panel.locations)
    counts = counts.loc[(counts.index > pd.Timestamp(origin) - INPUT_WEEKS * WEEK) & (counts.index <= pd.Timestamp(origin))]
    counts.index = counts.index.strftime("%Y-%m-%d")
    return counts.to_csv(index_label="week_ending", float_format="%.0f", lineterminator="\n")


def forecast(root, panel, origin):
    """Ledger rows for one date from the approved model. Nothing is written here."""
    models = Path(root) / "models"
    bundle, version = approved_bundle(models)
    if problems := model_problems(models, version):
        raise Blocked("The approved model cannot be used: " + "; ".join(problems))
    rows = features_for_origin(panel, origin)
    blocking, omitted = input_problems(rows, sorted(places(models)))
    if blocking:
        raise Blocked(", ".join(blocking))
    if pd.Timestamp(bundle["fit_before"]) > pd.Timestamp(origin):
        raise Blocked(f"The approved model was fitted on data after {origin}")
    rows = rows.loc[rows.anchor_count.notna()].reset_index(drop=True)
    table, extra = both_arms(models, version, bundle, rows)
    run_id = f"weekly-{origin:%Y-%m-%d}-{version}"

    digest = shadow.active(root, origin)
    study = shadow.table(root, rows, digest) if digest else None

    def make_rows(issued_at):
        parts = [ledger_rows(table.loc[table.model.isin(MODELS)], run_id, "prospective", version,
                             bundle["selected"], issued_at=issued_at),
                 ledger_rows(extra, run_id, "prospective", version, None, arm="candidate", issued_at=issued_at)]
        if study is not None:
            parts.append(ledger_rows(study, run_id, "prospective", digest[:12], None,
                                     arm=shadow.ARM, issued_at=issued_at))
        return pd.concat(parts, ignore_index=True)

    meta = {"run_id": run_id, "champion": bundle["selected"], "model_version": version,
            "fitted_before": bundle["fit_before"], "omitted": omitted}
    if digest:
        meta["study_manifest"] = digest
        meta["study_rows"] = len(study)
    return make_rows, meta


def both_arms(models, version, bundle, rows):
    """The methods of a version and its two candidates, under the candidate rules approved with it."""
    rules = json.loads(beside(models, version)["candidates"].read_text())
    table = forecast_table(rows, predict_block(bundle, rows)[0])
    return table, candidate_forecasts(table, rules["range_correction"], rules["selected"], rules["partner"])


def missed_deadlines(records, panel, now):
    """Wednesdays whose cutoff has passed with no forecast on record, each with a reason. The first one counts too.

    The list starts at the first date in the log. While the log is empty it looks back two days, so a new project is not blamed for older weeks.
    """
    zone = ZoneInfo("America/New_York")
    here, known = now.astimezone(zone), [line["key"][:10] for line in records.log() if line["event"] in ("issued", "missed")]
    first = datetime.strptime(min(known), "%Y-%m-%d").date() if known else here.date() - timedelta(days=2)
    released, missed = {f"{o:%Y-%m-%d}" for o in panel.calendar.origin}, {}
    for back in range((here.date() - first).days, -1, -1):
        day = here.date() - timedelta(days=back)
        if day.weekday() == 2 and here >= datetime(day.year, day.month, day.day, CUTOFF_HOUR, tzinfo=zone) and str(day) not in known:
            missed[str(day)] = (f"the release was there, but no forecast was written before {CUTOFF_HOUR}:00 New York time" if str(day) in released
                                else "the CDC archive had no release for this date when it was checked")
    return missed


def run(root, commit=None, source=None):
    """`source` is a (table, note) pair for rehearsals. Without it the newest commit is downloaded."""
    root, records = Path(root), Records(root)
    if damaged := records.problems():
        raise Blocked("The record was changed: " + "; ".join(damaged))
    if source is None:
        path, note = fetch(commit)
        source = read_archive(path), note
    table, note = source
    panel = build_panel(table)
    with records.all_or_nothing():
        summary = one_run(root, records, panel, note)
        if damaged := records.problems():
            raise Blocked("This run would leave a damaged record: " + "; ".join(damaged))
    return summary


def one_run(root, records, panel, note):
    origin = panel.calendar.origin.iloc[-1]
    day = f"{origin:%Y-%m-%d}"
    store = records.open_store()
    summary = {"release": day, "commit": note["source_commit"][:10]}

    summary.update(settle_forecasts(store, panel, note["source_commit"], note["received_at"]))
    if summary["new outcomes"]:
        records.save_outcomes(store, day, note["source_commit"], note["received_at"])

    make_rows, model = forecast(root, panel, origin)
    with store:
        store.execute("INSERT OR IGNORE INTO runs (run_id, mode) VALUES (?, 'prospective')", (model["run_id"],))
    decide = lambda now: issue_decision("latest", origin, datetime.fromisoformat(note["received_at"]), now, False, True)
    # An already issued day cannot gain a second model retroactively.
    existing = next((r for r in records.receipts() if r["origin"] == day), None)
    if existing and existing.get("study_manifest") != model.get("study_manifest"):
        raise Blocked("The study version for this date is already fixed")
    receipt = issue_forecast(make_rows, store, origin, decide)
    summary["study_rows"] = model.get("study_rows", 0) if receipt["status"] in ("issued", "already issued", "on record") else 0
    summary.update(status=receipt["status"], reasons=receipt["reasons"])
    if receipt["status"] == "issued":
        rows = make_rows(receipt["issued_at"])
        files = [records.write_new(f"inputs/{day}.csv", visible_counts(panel, origin)), records.write_csv(f"forecasts/{day}.csv", rows)]
        files.append(records.write_receipt(f"forecasts/{day}.receipt.json", {
            "origin": day, "issued_at": receipt["issued_at"], **model, **note, "libraries": {"torch": torch.__version__, "xgboost": xgboost.__version__, "pandas": pd.__version__},
            "rows": len(rows)}, files))
        records.note("issued", day, files=files, model=model["model_version"], omitted=model["omitted"])
    elif receipt["status"] == "rejected":
        records.save_rejected(store, day, receipt["reasons"])
    summary["missed"] = {d: why for d, why in missed_deadlines(records, panel, utc_now()).items() if records.note("missed", d, reasons=[why])}

    store.close()
    store = records.open_store()                       # from here on, only what the text files say
    champion = records.receipts()[-1]["champion"] if records.receipts() else model["champion"]
    alerts = quality_alerts(read_ledger(store, "arm = 'original'"), champion, utc_now().isoformat(timespec="seconds")).to_dict("records")
    summary["warnings"] = [a["window_end"] for a in alerts if records.note("quality warning", a["window_end"], **{k: v for k, v in a.items() if k != "window_end"})]
    write_page(root, records, store)
    summary["statuses"] = {row[0]: row[1] for row in store.execute("SELECT status, SUM(forecasts) FROM status_counts GROUP BY status")}
    store.close()
    return summary


def verify(root):
    """Check the model and the record, then rebuild every issued forecast, candidates included, from the counts stored beside it."""
    root, records, results = Path(root), Records(root), {}
    models = root / "models"
    problems = model_problems(models)
    try:
        active = shadow.active(root, "2200-01-01")
        if active:
            shadow.bundle(root, active)
    except (ValueError, KeyError, OSError) as exc:
        problems.append(f"Research bundle: {exc}")
    damage = records.problems()
    results["the approved model and the record are complete and unchanged"] = not problems and not damage
    problems += damage
    if damage:
        return results, problems
    for receipt in records.receipts():
        origin, version = pd.Timestamp(receipt["origin"]), receipt["model_version"]
        wrong = model_problems(models, version)
        counts = pd.read_csv(records.folder / "inputs" / f"{receipt['origin']}.csv", index_col=0, parse_dates=True)
        saved = records.table(records.folder / "forecasts" / f"{receipt['origin']}.csv").astype({"horizon": int})
        calendar = pd.DataFrame({"source_as_of": [origin], "origin": [origin], "reference_date": [origin + pd.Timedelta(days=3)], "anchor": [origin - pd.Timedelta(days=4)]})
        panel = Panel(calendar, pd.DatetimeIndex(counts.index).astype("datetime64[ns]"), list(counts.columns), places(models), counts.to_numpy(dtype=float)[None])
        rows = features_for_origin(panel, origin)
        rows = rows.loc[rows.anchor_count.notna()].reset_index(drop=True)
        same = False
        if not wrong:
            table, extra = both_arms(models, version, load_bundle(models / version), rows)
            fresh = pd.concat([table.loc[table.model.isin(MODELS)].assign(arm="original"), extra.assign(arm="candidate")], ignore_index=True)
            if digest := receipt.get("study_manifest"):
                try:
                    study = shadow.table(root, rows, digest)
                    archived = saved.loc[saved.arm.eq(shadow.ARM)]
                    if (len(archived) != len(study) or len(archived) != receipt["study_rows"]
                            or set(archived.model_version) != {digest[:12]} or archived.is_champion.astype(int).any()):
                        raise ValueError("Shadow version or row count mismatch")
                    fresh = pd.concat([fresh, study.assign(arm=shadow.ARM)], ignore_index=True)
                except (KeyError, ValueError, OSError) as exc:
                    problems.append(f"Study replay failed for {origin}: {exc}")
                    continue
            fresh = fresh.assign(target_end=fresh.target_end.dt.strftime("%Y-%m-%d"), horizon=fresh.horizon.astype(int))
            both = saved.merge(fresh, on=["location", "horizon", "target_end", "model", "arm"], how="outer", suffixes=("", "_new"), indicator=True)
            same = both._merge.eq("both").all() and (both.input_hash == both.input_hash_new).all() and np.allclose(
                both[QCOLS].to_numpy(float), both[[q + "_new" for q in QCOLS]].to_numpy(float), rtol=1e-5, atol=1e-3)
        problems += [f"{receipt['origin']}: {w}" for w in wrong]
        results[f"{receipt['origin']} repeats from its stored inputs"] = bool(same)
    return results, problems
