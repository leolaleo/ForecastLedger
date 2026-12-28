"""Play a past season through the weekly job, one release at a time, with the clock set to each Wednesday.

Everything goes to a separate folder. A rehearsal is never part of the real record.
"""
import json
import shutil
import tempfile
from datetime import timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from . import approval, core, records, weekly
from .core import point_to, read_ledger


def at_clock(moment):
    """Run a block of code as if it were `moment`."""
    clock = lambda: moment
    return [patch.object(module, "utc_now", clock) for module in (core, records, weekly, approval)]


def newest_model_before(models, day):
    found = {p.parent.name: json.loads(p.read_text())["fit_before"] for p in Path(models).glob("*/bundle.json")}
    allowed = {version: fitted for version, fitted in found.items() if fitted <= day}
    return max(allowed, key=allowed.get) if allowed else None


def one_week(root, table, origin, hour=20):
    """The weekly job as it would have run on that Wednesday, with later releases removed."""
    moment = (pd.Timestamp(origin) + pd.Timedelta(hours=hour)).to_pydatetime().replace(tzinfo=timezone.utc)
    released = {label: core.nominal_origin(label) for label in table.as_of.unique()}
    seen = table.loc[table.as_of.map(released).le(pd.Timestamp(origin))]
    note = {"source_commit": "rehearsal", "url": "rehearsal", "received_at": moment.isoformat(timespec="seconds"), "sha256": "rehearsal"}
    patches = at_clock(moment)
    for p in patches:
        p.start()
    try:
        return weekly.run(root, source=(seen, note))
    finally:
        for p in patches:
            p.stop()


def prepare(root, folder):
    """A fresh project folder that shares nothing with the real record but the models."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(root) / "models", folder / "models")
    shutil.copytree(Path(root) / "sql", folder / "sql")
    (folder / "models" / "approved.json").unlink(missing_ok=True)
    (folder / "docs").mkdir()
    return folder


def summary(view):
    return view.groupby(["arm", "model"]).agg(WIS=("wis", "mean"), cover_95=("in_95", "mean"), forecasts=("wis", "size"), dates=("origin", "nunique")).round(4).to_string()


def rehearse(root, archive, start, end, out=None, score_from="2025-11-12", score_to="2026-05-13"):
    table = weekly.read_archive(archive)
    folder = prepare(root, out or Path(tempfile.mkdtemp()) / "rehearsal")
    origins = [core.nominal_origin(d) for d in sorted(table.as_of.unique())]
    for origin in [o for o in origins if pd.Timestamp(start) <= o <= pd.Timestamp(end)]:
        version = newest_model_before(folder / "models", f"{origin:%Y-%m-%d}")
        point_to(folder / "models", version, "approved")
        result = one_week(folder, table, origin)
        print(result["release"], result["status"], result["statuses"], flush=True)
    store = records.Records(folder).open_store()
    view = read_ledger(store, "status = 'scored'")
    print("\nREHEARSAL, not a live record")
    print(f"\nForecast dates {score_from} to {score_to}, the evaluation in the notebook\n{summary(view.loc[view.origin.between(score_from, score_to)])}")
    print(f"\nEvery date with answers, some only partly scored\n{summary(view)}\n")
    for line in records.Records(folder).log():
        if line["event"] == "quality warning":
            print(f"Warning raised {line['at'][:10]} for the window ending {line['key']}")
        if line["event"] == "missed":
            print(f"No forecast for {line['key']}: {line['reasons'][0]}")
    print("Folder", folder)
    return folder
