"""The record is plain text in `records/`. SQLite is rebuilt from it on every run, so git history shows every change.

`log.jsonl` is the inventory. Each line names the files it added with their digests, and carries the digest of the line before it.
A changed, missing or unlisted file is therefore visible before anything is scored.
"""
import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from .core import (FORECAST_FIELDS, MAX_LABEL_AGE, MIN_LABEL_AGE, append_forecasts, digest_of, file_digest, open_ledger, policy_name, score_waiting, utc_now)

OUTCOME_FIELDS = ["outcome_id", "location", "target_end", "label_policy", "label_vintage", "status", "y", "source_commit", "received_at"]
FOLDERS = ("forecasts", "inputs", "outcomes", "rejected")
TEXT = {name: str for name in ("forecast_id", "run_id", "mode", "arm", "origin", "issued_at", "reference_date", "target_end", "location", "model",
                               "model_version", "input_vintage", "input_hash", "outcome_id", "label_policy", "label_vintage", "status", "source_commit", "received_at")}


class RecordChanged(ValueError):
    """The files on disk are not the ones the log describes."""


def line_digest(line):
    return hashlib.sha256(line.encode()).hexdigest()


def key_digest(table):
    return digest_of(sorted(zip(table.location.astype(str), table.target_end.astype(str))))


class Records:
    def __init__(self, root):
        self.folder = Path(root) / "records"
        for name in FOLDERS:
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        self.log_file = self.folder / "log.jsonl"
        self.created = []

    # writing

    def write_new(self, name, text):
        """Create a file. An existing one is never overwritten."""
        path = self.folder / name
        with open(path, "x", encoding="utf8", newline="\n") as f:
            f.write(text)
        self.created.append(path)
        return path

    def write_csv(self, name, table):
        return self.write_new(name, table.to_csv(index=False, lineterminator="\n"))

    def write_receipt(self, name, content, files):
        content = {**content, "files": self.digests(files)}
        return self.write_new(name, json.dumps(content, indent=2, default=str) + "\n")

    def digests(self, paths):
        return {p.relative_to(self.folder).as_posix(): file_digest(p) for p in paths}

    def note(self, event, key, files=(), **details):
        """Append one line, once per event and key."""
        lines = self.lines()
        if any(line["event"] == event and line["key"] == key for line in map(json.loads, lines)):
            return False
        entry = {"event": event, "key": key, "at": utc_now().isoformat(timespec="seconds"), **details, "files": self.digests(files), "previous": line_digest(lines[-1]) if lines else "start"}
        with open(self.log_file, "a", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return True

    @contextmanager
    def all_or_nothing(self):
        """If anything fails inside, the folder goes back to how it was."""
        before, self.created = self.log_file.read_bytes() if self.log_file.exists() else None, []
        try:
            yield
        except BaseException:
            for path in self.created:
                path.unlink(missing_ok=True)
            if before is None:
                self.log_file.unlink(missing_ok=True)
            else:
                self.log_file.write_bytes(before)
            raise

    def save_outcomes(self, store, release, commit, received_at):
        """Outcomes found for the first time in this release, with a receipt. Every answer that is due must be there."""
        order = store.execute("SELECT MAX(settled_order) FROM outcomes").fetchone()[0]
        table = pd.read_sql(f"SELECT {', '.join(OUTCOME_FIELDS)} FROM outcomes WHERE settled_order = ? ORDER BY target_end, location", store, params=(order,))
        name = f"{release}-{len(list((self.folder / 'outcomes').glob(f'{release}-*.csv'))) + 1}"           # a second one if the same release is corrected
        path = self.write_csv(f"outcomes/{name}.csv", table)
        receipt = self.write_receipt(f"outcomes/{name}.receipt.json", {
            "release": release, "source_commit": commit, "received_at": received_at, "label_policy": policy_name(), "rows": len(table),
            "targets": sorted(table.target_end.unique()), "keys": key_digest(table)}, [path])
        self.note("settled", name, files=[path, receipt], outcomes=len(table))
        return len(table)

    def save_rejected(self, store, origin, reasons):
        """Refused numbers that are not on file yet."""
        table = pd.read_sql("SELECT * FROM rejected WHERE origin = ? ORDER BY rejection_id", store, params=(origin,)).drop(columns="rejection_id")
        old = [self.table(p) for p in (self.folder / "rejected").glob(f"{origin}-*.csv")]
        seen = set().union(*[set(zip(t.forecast_id, t.q500.astype(float))) for t in old]) if old else set()
        fresh = table.loc[[(i, float(q)) not in seen for i, q in zip(table.forecast_id, table.q500)]]
        if len(fresh):
            name = f"{origin}-{digest_of(sorted(zip(fresh.forecast_id, fresh.q500)))[:8]}"
            self.note("rejected", name, files=[self.write_csv(f"rejected/{name}.csv", fresh)], reasons=reasons)
        return len(fresh)

    # reading

    def lines(self):
        return self.log_file.read_text(encoding="utf8").splitlines() if self.log_file.exists() else []

    def log(self):
        return [json.loads(line) for line in self.lines()]

    def table(self, path):
        table = pd.read_csv(path, dtype=TEXT, keep_default_na=True, float_precision="round_trip")
        return table.astype(object).where(table.notna(), None)

    def receipts(self, kind="forecasts"):
        return [json.loads(p.read_text()) for p in sorted((self.folder / kind).glob("*.receipt.json"))]

    def open_store(self, path=":memory:"):
        """Rebuild the ledger from the text files, through the same rules that guard new rows. A damaged record is refused."""
        if problems := self.problems():
            raise RecordChanged("The record was changed: " + "; ".join(problems[:5]))
        store = open_ledger(path)
        for receipt in self.receipts():
            with store:
                store.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                              (receipt["run_id"], "prospective", receipt["source_commit"], None, receipt["issued_at"], json.dumps(receipt["libraries"]),
                               receipt["origin"], receipt["champion"], receipt["model_version"], "issued"))
            append_forecasts(self.table(self.folder / "forecasts" / f"{receipt['origin']}.csv")[FORECAST_FIELDS], store)
        for order, path in enumerate(sorted((self.folder / "outcomes").glob("*.csv")), 1):
            with store:
                store.executemany("INSERT INTO outcomes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                  [(*row, order) for row in self.table(path)[OUTCOME_FIELDS].itertuples(index=False)])
        score_waiting(store, policy_name())
        columns = [r[1] for r in store.execute("PRAGMA table_info(rejected)")][1:]
        for path in sorted((self.folder / "rejected").glob("*.csv")):
            with store:
                store.executemany(f"INSERT INTO rejected ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", list(self.table(path)[columns].itertuples(index=False)))
        return store

    # checking

    def problems(self):
        """Everything on disk that the log does not vouch for."""
        found, listed, previous = [], {}, "start"
        for number, line in enumerate(self.lines(), 1):
            entry = json.loads(line)
            if entry["previous"] != previous:
                found.append(f"log line {number} does not follow the line before it")
            previous = line_digest(line)
            listed.update(entry["files"])
        present = {p.relative_to(self.folder).as_posix() for name in FOLDERS for p in (self.folder / name).rglob("*") if p.is_file() and p.name != ".gitkeep"}
        found += [f"{name} is missing" for name in sorted(set(listed) - present)]
        found += [f"{name} is not in the log" for name in sorted(present - set(listed))]
        changed = [name for name in sorted(present & set(listed)) if file_digest(self.folder / name) != listed[name]]
        found += [f"{name} was changed" for name in changed]
        return found or self.receipt_problems()

    def receipt_problems(self):
        """The receipts against the tables beside them, and the answers that should exist by now."""
        found, due, settled, latest = [], {}, set(), ""
        for receipt in self.receipts():
            rows = self.table(self.folder / "forecasts" / f"{receipt['origin']}.csv")
            if len(rows) != receipt["rows"] or set(rows.origin) != {receipt["origin"]} or set(rows.issued_at) != {receipt["issued_at"]}:
                found.append(f"forecasts/{receipt['origin']}.csv does not match its receipt")
            due.update({(place, target): receipt["origin"] for place, target in zip(rows.location, rows.target_end)})
            latest = max(latest, receipt["origin"])
        for path in sorted((self.folder / "outcomes").glob("*.receipt.json")):
            receipt, name = json.loads(path.read_text()), path.name.replace(".receipt.json", ".csv")
            rows = self.table(path.with_name(name))
            age = (pd.to_datetime(rows.label_vintage) - pd.to_datetime(rows.target_end)).dt.days.dropna()
            fits = (len(rows) == receipt["rows"] and key_digest(rows) == receipt["keys"] and not rows.duplicated(["location", "target_end"]).any()
                    and set(rows.source_commit) == {receipt["source_commit"]} and set(rows.label_policy) == {receipt["label_policy"]} == {policy_name()}
                    and age.between(MIN_LABEL_AGE, MAX_LABEL_AGE).all() and rows.label_vintage.dropna().le(receipt["release"]).all())
            keys = set(zip(rows.location, rows.target_end))
            if not fits or not keys <= set(due):
                found.append(f"outcomes/{name} does not match its receipt")
            settled |= keys
            latest = max(latest, receipt["release"])
        if latest:
            limit = f"{pd.Timestamp(latest) - pd.Timedelta(days=MIN_LABEL_AGE):%Y-%m-%d}"
            overdue = {key for key in due if key[1] <= limit} - settled
            if overdue:
                found.append(f"{len(overdue)} outcomes were due by {latest} and are not on record, such as {sorted(overdue)[0]}")
        return found

    def history_problems(self, base="HEAD"):
        """Against the last commit: files may be added, and the log may grow at the end. Nothing else may differ."""
        git = lambda *command: subprocess.run(["git", "-C", str(self.folder), *command], capture_output=True, check=True).stdout
        found = []
        for name in git("ls-tree", "-r", "--name-only", base, ".").decode().splitlines():
            old, path = git("show", f"{base}:./{name}"), self.folder / name
            now = path.read_bytes() if path.exists() else None
            if now != old and not (name == "log.jsonl" and now is not None and now.startswith(old)):
                found.append(f"{name} differs from the last commit")
        return found
