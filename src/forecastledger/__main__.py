"""Forecast, settle, check and approve. The weekly schedule calls `run`."""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import weekly
from .approval import adopt, go_back
from .records import Records

ROOT = Path(__file__).resolve().parents[2]


def report(results, problems):
    for name, passed in results.items():
        print("passed" if passed else "FAILED", "|", name)
    for problem in problems:
        print("  ", problem)
    raise SystemExit(0 if all(results.values()) and not problems else 1)


def main():
    parser = argparse.ArgumentParser(prog="forecastledger", description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="one weekly run")
    run.add_argument("--commit", help="use this commit of the CDC repository instead of the newest")
    run.add_argument("--summary", type=Path, help="also write the summary to this file")
    commands.add_parser("status", help="SQL summary of the record")
    commands.add_parser("verify", help="check the model and the record, repeat every issued forecast")
    guard = commands.add_parser("guard", help="compare the record with the last commit: additions only")
    guard.add_argument("--base", default="HEAD")
    approve = commands.add_parser("approve", help="adopt the model of a full notebook run")
    approve.add_argument("zip", type=Path)
    commands.add_parser("rollback", help="return to an earlier approved model").add_argument("--version")
    core = commands.add_parser("export-core", help="write core.py from the notebook")
    core.add_argument("--check", action="store_true", help="only compare")
    rehearse = commands.add_parser("rehearse", help="play a past season through the job, in a separate folder")
    rehearse.add_argument("archive", type=Path, help="a full time-series file")
    rehearse.add_argument("--start", default="2025-11-12")
    rehearse.add_argument("--end", default="2026-07-08", help="last release to play")
    rehearse.add_argument("--score-from", default="2025-11-12", help="first forecast date in the main table")
    rehearse.add_argument("--score-to", default="2026-05-13", help="last forecast date in the main table")
    rehearse.add_argument("--out", type=Path, help="keep the rehearsal in this new folder")
    args = parser.parse_args()

    if args.command == "run":
        text = json.dumps(weekly.run(args.root, args.commit), indent=2, default=str)
        if args.summary:
            args.summary.write_text(text + "\n", encoding="utf8")
        print(text)
    elif args.command == "status":
        store = Records(args.root).open_store()
        for query in (args.root / "sql" / "status.sql").read_text().split(";"):
            if query.strip():
                title = next((line[3:] for line in query.strip().splitlines() if line.startswith("-- ")), "")
                table = pd.read_sql(query, store)
                print(f"\n{title}\n{table.to_string(index=False) if len(table) else 'nothing yet'}")
    elif args.command == "verify":
        report(*weekly.verify(args.root))
    elif args.command == "guard":
        problems = Records(args.root).history_problems(args.base)
        report({"the record only grew since the last commit": not problems}, problems)
    elif args.command == "approve":
        print("Approved", adopt(args.root, args.zip))
    elif args.command == "rollback":
        print("Now using", go_back(args.root, args.version))
    elif args.command == "export-core":
        from .export import core_matches, export_core
        if args.check:
            report({"core.py is what the notebook says": core_matches(args.root)}, [])
        export_core(args.root)
        print("core.py written")
    elif args.command == "rehearse":
        from .rehearsal import rehearse as play
        play(args.root, args.archive, args.start, args.end, args.out, args.score_from, args.score_to)


if __name__ == "__main__":
    main()
