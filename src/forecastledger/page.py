"""The public page: the finished study from site/data.json, with the weekly record filled in.

It is drawn from saved files alone, so an unchanged record gives an unchanged page.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from .approval import show_report
from .core import QCOLS, read_ledger
from .page_build import build_page

SHOWN_WEEKS = 26


def number(value, digits=1):
    return None if value is None or pd.isna(value) else round(float(value), digits)


def page_data(root, records, store):
    receipts, view = records.receipts(), read_ledger(store)
    data = {"meta": {}, "refused": 0,
            "receipts": [{k: r[k] for k in ("origin", "issued_at", "source_commit", "model_version", "fitted_before", "champion")} for r in receipts[::-1]],
            "log": [{k: v for k, v in line.items() if k not in ("files", "previous")} for line in records.log()[::-1]], "rehearsal": any(r["source_commit"] == "rehearsal" for r in receipts), "newest": None, "threads": {}, "dates": [], "methods": [], "history": []}
    if not receipts:
        return data
    champion = receipts[-1]["champion"]
    data["meta"] = {"selected": champion}
    original = view.loc[view.arm.eq("original")]
    day = receipts[-1]["origin"]
    counts = pd.read_csv(records.folder / "inputs" / f"{day}.csv", index_col=0).tail(SHOWN_WEEKS)
    now = original.loc[original.origin.eq(day)]
    quantiles = lambda part: {place: [[r.target_end, [number(getattr(r, q)) for q in QCOLS]] for r in rows.sort_values("horizon").itertuples()] for place, rows in part.groupby("location")}
    data["newest"] = {"origin": day, "weeks": list(counts.index), "counts": {c: [number(v, 0) for v in counts[c]] for c in counts}, "champion": quantiles(now.loc[now.is_champion.eq(1)]), "base": quantiles(now.loc[now.model.eq("persistence")])}
    study = view[view.arm.eq("shadow")]
    data["newest"]["study"] = quantiles(study.loc[study.origin.eq(day)])
    issued = original.loc[original.is_champion.eq(1)]
    # Earlier dates can have just the approved model. Pair by forecast key before scoring.
    keys = ["origin", "location", "horizon", "target_end"]
    common = study.loc[study.status.eq("scored"), keys]
    data["paired"] = []
    if not common.empty:
        for label, rows in [("Approved", issued), ("Recent history", study),
                            ("No change", original.loc[original.model.eq("persistence")])]:
            part = common.merge(rows.loc[rows.status.eq("scored")], on=keys, validate="one_to_one")
            if len(part) != len(common):
                raise ValueError("Incomplete outcomes in the paired weekly comparison")
            data["paired"].append([label, number(part.wis.mean(), 2),
                                   number((part.y - part.q500).abs().mean(), 2),
                                   len(part), int(part.origin.nunique())])

    kind = "rehearsal" if data["rehearsal"] else "prospective"
    data["history"] = [[kind, r.status, r.origin, r.target_end, r.location, *(float(getattr(r, q)) for q in QCOLS), number(r.y, 0), number(r.wis, 9)]
                       for r in issued.sort_values(["origin", "location", "horizon"], ascending=[False, True, True]).itertuples()]
    for place, rows in issued.groupby("location"):
        data["threads"][place] = {"lines": [[[r.target_end, number(r.q500)] for r in part.sort_values("horizon").itertuples()] for _, part in rows.groupby("origin")],
                                  "outcomes": [[t, number(y, 0)] for t, y in rows.dropna(subset=["y"]).drop_duplicates("target_end").sort_values("target_end")[["target_end", "y"]].itertuples(index=False)]}
    for origin, part in original.groupby("origin"):
        own, base = part.loc[part.is_champion.eq(1)], part.loc[part.model.eq("persistence")]
        done = own.loc[own.status.eq("scored")]
        states = own.status.value_counts().to_dict()
        data["dates"].append({"origin": origin, "scored": states.get("scored", 0), "pending": states.get("pending", 0), "other": len(own) - states.get("scored", 0) - states.get("pending", 0),
                              "wis": number(done.wis.mean(), 2), "base": number(base.loc[base.status.eq("scored"), "wis"].mean(), 2), "held": number(done.in_95.astype(float).mean(), 4)})
    scored = view.loc[view.status.eq("scored")]
    data["methods"] = [[m, number(p.wis.mean(), 2), number(p.in_95.astype(float).mean(), 4), len(p), int(p.origin.nunique())] for m, p in scored.groupby("model")]
    data["methods"].sort(key=lambda r: r[1])
    data["refused"] = store.execute("SELECT COUNT(*) FROM rejected").fetchone()[0]
    return data


def write_page(root, records, store):
    page = build_page(page_data(root, records, store))
    target = Path(root) / "docs" / "index.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(page, encoding="utf8", newline="\n")
    show_report(root)
    receipts = records.receipts()
    status = {"newest_forecast": receipts[-1]["origin"] if receipts else None, "issued_at": receipts[-1]["issued_at"] if receipts else None,
              "log_lines": len(records.lines()), "page_sha256": hashlib.sha256(page.encode()).hexdigest()}
    (target.parent / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf8", newline="\n")      # lets the deployment check what is being served

