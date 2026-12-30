"""Build and reconcile the offline viewer from saved forecasts."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from .verify import K, independent, require

PAGE = "ForecastLedger_v2_Dashboard.html"
NAMES = {
    "C0": "Matched GRU",
    "C1": "No calendar",
    "C2": "No prior season",
    "C3": "Neither seasonal input",
    "T1": "Local momentum",
    "T2": "Momentum and breadth",
    "T3": "C3 with momentum and breadth",
    "L1": "C0 with count loss",
    "L2": "T2 with count loss",
    "blend": "Conditional blend",
    "calibrated": "T2 with adjusted ranges",
    "v1": "Published GRU",
    "persistence": "No change",
    "trees": "XGBoost",
    "seasonal": "Last year",
}


def build(root, names):
    root = Path(root)
    decision = json.loads((root / "decision.json").read_text())
    m = decision["preview"]
    f = pd.read_parquet(root / "forecasts.parquet")
    y = pd.read_parquet(root / "labels.parquet")
    keep = f.block.isin(["A", "B"]) & f.model.isin([m, "v1", "persistence"])
    d = independent(f[keep].merge(y, on=K, validate="many_to_one"))
    piv = d.pivot(index=K, columns="model", values="q500").reset_index()
    pivot = piv.merge(
        d[d.model == m][K + ["y", "q025", "q975"]], on=K, validate="one_to_one"
    )
    matrix = pivot[K + ["y", "v1", m, "persistence", "q025", "q975"]].copy()
    for key in ["origin", "target_end"]:
        matrix[key] = matrix[key].dt.strftime("%Y-%m-%d")
    places = {
        k: names[k] for k in sorted(pivot.location.unique(), key=lambda k: names[k])
    }
    stats = pd.read_csv(root / "overall.csv")
    sel = pd.read_csv(root / "selection.csv")[["model", "wis", "allowed"]].rename(
        columns={"wis": "four"}
    )
    stats = stats.merge(sel, how="left", on="model", validate="one_to_one")
    bs = pd.read_csv(root / "bootstrap.csv")
    ci = bs[(bs.model == m) & (bs.length == 4)]
    pkg = dict(
        decision=decision,
        labels=NAMES,
        places=places,
        stats=json.loads(stats.to_json(orient="records")),
        ci=json.loads(ci.to_json(orient="records")),
        rows=json.loads(matrix.to_json(orient="values", double_precision=10)),
    )
    data = json.dumps(pkg, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    page = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    require(page.count("__DATA__") == 1, "Viewer template")
    dest = root / PAGE
    dest.write_text(page.replace("__DATA__", data), encoding="utf-8")
    saved = (
        dest.read_text(encoding="utf-8")
        .split('<script id="ledger" type="application/json">')[1]
        .split("</script>")[0]
    )
    rec = json.loads(saved)
    require(rec["decision"] == decision and len(rec["rows"]) == 4056, "Viewer scope")
    a = pd.DataFrame(rec["rows"], columns=matrix.columns)
    pd.testing.assert_frame_equal(a, matrix, check_dtype=False, atol=1e-8, rtol=0)
    for key in (m, "v1", "persistence"):
        line = next(r for r in rec["stats"] if r["model"] == key)
        part = d[d.model == key]
        np.testing.assert_allclose(
            [line[x] for x in ["WIS", "MAE", "cover95", "over1000"]],
            [
                part.WIS.mean(),
                abs(a.y - a[key]).mean(),
                part.cover95.mean(),
                (abs(a.y - a[key]) >= 1000 - 1e-6).sum(),
            ],
            rtol=0,
            atol=1e-8,
        )
    return dest
