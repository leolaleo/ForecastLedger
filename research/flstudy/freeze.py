"""A separate research bundle for rehearsal. Never updates the public ledger."""

import io
import json
import tempfile
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .data import c, KEY, Q, features, V1
from .fit import task, infer, load
from .compare import blend, correction
from .verify import manifest, require


def freeze(root, panel, x, labels, cfg):
    decision = json.loads((root / "decision.json").read_text())
    selected = decision["challenger"]
    if not selected or cfg["mode"] != "full":
        return None
    folder = root / "candidate"
    folder.mkdir(exist_ok=True)
    cut = panel.calendar.origin.max()
    fit = c.may_fit(x, labels, cut)
    train = x[fit].reset_index(drop=True)
    y = labels.loc[fit, "y"].to_numpy()
    test = x[x.origin == cut].reset_index(drop=True)
    raw = "T2" if selected in ("calibrated", "blend") else selected
    for seed in cfg["seeds"]:
        fp = c.digest_of(
            [
                cfg,
                cut,
                raw,
                seed,
                train.v2_hash.tolist(),
                y.tolist(),
                test.v2_hash.tolist(),
            ]
        )
        task((folder / str(seed), "freeze", raw, seed, cfg, fp, train, y, test))
    prev = pd.read_parquet(root / "forecasts.parquet")
    moves = correction(prev[prev.model == "T2"], labels, cut)
    card = dict(
        version="research-2",
        v1=V1,
        model=selected,
        raw=raw,
        seeds=cfg["seeds"],
        fit_before=str(cut.date()),
        train_rows=len(train),
        latest_label=str(labels.loc[fit, "label_vintage"].max().date()),
        source=c.FROZEN_COMMIT,
        calibration=moves,
        baselines=c.fit_baselines(train, y),
        places=panel.locations,
        issued=False,
        role="research only",
        code=cfg["code"],
        libraries={
            k: cfg[k] for k in ["numpy", "torch", "pandas", "xgboost", "python"]
        },
    )
    c.write_json(folder / "bundle.json", card)
    manifest(folder, True)
    saved = rehearse(folder, panel, cut, root / "rehearsal")
    return saved


def predict(folder, rows):
    folder = Path(folder)
    manifest(folder)
    card = json.loads((folder / "bundle.json").read_text())
    if "y" in rows or "label_vintage" in rows:
        raise ValueError("No outcomes allowed")
    require(
        rows.origin.nunique() == 1
        and rows.origin.min() >= pd.Timestamp(card["fit_before"]),
        "Pre-fit origin",
    )
    require(
        set(zip(rows.location, rows.horizon))
        == {(l, h) for l in card["places"] for h in c.HORIZONS}
        and not rows.duplicated(KEY).any()
        and rows.anchor_count.notna().all(),
        "Incomplete origin",
    )
    torch.set_num_threads(1)
    models = [infer(*load(folder / str(s)), rows) for s in card["seeds"]]
    q = np.mean(models, axis=0)
    base = c.predict_baseline(rows, card["baselines"], "persistence")
    if card["model"] == "blend":
        q, _ = blend(rows, q, base)
    if card["model"] == "calibrated":
        bounds = c.widen(q, rows.horizon.to_numpy(), card["calibration"])
        bounds[:, 2] = q[:, 2]
        active = rows.horizon.map(
            lambda h: card["calibration"][str(h)]["active"]
        ).to_numpy()
        q[active] = bounds[active]
    require(
        np.isfinite(q).all() and (q >= 0).all() and (np.diff(q, axis=1) >= 0).all(),
        "Invalid forecast",
    )
    out = rows[KEY + ["anchor_count", "v2_hash"]].assign(
        method=card["model"], mode="rehearsal"
    )
    out[Q] = q
    return out


def record(dest, files):
    """Publish a complete, local rehearsal directory once. A retry must match."""
    dest = Path(dest)
    if dest.exists():
        require(
            {p.name: p.read_bytes() for p in dest.iterdir()} == files,
            "Conflicting rehearsal",
        )
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        for name, data in files.items():
            (tmp / name).write_bytes(data)
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def rehearse(folder, panel, origin, store):
    """Use one release and repeat from that release's archived inputs, offline."""
    origin = pd.Timestamp(origin)
    source = panel.snapshot(origin)
    mask = panel.weeks <= origin
    visible = pd.DataFrame(
        source[mask], index=panel.weeks[mask], columns=panel.locations
    )
    data = visible.to_csv(
        index_label="saturday", float_format="%.0f", lineterminator="\n"
    )
    snapshot = pd.read_csv(io.StringIO(data), index_col=0, parse_dates=True)
    calendar = panel.calendar[panel.calendar.origin == origin].reset_index(drop=True)
    isolated = c.Panel(
        calendar,
        pd.DatetimeIndex(snapshot.index),
        panel.locations,
        panel.names,
        snapshot.to_numpy(dtype=float)[None],
    )
    result = predict(folder, features(panel, origin))
    repeat = predict(folder, features(isolated, origin))
    pd.testing.assert_frame_equal(result, repeat, check_exact=True)
    files = {
        "snapshot.csv": data.encode(),
        "preview.csv": result.to_csv(index=False, lineterminator="\n").encode(),
        "model.sha256": c.file_digest(folder / "manifest.json").encode(),
    }
    dest = store / str(origin.date())
    record(dest, files)
    record(dest, files)
    return result
