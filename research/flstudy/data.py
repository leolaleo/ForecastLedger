"""Archived Wednesday snapshots and the train/test boundary."""

from pathlib import Path
import hashlib
import shutil
from urllib.request import urlopen

import numpy as np
import pandas as pd
from . import core as c

V1 = "5324fb7c61b24e1dc74e2913a768d1289513dff7"
ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
SOURCES = {
    "time-series.parquet": (
        f"https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/{c.FROZEN_COMMIT}/target-data/time-series.parquet",
        "fef04878623e585dd971e2fc14f92af3c2bbe215b0e2b0a7d94c641b9d59d662",
    ),
    "replay.parquet": (
        f"https://raw.githubusercontent.com/leolaleo/ForecastLedger/{V1}/evaluation/replay.parquet",
        "d20259b64b89f2c55b0bc3e89bb29de8104235a305253707a3beb6f4520cda38",
    ),
}
BLOCKS = {
    "D1": ("2024-11-20", "2025-01-29"),
    "D2": ("2025-02-05", "2025-04-30"),
    "A": ("2025-11-12", "2026-01-28"),
    "B": ("2026-02-04", "2026-05-13"),
}
EXTRA = ["acceleration", "off_high", "decline_share", "decline_change"]
KEY = c.KEYS
Q = c.QCOLS


def fetch():
    INPUTS.mkdir(exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        dest = INPUTS / name
        if not dest.exists():
            part = dest.with_suffix(".part")
            with urlopen(url, timeout=90) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out)
            if c.file_digest(part) != digest:
                raise ValueError(f"Unexpected download for {name}")
            part.replace(dest)
        if c.file_digest(dest) != digest:
            raise ValueError(
                f"Incorrect snapshot in {dest}. Check the file before retrying."
            )


def panel_from(path):
    raw = c.read_table(path, c.HISTORY)
    flu = raw.loc[raw.target.eq(c.FLU) & raw.location.ne("US")].copy()
    return c.build_panel(flu)


def signals(raw):
    """Four Saturdays, oldest first. The current release supplies all four."""
    raw = np.asarray(raw, dtype=float)
    logs = np.log1p(raw)
    a, b, d = logs[-3:]
    recent = np.isfinite(b) & np.isfinite(d)
    triple = recent & np.isfinite(a)

    def others(mask, event):
        hits = (mask & event).astype(int)
        n = mask.sum() - mask.astype(int)
        share = np.divide(
            hits.sum() - hits, n, out=np.full(len(n), np.nan), where=n >= 40
        )
        return share, n

    now, n = others(recent, d < b)
    end, n3 = others(triple, d < b)
    prior, _ = others(triple, b < a)
    regime = "limited"
    if recent.sum() >= 40:
        regime = (
            "rising"
            if (d > b).sum() >= 0.75 * recent.sum()
            else "falling"
            if (d < b).sum() >= 0.75 * recent.sum()
            else "mixed"
        )
    return pd.DataFrame(
        {
            "acceleration": (d - b) - (b - a),
            "off_high": d - logs.max(axis=0),
            "decline_share": now,
            "decline_change": end - prior,
            "neighbors": n,
            "neighbors_3w": n3,
            "regime": regime,
            "latest_change": d - b,
            "prior_count": raw[-2],
        }
    )


def features(panel, origin):
    frame = c.features_for_origin(panel, origin)
    anchor = frame.anchor.iloc[0]
    dates = pd.date_range(end=anchor, periods=4, freq="7D")
    raw = c.counts_on(panel.snapshot(origin), panel.weeks, dates)
    extra = signals(raw)
    extra["location"] = panel.locations
    # Include every cross-location contributor, including its position in the array.
    shared = c.digest_of([panel.locations, hashlib.sha256(raw.tobytes()).hexdigest()])
    frame = frame.merge(extra, on="location", validate="many_to_one", sort=False)
    frame["v2_hash"] = [
        c.digest_of([shared, tag, date, h, EXTRA, vals])
        for tag, date, h, vals in zip(
            frame.input_hash, frame.origin, frame.horizon, frame[c.LAGS].values.tolist()
        )
    ]
    return frame


def prepare():
    fetch()
    panel = panel_from(INPUTS / c.HISTORY)
    frames = [features(panel, t) for t in panel.calendar.origin]
    x = pd.concat(frames, ignore_index=True)
    labels = c.assign_labels(x, panel)
    if not labels[KEY].equals(x[KEY]) or x.duplicated(KEY).any():
        raise ValueError("Broken forecast keys")
    return panel, x, labels


def split(x, labels, block):
    start, end = BLOCKS[block]
    fit = c.may_fit(x, labels, start)
    test = x.origin.between(start, end) & x.anchor_count.notna()
    return (
        x[fit].reset_index(drop=True),
        labels.loc[fit, "y"].to_numpy(),
        x[test].reset_index(drop=True),
        labels.loc[test].reset_index(drop=True),
    )


def audit(x, labels):
    v = pd.read_parquet(INPUTS / "replay.parquet")
    if len(v) != 28392 or v.duplicated(KEY + ["model"]).any():
        raise ValueError("Unexpected v1 replay")
    valid = []
    for k, (start, end) in BLOCKS.items():
        fit = c.may_fit(x, labels, start)
        mask = x.origin.between(start, end)
        valid.append(
            dict(
                block=k,
                fit_before=start,
                latest_label=labels.loc[fit, "label_vintage"].max(),
                train=int(fit.sum()),
                origins=x.origin[mask].nunique(),
                expected=int(mask.sum()),
                scored=int((mask & labels.y.notna() & x.anchor_count.notna()).sum()),
            )
        )
    counts = pd.DataFrame(valid)
    if counts.origins.tolist() != [7, 13, 11, 15] or counts.scored.sum() != 7072:
        raise ValueError(counts)
    g = v[v.model.eq("gru")].merge(
        labels[KEY + ["y", "label_vintage"]],
        on=KEY,
        validate="one_to_one",
        suffixes=("", "_rebuilt"),
    )
    if (
        len(g) != 4056
        or not g.y.eq(g.y_rebuilt).all()
        or not g.label_vintage.eq(g.label_vintage_rebuilt).all()
    ):
        raise ValueError("Inconsistent mature labels")
    cases = []
    for day in ("2025-12-17", "2025-12-31", "2026-01-07", "2026-01-14"):
        a = g[g.origin.eq(day) & g.horizon.eq(2)].merge(
            x[KEY + ["latest_change"]], on=KEY
        )
        cases.append(
            [
                int((a.latest_change < 0).sum()),
                int((a.q500 > a.anchor_count).sum()),
                int((a.y < a.anchor_count).sum()),
                int(((a.q500 - a.y).abs() < (a.anchor_count - a.y).abs()).sum()),
                round(a.q500.sum()),
                int(a.y.sum()),
            ]
        )
    if cases != [
        [7, 52, 0, 52, 23727, 42144],
        [1, 52, 45, 2, 54044, 19567],
        [18, 52, 49, 0, 63998, 16633],
        [51, 52, 43, 1, 53075, 15572],
    ]:
        raise ValueError(cases)
    return counts
