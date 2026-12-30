"""Score the frozen seasonal ablation alongside the approved forecast."""

from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import torch
from . import core as c

MODEL = "recent_history"
ARM = "shadow"


def active(root, origin):
    path = Path(root) / "shadow" / "active.json"
    if not path.exists():
        return None
    cfg = json.loads(path.read_text())
    if pd.Timestamp(origin) < pd.Timestamp(cfg["from"]):
        return None
    return cfg["manifest_sha256"]


def bundle(root, sha):
    if not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Invalid study version")
    folder = Path(root) / "shadow" / sha[:12]
    meta = folder / "manifest.json"
    if c.file_digest(meta) != sha:
        raise ValueError("Study manifest changed")
    files = json.loads(meta.read_text())
    expected = {"bundle.json"} | {
        f"{seed}/{f}"
        for seed in c.SEEDS
        for f in ("weights.pt", "fit.json", "check.npy")
    }
    if set(files) != expected or any(
        c.file_digest(folder / k) != v for k, v in files.items()
    ):
        raise ValueError("Study bundle changed")
    info = json.loads((folder / "bundle.json").read_text())
    if (
        info["model"] != "C3"
        or info["seeds"] != list(c.SEEDS)
        or info["latest_label"] >= info["fit_before"]
    ):
        raise ValueError("Incorrect recipe or cutoff")
    return folder, info


def table(root, rows, sha):
    folder, info = bundle(root, sha)
    if (
        rows.empty
        or rows.origin.nunique() != 1
        or rows.origin.min() < pd.Timestamp(info["fit_before"])
    ):
        raise ValueError("Unavailable at this origin")
    if {"y", "label_vintage"} & set(rows.columns) or rows.duplicated(c.KEYS).any():
        raise ValueError("Invalid forecast inputs")
    if rows.anchor_count.isna().any() or not set(rows.location) <= set(info["places"]):
        raise ValueError("Invalid location or anchor")
    forecasts = []
    for seed in c.SEEDS:
        weights = folder / str(seed) / "weights.pt"
        fit = json.loads(weights.with_name("fit.json").read_text())
        if (
            fit["seed"] != seed
            or fit["variant"] != "C3"
            or fit["block"] != "freeze"
            or fit["weights_sha256"] != c.file_digest(weights)
        ):
            raise ValueError("Wrong research weights")
        net = c.QuantileGRU(**fit["settings"])
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        inputs = c.gru_arrays(rows, fit["transforms"])
        # Remove the two calendar terms, the prior-year level and its missing flag.
        inputs["context"][:, 3:7] = 0
        forecasts.append(
            c.to_counts(c.predict_gru(net.eval(), inputs), rows.anchor_count)
        )
    q = np.mean(forecasts, axis=0)
    if not (
        np.isfinite(q).all() and (q >= 0).all() and (np.diff(q, axis=1) >= 0).all()
    ):
        raise ValueError("Invalid study quantiles")
    result = c.forecast_table(rows, {MODEL: q})
    result["input_hash"] = [c.digest_of(["C3-1", sha, x]) for x in rows.input_hash]
    return result
