"""Shared code, exported from the notebook cells that start with # shared:. Edit it in the notebook, then run: python -m forecastledger export-core."""
# settings
import hashlib
import json
import math
import os
import random
import shutil
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn
from torch.nn import functional as F

SEEDS = (17, 29, 43)
HORIZONS = (1, 2, 3)
QUANTILES = (0.025, 0.25, 0.50, 0.75, 0.975)
LOOKBACK = 12
MIN_LABEL_AGE, MAX_LABEL_AGE = 28, 42      # days between the target Saturday and the count we score against
MAX_EPOCHS, PATIENCE, BATCH_SIZE = 50, 7, 128
TREE_TRIALS = {                            # two predeclared settings, shallower first
    "depth3": {"max_depth": 3, "n_estimators": 180},
    "depth5": {"max_depth": 5, "n_estimators": 120},
}
TREE_COMMON = {"learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9,
               "min_child_weight": 10, "reg_lambda": 2.0}
MODELS = ("persistence", "seasonal", "trees", "gru")   # also the order that breaks ties
QCOLS = ["q025", "q250", "q500", "q750", "q975"]
KEYS = ["origin", "location", "horizon", "target_end"]
WEEK, DAY = pd.Timedelta(days=7), pd.Timedelta(days=1)


def digest_of(value):
    """Stable SHA-256 for anything JSON can hold."""
    text = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def file_digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str), encoding="utf8")
    temp.replace(path)


def utc_now():
    return datetime.now(timezone.utc)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# reading and checking the source files
HOSP = "target-hospital-admissions.csv"
ED = "target-ed-visits-prop.csv"
HISTORY = "time-series.parquet"
FLU = "wk inc flu hosp"

LAYOUT = {
    HOSP: {"keys": ["date", "location"], "dates": ["date"], "value": "value", "other": ["location_name", "weekly_rate"]},
    ED: {"keys": ["date", "location"], "dates": ["date"], "value": "value", "other": ["location_name"]},
    HISTORY: {"keys": ["as_of", "target", "target_end_date", "location"], "dates": ["as_of", "target_end_date"],
              "value": "observation", "other": ["location_name", "weekly_rate"]},
}


def check_table(table, kind):
    """Return a typed copy, or raise with a few offending rows."""
    rule = LAYOUT[kind]
    absent = set(rule["keys"] + rule["other"] + [rule["value"]]) - set(table.columns)
    if table.empty or absent:
        raise ValueError(f"{kind} is empty or missing columns {sorted(absent)}")
    table = table.copy()
    for field in rule["dates"]:
        table[field] = pd.to_datetime(table[field], errors="raise", format="ISO8601").dt.normalize().astype("datetime64[ns]")
    if table[rule["keys"]].isna().any().any():
        raise ValueError(f"{kind} has rows with a missing key")
    table["location"] = table["location"].astype(str).str.strip().str.zfill(2)
    odd = table.loc[~table.location.str.fullmatch(r"US|\d{2}"), "location"].unique()
    if len(odd):
        raise ValueError(f"{kind} has unknown location codes {list(odd[:5])}")
    twice = table.duplicated(rule["keys"], keep=False)
    if twice.any():
        raise ValueError(f"{kind} repeats a key\n{table.loc[twice, rule['keys']].head(4).to_string(index=False)}")

    seen = table[rule["value"]]
    share = table.target.ne(FLU) if kind == HISTORY else pd.Series(kind == ED, index=table.index)
    bad = seen.lt(0) | (share & seen.gt(1)) | (~share & seen.notna() & seen.mod(1).ne(0))
    if "weekly_rate" in table:
        bad |= table.weekly_rate.lt(0)
    if bad.any():
        raise ValueError(f"{kind} has impossible values\n{table.loc[bad].head(4).to_string(index=False)}")
    return table


def read_table(path, kind=None):
    path = Path(path)
    kind = kind or path.name
    if path.suffix == ".parquet":
        return check_table(pd.read_parquet(path), kind)
    return check_table(pd.read_csv(path, dtype={"location": "string"}), kind)

# downloading
import subprocess
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO = "cdcepi/FluSight-forecast-hub"
FROZEN_COMMIT = "6757d7b6ea547088133c1ee5708bcd7cc43d29d0"
FROZEN_SHA256 = {
    HOSP: "93a90095966c8d8123abcb3202bc94724ab3b1a9494d11e63ca95a4368c74478",
    ED: "5fc9d1dc96845c8c3a880cb0439c12fc92a64d6d73aa54f28426a21c01b63bb0",
    HISTORY: "fef04878623e585dd971e2fc14f92af3c2bbe215b0e2b0a7d94c641b9d59d662",
}


def get_bytes(url, attempts=3, timeout=60):
    """Download with retries. A 404 is final. HTML and short reads are rejected."""
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"User-Agent": "ForecastLedger notebook"})
            with urlopen(request, timeout=timeout) as reply:
                body, length = reply.read(), reply.headers.get("Content-Length")
                if length and reply.headers.get("Content-Encoding") is None and len(body) != int(length):
                    raise ConnectionError(f"Expected {length} bytes and received {len(body)}")
            if body.lstrip()[:15].lower().startswith((b"<!doctype", b"<html")):
                raise ValueError(f"{url} returned a web page instead of data")
            return body
        except HTTPError as error:
            if error.code == 404 or attempt == attempts - 1:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
        time.sleep(2 ** attempt)


def resolve_latest():
    """Commit at the tip of main. Asks git first, because the GitHub API limits anonymous requests."""
    try:
        reply = subprocess.run(["git", "ls-remote", f"https://github.com/{REPO}", "refs/heads/main"], capture_output=True, text=True, timeout=40, check=True).stdout
        if len(reply.split()[0]) == 40:
            return reply.split()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        pass
    return json.loads(get_bytes(f"https://api.github.com/repos/{REPO}/commits/main", timeout=30))["sha"]


def fetch_file(commit, name, folder, expected=None, refresh=False):
    """Return (path, url, received_at, came_from_cache) for one verified file."""
    path = folder / name
    receipt = folder / (name + ".receipt.json")
    if path.exists() and receipt.exists() and not refresh:
        note = json.loads(receipt.read_text())
        if file_digest(path) == (expected or note["sha256"]):
            return path, note["url"], note["received_at"], True
        print(f"{name} in the cache does not match its digest, downloading again")
    problems = []
    for url in (f"https://raw.githubusercontent.com/{REPO}/{commit}/target-data/{name}",
                f"https://github.com/{REPO}/raw/{commit}/target-data/{name}"):
        try:
            body = get_bytes(url)
        except HTTPError as error:
            if error.code == 404:
                raise FileNotFoundError(name) from error
            problems.append(f"{url}: {error}")
            continue
        except (URLError, TimeoutError, ConnectionError, ValueError) as error:
            problems.append(f"{url}: {error}")
            continue
        digest = hashlib.sha256(body).hexdigest()
        if expected and digest != expected:
            problems.append(f"{url}: digest {digest[:12]} differs from the pinned {expected[:12]}")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(name + ".part")
        temp.write_bytes(body)
        temp.replace(path)
        received = utc_now().isoformat(timespec="seconds")
        write_json(receipt, {"url": url, "received_at": received, "sha256": digest, "bytes": len(body)})
        return path, url, received, False
    raise ConnectionError(f"Could not get a verified copy of {name}\n" + "\n".join(problems))

# release calendar
LAST_SATURDAY_LABEL = pd.Timestamp("2025-07-05")


def nominal_origin(label):
    label = pd.Timestamp(label)
    if label.weekday() == 5 and label <= LAST_SATURDAY_LABEL:
        return label + 4 * DAY
    if label.weekday() == 2 and label > LAST_SATURDAY_LABEL:
        return label
    raise ValueError(f"Unexpected release label {label.date()} ({label.day_name()})")


def release_calendar(flu):
    """One row per snapshot. Refuses labels, collisions or snapshots that do not fit the convention."""
    newest_week = flu.groupby("as_of").target_end_date.max().sort_index()
    table = pd.DataFrame({"source_as_of": newest_week.index, "newest_week": newest_week.to_numpy()})
    table["origin"] = [nominal_origin(label) for label in table.source_as_of]
    if table.origin.duplicated().any() or not table.origin.is_monotonic_increasing:
        raise ValueError("Two release labels map to the same Wednesday")
    table["reference_date"] = table.origin + 3 * DAY
    table["anchor"] = table.origin - 4 * DAY
    off = table.loc[table.newest_week.ne(table.anchor)]
    if len(off):
        raise ValueError(f"Snapshots whose newest week is not the previous Saturday\n{off.head(4).to_string(index=False)}")
    table["days_since_previous"] = table.origin.diff().dt.days
    return table


@dataclass
class Panel:
    """Every admissions snapshot in one array. Axes are release, week, location. NaN means missing."""
    calendar: pd.DataFrame
    weeks: pd.DatetimeIndex
    locations: list
    names: dict
    values: np.ndarray

    def row(self, origin):
        hit = np.flatnonzero(self.calendar.origin.eq(pd.Timestamp(origin)))
        if len(hit) != 1:
            raise KeyError(f"No release for {pd.Timestamp(origin).date()}")
        return int(hit[0])

    def snapshot(self, origin):
        return self.values[self.row(origin)]

    def through(self, date):
        """The panel as it stood on a date. Later releases are removed."""
        keep = self.calendar.origin.le(pd.Timestamp(date)).to_numpy()
        return Panel(self.calendar.loc[keep].reset_index(drop=True), self.weeks, self.locations, self.names, self.values[keep])


def build_panel(flu, locations=None):
    flu = flu if locations is None else flu.loc[flu.location.isin(locations)]
    if flu.location.eq("US").any():
        raise ValueError("The national total does not belong in the place panel")
    calendar = release_calendar(flu)
    weeks = pd.date_range(flu.target_end_date.min(), flu.target_end_date.max(), freq="7D")   # gaps stay as empty columns
    codes = sorted(flu.location.unique())
    values = np.full((len(calendar), len(weeks), len(codes)), np.nan)
    where = (pd.Index(calendar.source_as_of).get_indexer(flu.as_of), weeks.get_indexer(flu.target_end_date),
             pd.Index(codes).get_indexer(flu.location))
    if min(w.min() for w in where) < 0:
        raise ValueError("A measurement does not fall on the Saturday calendar")
    values[where] = flu.observation.to_numpy(dtype=float)
    names = flu.drop_duplicates("location").set_index("location").location_name.to_dict()
    return Panel(calendar, weeks, codes, names, values)

# outcome labels
def assign_labels(keys, panel, window=(MIN_LABEL_AGE, MAX_LABEL_AGE)):
    """Look up outcomes for forecast keys. Uses only the releases contained in `panel`."""
    releases = pd.DatetimeIndex(panel.calendar.origin)
    known_through = releases.max()
    column = {code: i for i, code in enumerate(panel.locations)}
    answers = {}
    for target in keys.target_end.unique():
        target = pd.Timestamp(target)
        first, last = target + window[0] * DAY, target + window[1] * DAY
        hits = releases[(releases >= first) & (releases <= last)]
        if len(hits):
            counts = panel.snapshot(hits[0])[panel.weeks.get_loc(target)]
            answers[target] = (hits[0], counts, None)
        else:
            answers[target] = (pd.NaT, None, "unavailable" if known_through > last else "pending")

    out = keys[KEYS].copy()
    vintage, y, status = [], [], []
    for target, code in zip(keys.target_end, keys.location):
        released, counts, waiting = answers[pd.Timestamp(target)]
        value = np.nan if counts is None else counts[column[code]]
        vintage.append(released)
        y.append(value)
        status.append(waiting or ("missing" if np.isnan(value) else "observed"))
    out["label_vintage"] = pd.to_datetime(vintage).astype("datetime64[ns]")
    out["label_age"] = (out.label_vintage - out.target_end).dt.days
    out["y"], out["label_status"] = np.array(y, dtype=float), status
    return out


def may_fit(samples, labels, boundary):
    """Rows whose forecast date and answer were both known before a refit on `boundary`."""
    boundary = pd.Timestamp(boundary)
    return (samples.origin.lt(boundary) & labels.label_vintage.lt(boundary)
            & samples.anchor_count.notna() & labels.y.notna()).to_numpy()

# features
LAGS = [f"log_lag_{k:02d}" for k in range(LOOKBACK - 1, -1, -1)]        # oldest first, lag 00 is the last visible week
FLAGS = [f"missing_{k:02d}" for k in range(LOOKBACK - 1, -1, -1)]
TREND = ["change_1w", "change_4w", "mean_4w", "mean_8w", "spread_4w", "slope_4w"]
SEASON = ["log_season", "season_missing", "season_gap"]
CLOCK = ["year_sin", "year_cos", "horizon_weeks"]
NUMERIC = LAGS + FLAGS + TREND + SEASON + CLOCK
LINEAGE = ["source_as_of", "reference_date", "anchor", "season_week", "anchor_count", "season_count", "season_base",
           "lags_missing", "input_hash"]


def counts_on(view, weeks, dates):
    """Rows of `view` for exact dates. A date outside the calendar gives missing values."""
    found = weeks.get_indexer(pd.DatetimeIndex(dates))
    out = np.full((len(found), view.shape[1]), np.nan)
    out[found >= 0] = view[found[found >= 0]]
    return out


def trend_table(logs):
    """logs has one row per lag (oldest first) and one column per place."""
    last4 = logs[-4:]
    step = np.arange(4) - 1.5
    return {"change_1w": logs[-1] - logs[-2], "change_4w": logs[-1] - logs[-5], "mean_4w": last4.mean(axis=0),
            "mean_8w": logs[-8:].mean(axis=0), "spread_4w": last4.std(axis=0), "slope_4w": step @ last4 / (step @ step)}


def features_for_origin(panel, origin, later_release=None):
    """Forecast keys, lineage and model inputs for one Wednesday.

    later_release swaps in revised counts for the same weeks. It exists for the diagnostic in section 12 only.
    """
    origin = pd.Timestamp(origin)
    release = panel.calendar.iloc[panel.row(origin)]
    visible = panel.weeks <= release.anchor
    view, weeks = panel.snapshot(origin), panel.weeks[visible]
    if np.isfinite(view[~visible]).any():
        raise ValueError(f"The release of {origin.date()} contains weeks after {release.anchor.date()}")
    view = view[visible]
    if later_release is not None:
        revised = panel.snapshot(later_release)[visible]
        view = np.where(np.isnan(view) | np.isnan(revised), view, revised)   # original gaps stay gaps

    lag_weeks = [release.anchor - k * WEEK for k in range(LOOKBACK - 1, -1, -1)]
    raw = counts_on(view, weeks, lag_weeks)
    carried = counts_on(pd.DataFrame(view).ffill().to_numpy(), weeks, lag_weeks)
    logs = np.where(np.isnan(carried), 0.0, np.log1p(carried))
    anchor_count = raw[-1]
    shared = {**dict(zip(LAGS, logs)), **dict(zip(FLAGS, np.isnan(raw).astype(float))), **trend_table(logs)}

    parts = []
    for h in HORIZONS:
        target_end = release.reference_date + h * WEEK
        season_week = target_end - 364 * DAY
        season = counts_on(view, weeks, [season_week])[0]
        season_base = np.where(np.isnan(season), anchor_count, season)
        log_season = np.log1p(np.where(np.isnan(season_base), 0.0, season_base))
        angle = 2 * np.pi * (target_end.dayofyear - 1) / 365.25
        parts.append(pd.DataFrame({
            "origin": origin, "location": panel.locations, "horizon": h, "target_end": target_end,
            "source_as_of": release.source_as_of, "reference_date": release.reference_date, "anchor": release.anchor,
            "season_week": season_week, "anchor_count": anchor_count, "season_count": season, "season_base": season_base,
            "lags_missing": np.isnan(raw).sum(axis=0),
            "input_hash": [hashlib.sha256(np.append(raw[:, j], season[j]).tobytes()).hexdigest()[:16] for j in range(raw.shape[1])],
            **shared, "log_season": log_season, "season_missing": np.isnan(season).astype(float),
            "season_gap": log_season - logs[-1], "year_sin": np.sin(angle), "year_cos": np.cos(angle), "horizon_weeks": float(h)}))
    return pd.concat(parts, ignore_index=True)


def build_samples(panel, origins=None, later_release=None):
    origins = panel.calendar.origin if origins is None else origins
    return pd.concat([features_for_origin(panel, o, later_release) for o in origins], ignore_index=True)

# transforms
def fit_transforms(train):
    """Learn scaling and the place list from training rows only."""
    seen = train[FLAGS].to_numpy() == 0
    logs = train[LAGS].to_numpy()[seen]
    return {"locations": sorted(train.location.unique()), "log_mean": float(logs.mean()), "log_sd": float(max(logs.std(), 1e-6)),
            "numeric": list(NUMERIC), "lookback": LOOKBACK, "horizons": list(HORIZONS), "quantiles": list(QUANTILES)}


def tree_columns(transforms):
    return transforms["numeric"] + [f"loc_{c}" for c in transforms["locations"]] + ["loc_unknown"]


def tree_matrix(rows, transforms):
    codes = pd.Index(transforms["locations"]).get_indexer(rows.location)
    onehot = np.zeros((len(rows), len(transforms["locations"]) + 1))
    onehot[np.arange(len(rows)), codes] = 1                    # an unseen code is -1, which lands in the unknown column
    x = np.hstack([rows[transforms["numeric"]].to_numpy(dtype=float), onehot]).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Tree inputs contain missing or infinite values")
    return x


def gru_arrays(rows, transforms):
    """Sequence (B, 12, 3), location index (B,) with 0 for unknown, and context (B, 8)."""
    mean, sd = transforms["log_mean"], transforms["log_sd"]
    logs = rows[LAGS].to_numpy(dtype=float)
    change = np.diff(logs, axis=1, prepend=logs[:, :1])        # first step of the window has no predecessor, so zero
    sequence = np.stack([(logs - mean) / sd, change / sd, rows[FLAGS].to_numpy(dtype=float)], axis=2)
    location = pd.Index(transforms["locations"]).get_indexer(rows.location) + 1
    horizon = (rows.horizon.to_numpy()[:, None] == np.array(transforms["horizons"])).astype(float)
    context = np.column_stack([horizon, rows.year_sin, rows.year_cos, (rows.log_season - mean) / sd,
                               rows.season_missing, (np.log1p(rows.anchor_count) - mean) / sd])
    out = {"sequence": sequence.astype(np.float32), "location": location.astype(np.int64), "context": context.astype(np.float32)}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("GRU inputs contain missing or infinite values")
    return out


def log_change(y, anchor):
    return np.log1p(np.asarray(y, dtype=float)) - np.log1p(np.asarray(anchor, dtype=float))


def to_counts(z, anchor):
    counts = np.maximum(0.0, np.expm1(np.log1p(np.asarray(anchor, dtype=float))[:, None] + np.asarray(z, dtype=float)))
    if not np.isfinite(counts).all():
        raise FloatingPointError("A forecast is not finite")
    return counts

# scoring
Q = np.array(QUANTILES)


def interval_score(y, low, high, alpha):
    return (high - low) + 2 / alpha * np.maximum(low - y, 0) + 2 / alpha * np.maximum(y - high, 0)


def weighted_interval_score(y, q):
    y, q = np.asarray(y, dtype=float), np.asarray(q, dtype=float)
    return (0.5 * np.abs(y - q[:, 2]) + 0.25 * interval_score(y, q[:, 1], q[:, 3], 0.50)
            + 0.025 * interval_score(y, q[:, 0], q[:, 4], 0.05)) / 2.5


def pinball_wis(y, q):
    """The same score written as twice the average quantile loss. Used as a cross-check."""
    error = np.asarray(y, dtype=float)[:, None] - np.asarray(q, dtype=float)
    return 2 * np.maximum(Q * error, (Q - 1) * error).mean(axis=1)


def score_rows(y, q):
    y, q = np.asarray(y, dtype=float), np.asarray(q, dtype=float)
    return pd.DataFrame({"wis": weighted_interval_score(y, q), "abs_error": np.abs(q[:, 2] - y), "error": q[:, 2] - y,
                         "in_50": (y >= q[:, 1]) & (y <= q[:, 3]), "in_95": (y >= q[:, 0]) & (y <= q[:, 4]),
                         "width_50": q[:, 3] - q[:, 1], "width_95": q[:, 4] - q[:, 0]})

# simple rules
BASE_COLUMN = {"persistence": "anchor_count", "seasonal": "season_base"}
MIN_RESIDUALS = 30


def fit_baselines(train, y):
    """Quantile offsets on the log scale, one set per rule and horizon, pooled over places."""
    fitted = {}
    for model, column in BASE_COLUMN.items():
        fitted[model] = {}
        for h in HORIZONS:
            rows = train.horizon.eq(h).to_numpy()
            errors = np.log1p(np.asarray(y, dtype=float)[rows]) - np.log1p(train.loc[rows, column].to_numpy(dtype=float))
            offset = None
            if len(errors) >= MIN_RESIDUALS:
                offset = np.quantile(errors, QUANTILES, method="linear")
                offset[:2] = np.minimum(offset[:2], 0.0)
                offset[2] = 0.0                                  # the median stays exactly on the rule
                offset[3:] = np.maximum(offset[3:], 0.0)
                offset = offset.tolist()
            fitted[model][str(h)] = {"offset": offset, "residuals": int(len(errors))}
    return fitted


def predict_baseline(rows, fitted, model):
    out = np.empty((len(rows), len(QUANTILES)))
    base = rows[BASE_COLUMN[model]].to_numpy(dtype=float)
    for h in rows.horizon.unique():
        entry = fitted[model][str(h)]
        if entry["offset"] is None:
            raise ValueError(f"No interval for {model} at horizon {h}. Only {entry['residuals']} training errors, {MIN_RESIDUALS} needed")
        pick = rows.horizon.eq(h).to_numpy()
        out[pick] = np.maximum(0.0, np.expm1(np.log1p(base[pick])[:, None] + np.array(entry["offset"], dtype=float)))
    return out

# quantile trees
def fit_trees(train, y, transforms, settings, common, seed, threads=2):
    """One booster per quantile, predicting the log change from the last visible count."""
    x, z = tree_matrix(train, transforms), log_change(y, train.anchor_count)
    boosters = []
    for q in QUANTILES:
        model = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, tree_method="hist", device="cpu",
                                 random_state=seed, n_jobs=threads, **settings, **common)
        model.fit(x, z)
        booster = model.get_booster()
        booster.feature_names = tree_columns(transforms)
        if booster.num_boosted_rounds() != settings["n_estimators"]:
            raise RuntimeError("XGBoost returned fewer trees than requested")
        boosters.append(booster)
    return boosters


def predict_trees(boosters, rows, transforms):
    """Ordered log changes, plus a flag for rows whose raw quantiles crossed."""
    data = xgb.DMatrix(tree_matrix(rows, transforms), feature_names=tree_columns(transforms))
    raw = np.column_stack([b.predict(data) for b in boosters]).astype(float)
    return np.sort(raw, axis=1), (np.diff(raw, axis=1) < 0).any(axis=1)

# GRU
class QuantileGRU(nn.Module):
    def __init__(self, n_locations, context_size, hidden=32, embedding=4, dropout=0.10):
        super().__init__()
        self.settings = {"n_locations": n_locations, "context_size": context_size, "hidden": hidden, "embedding": embedding, "dropout": dropout}
        self.gru = nn.GRU(3, hidden, batch_first=True)
        self.place = nn.Embedding(n_locations + 1, embedding)            # index 0 is reserved for an unknown place
        self.head = nn.Sequential(nn.Linear(hidden + embedding + context_size, 32), nn.SiLU(), nn.Dropout(dropout), nn.Linear(32, 5))

    def forward(self, sequence, location, context):
        _, last = self.gru(sequence)
        m, a, b, c, d = self.head(torch.cat([last[-1], self.place(location), context], dim=1)).unbind(dim=1)
        low, high = m - F.softplus(a), m + F.softplus(c)
        return torch.stack([low - F.softplus(b), low, m, high, high + F.softplus(d)], dim=1)


def pinball_loss(z, target):
    q = z.new_tensor(QUANTILES).view(1, -1)
    error = target.reshape(-1, 1) - z
    return torch.maximum(q * error, (q - 1.0) * error).mean()


@torch.inference_mode()
def predict_gru(model, arrays):
    """Log changes as float64. Inference runs on the CPU so a saved model behaves the same everywhere."""
    model = model.to("cpu").eval()
    z = model(*(torch.from_numpy(arrays[k]) for k in ("sequence", "location", "context")))
    return z.double().numpy()

# model bundle
def predict_block(bundle, rows):
    """Quantile counts for every model in the bundle. Outcomes are refused on purpose."""
    if {"y", "label_vintage"} & set(rows.columns):
        raise ValueError("Forecast inputs must not contain outcomes")
    if rows.anchor_count.isna().any():
        raise ValueError("Cannot forecast a place whose last count is missing")
    out = {name: predict_baseline(rows, bundle["baselines"], name) for name in BASE_COLUMN}
    z, crossed = predict_trees(bundle["trees"], rows, bundle["transforms"])
    out["trees"] = to_counts(z, rows.anchor_count)
    arrays = gru_arrays(rows, bundle["transforms"])
    for seed, model in bundle["gru"].items():
        out[f"gru_seed_{seed}"] = to_counts(predict_gru(model, arrays), rows.anchor_count)
    out["gru"] = np.mean([out[f"gru_seed_{s}"] for s in bundle["gru"]], axis=0)
    if any((np.diff(q, axis=1) < 0).any() for q in out.values()):
        raise ValueError("A forecast has quantiles out of order")
    return out, crossed


def save_bundle(bundle, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "bundle.json", {k: bundle[k] for k in ("name", "fit_before", "fit_rows", "selected", "challenger", "tree_trial", "gru_epochs")})
    write_json(folder / "gru_settings.json", next(iter(bundle["gru"].values())).settings)
    write_json(folder / "transforms.json", bundle["transforms"])
    write_json(folder / "baselines.json", bundle["baselines"])
    for q, booster in zip(QCOLS, bundle["trees"]):
        booster.save_model(folder / f"trees_{q}.ubj")
    for seed, model in bundle["gru"].items():
        torch.save(model.state_dict(), folder / f"gru_seed_{seed}.pt")
    write_json(folder / "files.json", {p.name: file_digest(p) for p in sorted(folder.iterdir()) if p.name != "files.json"})


def check_bundle(folder):
    """A bundle must hold exactly the files it was saved with, unchanged, including every seed and quantile."""
    folder = Path(folder)
    listed = json.loads((folder / "files.json").read_text())
    present = {p.name for p in folder.iterdir()} - {"files.json"}
    seeds = json.loads((folder / "bundle.json").read_text())["gru_epochs"] if "bundle.json" in present else {}
    needed = {"bundle.json", "transforms.json", "baselines.json", "gru_settings.json"} | {f"trees_{q}.ubj" for q in QCOLS} | {f"gru_seed_{s}.pt" for s in seeds}
    if present != set(listed) or present != needed or not seeds:
        raise ValueError(f"Bundle {folder.name} is incomplete. Missing {sorted((needed | set(listed)) - present)}, unexpected {sorted(present - (needed & set(listed)))}")
    changed = [name for name, digest in listed.items() if file_digest(folder / name) != digest]
    if changed:
        raise ValueError(f"Bundle {folder.name} has changed files {changed}")


def load_bundle(folder):
    folder = Path(folder)
    check_bundle(folder)
    read = lambda name: json.loads((folder / name).read_text())
    bundle = {**read("bundle.json"), "transforms": read("transforms.json"), "baselines": read("baselines.json"), "gru": {}}
    bundle["trees"] = [xgb.Booster(model_file=str(folder / f"trees_{q}.ubj")) for q in QCOLS]
    for path in sorted(folder.glob("gru_seed_*.pt")):
        model = QuantileGRU(**read("gru_settings.json"))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        bundle["gru"][int(path.stem.rsplit("_", 1)[1])] = model.eval()
    return bundle


def bundle_version(folder):
    """Identity of a saved model, taken from the digests of its files."""
    return digest_of(json.loads((Path(folder) / "files.json").read_text()))[:12]


def forecast_table(rows, predictions):
    """Long table with one line per key and model."""
    parts = []
    for model, q in predictions.items():
        part = rows[KEYS + LINEAGE].copy()
        part["model"] = model
        part[QCOLS] = q
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def score_predictions(predictions, labels, models=MODELS):
    """Join forecasts to outcomes by key. Every required model must cover the same keys, or this fails."""
    wanted = predictions.loc[predictions.model.isin(models)]
    if wanted.duplicated(KEYS + ["model"]).any():
        raise ValueError("Duplicate forecasts")
    covered = wanted.groupby(KEYS).model.nunique()
    if covered.ne(len(models)).any() or len(wanted) != len(covered) * len(models):
        raise ValueError(f"{int(covered.ne(len(models)).sum())} keys lack a forecast from every model")
    joined = wanted.merge(labels, on=KEYS, how="left", validate="many_to_one")
    if joined.label_status.isna().any():
        raise ValueError("Some forecasts have no label record")
    open_rows = joined.loc[joined.label_status.ne("observed")]
    scored = joined.loc[joined.label_status.eq("observed")].reset_index(drop=True)
    return pd.concat([scored, score_rows(scored.y, scored[QCOLS])], axis=1), open_rows

# candidate corrections
CANDIDATES = ("wider", "mix")
SIDES = {"q025": (-1, 0.975), "q250": (-1, 0.75), "q750": (1, 0.75), "q975": (1, 0.975)}       # direction to move, share to cover


def fit_range_correction(forecasts, outcomes, boundary):
    """How far to move each end, on the log scale. Uses only answers published before `boundary`."""
    known = forecasts.merge(outcomes, on=KEYS, validate="one_to_one")
    known = known.loc[known.origin.lt(boundary) & known.label_vintage.lt(boundary) & known.y.notna()]
    moves = {}
    for h, part in known.groupby("horizon"):
        moves[str(h)] = {"rows": len(part), "dates": int(part.origin.nunique())}
        for q, (direction, share) in SIDES.items():
            overshoot = np.sort(direction * (np.log1p(part.y) - np.log1p(part[q])))
            place = min(len(part), math.ceil((len(part) + 1) * share)) - 1
            moves[str(h)][q] = max(0.0, float(overshoot[place]))                               # ranges can only grow
    return moves


def widen(q, horizons, moves):
    logs = np.log1p(np.asarray(q, dtype=float))
    for name, (direction, _) in SIDES.items():
        logs[:, QCOLS.index(name)] += direction * np.array([moves[str(h)][name] for h in horizons])
    logs[:, 0], logs[:, 4] = logs[:, :2].min(axis=1), logs[:, 3:].max(axis=1)
    return np.maximum(np.expm1(logs), 0.0)


def candidate_forecasts(table, moves, selected, partner):
    """The two unproven variants, built from a normal forecast table."""
    base = table.loc[table.model.eq(selected)].sort_values(KEYS).reset_index(drop=True)
    other = table.loc[table.model.eq(partner)].sort_values(KEYS).reset_index(drop=True)
    if not base[KEYS].equals(other[KEYS]):
        raise ValueError("The two methods do not cover the same keys")
    wider, mix = base.assign(model="wider"), base.assign(model="mix")
    wider[QCOLS] = widen(base[QCOLS], base.horizon, moves)
    mix[QCOLS] = (base[QCOLS].to_numpy() + other[QCOLS].to_numpy()) / 2
    return pd.concat([wider, mix], ignore_index=True)

# ledger
LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, mode TEXT NOT NULL, source_commit TEXT, config_digest TEXT, started_at TEXT, environment TEXT,
  fit_before TEXT, champion TEXT, model_versions TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS forecasts (
  forecast_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, mode TEXT NOT NULL, arm TEXT NOT NULL, origin TEXT NOT NULL,
  issued_at TEXT, reference_date TEXT NOT NULL, target_end TEXT NOT NULL, horizon INTEGER NOT NULL, location TEXT NOT NULL,
  model TEXT NOT NULL, model_version TEXT NOT NULL, is_champion INTEGER NOT NULL, input_vintage TEXT NOT NULL, input_hash TEXT NOT NULL,
  q025 REAL NOT NULL, q250 REAL NOT NULL, q500 REAL NOT NULL, q750 REAL NOT NULL, q975 REAL NOT NULL,
  UNIQUE (mode, arm, origin, location, horizon, model, model_version),
  CHECK (0 <= q025 AND q025 <= q250 AND q250 <= q500 AND q500 <= q750 AND q750 <= q975));
CREATE UNIQUE INDEX IF NOT EXISTS one_champion ON forecasts (mode, arm, origin, location, horizon) WHERE is_champion = 1;
CREATE TABLE IF NOT EXISTS outcomes (
  outcome_id TEXT PRIMARY KEY, location TEXT NOT NULL, target_end TEXT NOT NULL, label_policy TEXT NOT NULL, label_vintage TEXT,
  status TEXT NOT NULL, y REAL, source_commit TEXT, received_at TEXT, settled_order INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS scores (
  forecast_id TEXT NOT NULL REFERENCES forecasts, outcome_id TEXT NOT NULL REFERENCES outcomes, score_version TEXT NOT NULL,
  wis REAL, abs_error REAL, in_50 INTEGER, in_95 INTEGER, width_50 REAL, width_95 REAL, PRIMARY KEY (forecast_id, outcome_id, score_version));
CREATE TABLE IF NOT EXISTS events (
  event_id INTEGER PRIMARY KEY, run_id TEXT, check_name TEXT, observed TEXT, severity TEXT, action TEXT, at TEXT);
CREATE TABLE IF NOT EXISTS rejected (
  rejection_id INTEGER PRIMARY KEY, forecast_id TEXT NOT NULL, run_id TEXT NOT NULL, mode TEXT, arm TEXT, origin TEXT, target_end TEXT, horizon INTEGER,
  location TEXT, model TEXT, model_version TEXT, q025 REAL, q250 REAL, q500 REAL, q750 REAL, q975 REAL, reason TEXT, rejected_at TEXT);
CREATE TRIGGER IF NOT EXISTS forecasts_never_replaced BEFORE INSERT ON forecasts
  WHEN EXISTS (SELECT 1 FROM forecasts WHERE forecast_id = NEW.forecast_id)
    OR EXISTS (SELECT 1 FROM forecasts WHERE mode = NEW.mode AND arm = NEW.arm AND origin = NEW.origin AND location = NEW.location
               AND horizon = NEW.horizon AND model = NEW.model AND model_version = NEW.model_version)
    OR (NEW.is_champion = 1 AND EXISTS (SELECT 1 FROM forecasts WHERE is_champion = 1 AND mode = NEW.mode AND arm = NEW.arm AND origin = NEW.origin
                                        AND location = NEW.location AND horizon = NEW.horizon))
  BEGIN SELECT RAISE(ABORT, 'this forecast is already on record'); END;
CREATE TRIGGER IF NOT EXISTS outcomes_never_replaced BEFORE INSERT ON outcomes WHEN EXISTS (SELECT 1 FROM outcomes WHERE outcome_id = NEW.outcome_id)
  BEGIN SELECT RAISE(IGNORE); END;
CREATE TRIGGER IF NOT EXISTS scores_never_replaced BEFORE INSERT ON scores
  WHEN EXISTS (SELECT 1 FROM scores WHERE forecast_id = NEW.forecast_id AND outcome_id = NEW.outcome_id AND score_version = NEW.score_version)
  BEGIN SELECT RAISE(IGNORE); END;
""" + "".join(f"""
CREATE TRIGGER IF NOT EXISTS {table}_no_{action.lower()} BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT, '{table} is append only'); END;"""
              for table in ("forecasts", "outcomes", "scores", "events", "rejected") for action in ("UPDATE", "DELETE")) + """
CREATE VIEW IF NOT EXISTS forecast_status AS
  WITH official AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY location, target_end ORDER BY settled_order, outcome_id) AS place FROM outcomes)
  SELECT f.*, o.label_vintage, o.y, s.wis, s.abs_error, s.in_50, s.in_95,
         CASE WHEN o.outcome_id IS NULL THEN 'pending' WHEN o.status = 'observed' THEN 'scored' ELSE o.status END AS status
  FROM forecasts f LEFT JOIN official o ON o.location = f.location AND o.target_end = f.target_end AND o.place = 1
  LEFT JOIN scores s ON s.forecast_id = f.forecast_id AND s.outcome_id = o.outcome_id;
CREATE VIEW IF NOT EXISTS status_counts AS
  SELECT mode, arm, origin, model, is_champion, status, COUNT(*) AS forecasts FROM forecast_status GROUP BY 1, 2, 3, 4, 5, 6
  UNION ALL SELECT mode, arm, origin, model, NULL, 'rejected', COUNT(*) FROM rejected GROUP BY 1, 2, 3, 4;
"""
ISSUE_KEY = ["mode", "arm", "origin", "location", "horizon", "model", "model_version"]
FORECAST_FIELDS = ["forecast_id", "run_id", "mode", "arm", "origin", "issued_at", "reference_date", "target_end", "horizon", "location", "model",
                   "model_version", "is_champion", "input_vintage", "input_hash"] + QCOLS
SCORE_VERSION = "wis-5q-v1"


class LedgerConflict(RuntimeError):
    pass


def open_ledger(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    store = sqlite3.connect(path)
    store.execute("PRAGMA foreign_keys = ON")
    store.execute("PRAGMA recursive_triggers = ON")         # REPLACE deletes the old row, and this makes the delete guard see it
    store.executescript(LEDGER_SCHEMA)
    return store


def log_event(store, run_id, check_name, observed, severity, action):
    with store:
        store.execute("INSERT INTO events (run_id, check_name, observed, severity, action, at) VALUES (?, ?, ?, ?, ?, ?)",
                      (run_id, check_name, str(observed), severity, action, utc_now().isoformat(timespec="seconds")))


def day_text(values):
    return pd.to_datetime(values).dt.strftime("%Y-%m-%d")


def ledger_rows(table, run_id, mode, model_version, champion, arm="original", issued_at=None):
    """Turn a forecast table into ledger rows with stable identifiers."""
    rows = pd.DataFrame({"run_id": run_id, "mode": mode, "arm": arm, "origin": day_text(table.origin), "issued_at": issued_at,
                         "reference_date": day_text(table.reference_date), "target_end": day_text(table.target_end), "horizon": table.horizon.astype(int),
                         "location": table.location.astype(str), "model": table.model.astype(str), "model_version": model_version,
                         "is_champion": table.model.eq(champion).astype(int), "input_vintage": day_text(table.source_as_of), "input_hash": table.input_hash})
    rows[QCOLS] = table[QCOLS].to_numpy(dtype=float)
    rows["forecast_id"] = [hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:20] for key in rows[ISSUE_KEY].itertuples(index=False)]
    return rows[FORECAST_FIELDS]


def same_forecast(old, row):
    """Same inputs and the same numbers, up to the rounding that differs between processors."""
    return old[0] == row.input_hash and all(math.isclose(a, getattr(row, q), rel_tol=1e-5, abs_tol=1e-3) for a, q in zip(old[1:], QCOLS))


def append_forecasts(rows, store):
    """Insert new rows in one transaction. Identical rows are skipped, conflicting rows stop everything."""
    rows = rows.astype(object).where(rows.notna(), None)
    held = {r[0]: r[1:] for r in store.execute("SELECT forecast_id, input_hash, q025, q250, q500, q750, q975 FROM forecasts")}
    champions = {r[:5]: r[5] for r in store.execute("SELECT mode, arm, origin, location, horizon, forecast_id FROM forecasts WHERE is_champion = 1")}
    fresh, refused = [], []
    for row in rows.itertuples(index=False):
        old = held.get(row.forecast_id)
        rival = champions.get((row.mode, row.arm, row.origin, row.location, row.horizon)) if row.is_champion else None
        if old is not None and not same_forecast(old, row):
            refused.append((row, "different numbers under an issued key"))
        elif rival not in (None, row.forecast_id):
            refused.append((row, "another champion is already on record"))
        elif old is None:
            fresh.append(tuple(row))
    if refused:
        now = utc_now().isoformat(timespec="seconds")
        with store:
            store.executemany(f"INSERT INTO rejected (forecast_id, run_id, mode, arm, origin, target_end, horizon, location, model, model_version, {', '.join(QCOLS)}, reason, rejected_at) VALUES ({', '.join('?' * 17)})",
                              [(r.forecast_id, r.run_id, r.mode, r.arm, r.origin, r.target_end, r.horizon, r.location, r.model, r.model_version, *(getattr(r, q) for q in QCOLS), why, now) for r, why in refused])
        problem = f"{len(refused)} forecasts refused, {refused[0][1]}"
        log_event(store, rows.run_id.iloc[0], "ledger conflict", problem, "error", "nothing issued")
        raise LedgerConflict(problem)
    with store:
        store.executemany(f"INSERT INTO forecasts ({', '.join(FORECAST_FIELDS)}) VALUES ({', '.join('?' * len(FORECAST_FIELDS))})", fresh)
    return {"inserted": len(fresh), "unchanged": len(rows) - len(fresh)}


def policy_name(window=(MIN_LABEL_AGE, MAX_LABEL_AGE)):
    return f"{window[0]}-{window[1]} days"


def score_waiting(store, policy):
    """Score every forecast that has an observed outcome and no score yet."""
    todo = pd.read_sql(f"""SELECT f.forecast_id, o.outcome_id, o.y, {', '.join('f.' + q for q in QCOLS)} FROM forecasts f
        JOIN outcomes o ON o.location = f.location AND o.target_end = f.target_end AND o.status = 'observed' AND o.label_policy = ?
        LEFT JOIN scores s ON s.forecast_id = f.forecast_id AND s.outcome_id = o.outcome_id AND s.score_version = ?
        WHERE s.forecast_id IS NULL""", store, params=(policy, SCORE_VERSION))
    if len(todo):
        s = score_rows(todo.y, todo[QCOLS])
        with store:
            store.executemany("INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                              [(a, b, SCORE_VERSION, float(v.wis), float(v.abs_error), int(v.in_50), int(v.in_95), float(v.width_50), float(v.width_95))
                               for a, b, v in zip(todo.forecast_id, todo.outcome_id, s.itertuples(index=False))])
    return len(todo)


def settle_forecasts(store, panel, commit, received_at, window=(MIN_LABEL_AGE, MAX_LABEL_AGE)):
    """Add outcomes that have matured in `panel` and score the forecasts waiting for them. Forecast rows are never updated."""
    keys = pd.read_sql("SELECT DISTINCT origin, location, horizon, target_end FROM forecasts", store, parse_dates=["origin", "target_end"])
    keys = keys.loc[keys.location.isin(panel.locations) & keys.target_end.isin(panel.weeks)].drop_duplicates(["location", "target_end"]).reset_index(drop=True)
    if keys.empty:
        return {"new outcomes": 0, "new scores": 0}
    keys["origin"], keys["target_end"] = keys.origin.astype("datetime64[ns]"), keys.target_end.astype("datetime64[ns]")
    found = assign_labels(keys, panel, window)
    found = found.loc[found.label_status.ne("pending")]
    policy, order = policy_name(window), store.execute("SELECT COALESCE(MAX(settled_order), 0) + 1 FROM outcomes").fetchone()[0]
    rows = []
    for r in found.itertuples(index=False):
        target = f"{r.target_end:%Y-%m-%d}"
        vintage = None if pd.isna(r.label_vintage) else f"{r.label_vintage:%Y-%m-%d}"
        y = None if pd.isna(r.y) else float(r.y)
        identity = hashlib.sha256("|".join(map(str, (r.location, target, policy, vintage, r.label_status, y))).encode()).hexdigest()[:20]
        rows.append((identity, r.location, target, policy, vintage, r.label_status, y, commit, received_at, order))
    before = store.total_changes
    with store:
        store.executemany("INSERT OR IGNORE INTO outcomes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    new_outcomes = store.total_changes - before
    return {"new outcomes": new_outcomes, "new scores": score_waiting(store, policy)}


def read_ledger(store, where="1 = 1"):
    """One line per forecast with its status. The first settled outcome is the official one."""
    return pd.read_sql(f"SELECT * FROM forecast_status WHERE {where} ORDER BY origin, location, horizon, model", store)

# issuing
from zoneinfo import ZoneInfo

CUTOFF_HOUR = 23


def issue_decision(source_mode, origin, received_at, now, offline, durable):
    """How may this forecast be described? Returns the mode and the reasons."""
    if source_mode == "frozen":
        return "simulation", ["the source is a pinned historical release"]
    zone = ZoneInfo("America/New_York")
    here, arrived, origin = now.astimezone(zone), received_at.astimezone(zone), pd.Timestamp(origin)
    reasons = []
    if offline:
        reasons.append("the release came from an offline cache")
    if here.date() != origin.date():
        reasons.append(f"the newest release is dated {origin.date()} and today is {here.date()}")
    elif here.hour >= CUTOFF_HOUR:
        reasons.append(f"the {CUTOFF_HOUR}:00 New York cutoff has passed")
    if arrived.date() != origin.date() or arrived > here:
        reasons.append("the file was not received on the release day")
    if not durable:
        reasons.append("no storage that outlives this session")
    return ("preview", reasons) if reasons else ("prospective", ["fresh, on time and stored"])


def input_problems(rows, expected_locations):
    """What blocks issuing, and which places have to be left out."""
    blocking = []
    if rows.duplicated(KEYS).any():
        blocking.append("duplicate forecast keys")
    wanted = {(code, h) for code in expected_locations for h in HORIZONS}
    given = set(zip(rows.location, rows.horizon.astype(int)))
    if given != wanted:
        blocking.append(f"{len(wanted - given)} forecast keys missing and {len(given - wanted)} unexpected, such as {sorted(wanted ^ given)[0]}")
    if rows[["origin", "reference_date", "source_as_of"]].drop_duplicates().shape[0] != 1:
        blocking.append("rows from more than one release")
    if not np.isfinite(rows[NUMERIC].to_numpy(dtype=float)).all():
        blocking.append("inputs are not finite")
    omitted = sorted(set(expected_locations) - set(rows.loc[rows.anchor_count.notna(), "location"]))
    if len(omitted) == len(expected_locations):
        blocking.append("no place has a current count")
    return blocking, omitted


def on_record(store, origin, mode="prospective"):
    """The forecast that was issued for a date, exactly as stored."""
    table = pd.read_sql("SELECT * FROM forecasts WHERE mode = ? AND origin = ? ORDER BY location, horizon, model", store, params=(mode, f"{pd.Timestamp(origin):%Y-%m-%d}"),
                        parse_dates=["origin", "reference_date", "target_end"])
    return table.rename(columns={"input_vintage": "source_as_of"})


def issue_forecast(make_rows, store, origin, decide):
    """Decide, write and answer with one receipt. `decide` reads the clock, `make_rows(issued_at)` builds the ledger rows."""
    now = utc_now()
    mode, reasons = decide(now)
    receipt = {"origin": f"{pd.Timestamp(origin):%Y-%m-%d}", "status": mode, "reasons": reasons, "checked_at": now.isoformat(timespec="seconds"), "issued_at": None}
    held = on_record(store, origin)
    if mode != "prospective":
        if len(held):                                                     # too late to issue, but an earlier run did it in time
            receipt.update(status="on record", issued_at=held.issued_at.iloc[0], reasons=[*reasons, "an earlier run issued this date in time and its forecast stays"])
        return receipt
    first_time = held.issued_at.iloc[0] if len(held) else receipt["checked_at"]
    try:
        written = append_forecasts(make_rows(first_time), store)
        receipt.update(status="issued" if written["inserted"] else "already issued", reasons=["written to the ledger" if written["inserted"] else "the same forecast is on record"], **written)
    except LedgerConflict as conflict:
        receipt.update(status="rejected", reasons=[str(conflict), "the forecast on record stays"], inserted=0)
    receipt["issued_at"] = on_record(store, origin).issued_at.iloc[0]
    return receipt

# monitoring
QUALITY_WINDOW = 8


def rolling_quality(view, champion, baseline="persistence", window=QUALITY_WINDOW):
    """Rolling score of the champion against the baseline, on identical settled keys.

    `view` holds one line per forecast with origin, location, horizon, model, status, label_vintage, wis, in_50 and in_95.
    A forecast date enters a window once none of its forecasts is waiting for an answer.
    """
    part = view.loc[view.model.isin([champion, baseline])]
    waiting = set(part.loc[part.status.eq("pending"), "origin"])
    part = part.loc[part.status.eq("scored") & ~part.origin.isin(waiting)]
    keys = ["origin", "location", "horizon"]
    both = part.loc[part.model.eq(champion)].merge(part.loc[part.model.eq(baseline), keys + ["wis"]], on=keys, suffixes=("", "_base"), validate="one_to_one")
    daily = both.groupby("origin").agg(wis=("wis", "sum"), base=("wis_base", "sum"), in_50=("in_50", "sum"), in_95=("in_95", "sum"), rows=("wis", "size"), known=("label_vintage", "max"))
    if champion == baseline or len(daily) < window:
        return pd.DataFrame(columns=["window end", "first knowable", "WIS", "last count WIS", "cover 50", "cover 95", "worse", "review"])
    total = daily[["wis", "base", "in_50", "in_95", "rows"]].rolling(window).sum().dropna()
    table = pd.DataFrame({"window end": total.index, "first knowable": [daily.known.iloc[i - window + 1: i + 1].max() for i in range(window - 1, len(daily))],
                          "WIS": (total.wis / total.rows).to_numpy(), "last count WIS": (total.base / total.rows).to_numpy(),
                          "cover 50": (total.in_50 / total.rows).to_numpy(), "cover 95": (total.in_95 / total.rows).to_numpy()})
    table["worse"] = table["WIS"] > table["last count WIS"]
    table["review"] = table.worse & table.worse.shift(fill_value=False)                     # two windows in a row
    return table


def quality_alerts(view, champion, detected_at):
    """Warnings that the settled forecasts in `view` support, each with the three dates that matter."""
    table = rolling_quality(view, champion)
    table = table.loc[table.review.astype(bool)] if len(table) else table
    return pd.DataFrame({"window_end": pd.to_datetime(table["window end"]).dt.strftime("%Y-%m-%d"), "first_knowable": pd.to_datetime(table["first knowable"]).dt.strftime("%Y-%m-%d"),
                         "detected_at": detected_at, "champion_wis": table["WIS"].astype(float).round(2), "last_count_wis": table["last count WIS"].astype(float).round(2)}).reset_index(drop=True)

# approved models
def shelve(candidate, shelf, rows, expected):
    """Check a bundle and put a complete copy on the shelf. The approved model stays the same."""
    candidate, shelf = Path(candidate), Path(shelf)
    bundle = load_bundle(candidate)                                       # refuses missing, extra or changed files
    got = predict_block(bundle, rows)[0][bundle["selected"]]
    if np.shape(got) != np.shape(expected) or not np.allclose(got, expected, rtol=1e-5, atol=1e-4):
        raise ValueError("The reloaded model does not repeat the forecast it was approved for")
    version, place = bundle_version(candidate), shelf / bundle_version(candidate)
    if not place.exists():
        part = shelf / f".{version}.part"
        shutil.rmtree(part, ignore_errors=True)
        shutil.copytree(candidate, part)
        check_bundle(part)
        part.replace(place)
    check_bundle(place)
    return version


def approve(candidate, shelf, rows, expected):
    """Shelve a bundle, then move the pointer to it. If a check fails the pointer stays where it is."""
    return point_to(shelf, shelve(candidate, shelf, rows, expected), "approved")


def point_to(shelf, version, action):
    shelf = Path(shelf)
    pointer = shelf / "approved.json"
    state = json.loads(pointer.read_text()) if pointer.exists() else {"current": None, "history": []}
    check_bundle(shelf / version)
    if state["current"] != version:
        state["history"].append({"version": version, "action": action, "replaced": state["current"], "at": utc_now().isoformat(timespec="seconds")})
        state["current"] = version
        write_json(pointer, state)
    return version


def approved_bundle(shelf):
    version = json.loads((Path(shelf) / "approved.json").read_text())["current"]
    return load_bundle(Path(shelf) / version), version


def roll_back(shelf, version=None):
    """Return to the bundle that was approved before the current one, or to a named one."""
    state = json.loads((Path(shelf) / "approved.json").read_text())
    earlier = [h["replaced"] for h in state["history"] if h["version"] == state["current"] and h["replaced"]]
    if version is None and not earlier:
        raise ValueError("There is no earlier approved bundle")
    return point_to(shelf, version or earlier[-1], "rolled back")
