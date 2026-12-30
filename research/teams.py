"""Score the models beside the forecasts that research groups sent to the CDC on the same Wednesdays.

This table normalizes each entry by the baseline on its available rows.
For a direct head-to-head comparison, see paired.py. Only the external submissions were live.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import json
import re
import subprocess

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HUB = "https://github.com/cdcepi/FluSight-forecast-hub.git"
COMMIT = "6757d7b6ea547088133c1ee5708bcd7cc43d29d0"
KEY = ["origin", "location", "horizon", "target_end"]
Q = ["q025", "q250", "q500", "q750", "q975"]
LEVELS = [0.025, 0.25, 0.5, 0.75, 0.975]
CDC = "FluSight-"                       # files the CDC makes itself, such as the ensemble
BASELINE = "FluSight-baseline"
SHARE = 0.90                            # an entry is ranked if it covers this share of the rows
PERIODS = {
    "winter_2024": ("2024-11-01", "2025-06-01"),
    "winter_2025": ("2025-11-01", "2026-06-01"),
    "autumn_2026": ("2026-09-01", "2026-12-31"),
}
# The published forecast covers its own winter. Elsewhere the same recipe stands in for it.
FIRST = {"winter_2024": "C0", "winter_2025": "v1", "autumn_2026": "v1_refit"}


# download
def git(folder, *args, text=None):
    done = subprocess.run(["git", "-C", str(folder), *args], input=text, capture_output=True, check=True)
    return done.stdout


def collect(dates, folder):
    """Read each group's file for the given Wednesdays from the pinned commit. Only those files are downloaded."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / ".git").exists():
        git(folder, "init", "-q")
        git(folder, "remote", "add", "origin", HUB)
        git(folder, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    wednesday = {str((pd.Timestamp(d) + pd.Timedelta(days=3)).date()): pd.Timestamp(d) for d in dates}
    files = []
    for line in git(folder, "ls-tree", "-r", COMMIT, "model-output").decode().splitlines():
        meta, path = line.split("\t")
        hit = re.match(r"model-output/([^/]+)/(\d{4}-\d\d-\d\d)-.+\.(csv|parquet)$", path)
        if hit and hit[2] in wednesday:
            files.append((meta.split()[2], hit[1], hit[2], hit[3]))
    git(folder, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "origin", "--no-tags", "--no-write-fetch-head",
        "--filter=blob:none", "--stdin", text="\n".join(f[0] for f in files).encode())

    def read(item):
        blob, entry, day, kind = item
        raw = io.BytesIO(git(folder, "cat-file", "blob", blob))
        table = pd.read_csv(raw, dtype=str) if kind == "csv" else pd.read_parquet(raw).astype(str)
        return tidy(table, entry, wednesday[day])

    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(read, files))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    who = credits(folder, sorted(out.entry.unique()))
    licensed = who[who.license.ne("")]                      # an entry without a stated license is left out
    licensed.to_csv(folder / "entries.csv", index=False)
    out = out[out.entry.isin(licensed.entry)].reset_index(drop=True)
    note = dict(commit=COMMIT, files=len(files), entries=int(out.entry.nunique()),
                without_this_target=sum(not len(p) for p in parts), without_license=int(who.license.eq("").sum()),
                no_files=[str(pd.Timestamp(wednesday[d]).date()) for d in wednesday if d not in {f[2] for f in files}])
    return check(out), note


def credits(folder, names):
    """Who made each entry and the license they chose for it."""
    blobs = {}
    for line in git(folder, "ls-tree", "-r", COMMIT, "model-metadata").decode().splitlines():
        meta, path = line.split("\t")
        blobs[Path(path).stem] = meta.split()[2]
    git(folder, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "origin", "--no-tags", "--no-write-fetch-head",
        "--filter=blob:none", "--stdin", text="\n".join(blobs[n] for n in names if n in blobs).encode())
    rows = []
    for name in names:
        text = git(folder, "cat-file", "blob", blobs[name]).decode("utf8", "replace") if name in blobs else ""
        found = {k: re.search(rf"^{k}\s*:\s*(.+)$", text, re.M) for k in ("team_name", "model_name", "license")}
        rows.append(dict(entry=name, **{k: v[1].strip().strip("\"'") if v else "" for k, v in found.items()}))
    return pd.DataFrame(rows)


def tidy(table, entry, origin):
    """The five shared quantiles of weekly admissions for the 52 places."""
    d = table[table.target.eq("wk inc flu hosp") & table.output_type.eq("quantile") & table.location.ne("US")].copy()
    d["level"] = pd.to_numeric(d.output_type_id, errors="coerce").round(4)
    d["horizon"] = pd.to_numeric(d.horizon, errors="coerce")
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d = d[d.level.isin(LEVELS) & d.horizon.isin([1, 2, 3])]
    if d.empty:
        return pd.DataFrame()
    w = d.pivot_table(index=["location", "horizon", "target_end_date"], columns="level", values="value", aggfunc="first")
    w = w.reindex(columns=LEVELS).dropna().reset_index()
    w.columns = ["location", "horizon", "target_end", *Q]
    w["location"] = w.location.str.zfill(2)
    return w.assign(entry=entry, origin=origin)


def check(d):
    d = d.assign(target_end=pd.to_datetime(d.target_end), horizon=d.horizon.astype("int8"))
    if not (d.target_end - d.origin).dt.days.eq(d.horizon * 7 + 3).all():
        raise ValueError("A forecast has an unexpected target week")
    if d.duplicated(["entry", *KEY]).any():
        raise ValueError("Duplicate forecasts")
    values = d[Q].to_numpy()
    if (values < 0).any() or (np.diff(values, axis=1) < -1e-6).any():
        raise ValueError("Negative or crossed quantiles")
    d[Q] = d[Q].astype("float32")
    return d[["entry", *KEY, *Q]].sort_values(["entry", *KEY]).reset_index(drop=True)


# scores
def interval_score(q, y):
    """Weighted interval score: distance from the median, plus width and misses of the 50% and 95% ranges."""
    q, y = np.asarray(q, dtype=float), np.asarray(y, dtype=float)
    total = 0.5 * np.abs(q[:, 2] - y)
    for low, high, alpha in ((1, 3, 0.5), (0, 4, 0.05)):
        outside = np.clip(q[:, low] - y, 0, None) + np.clip(y - q[:, high], 0, None)
        total += alpha / 2 * (q[:, high] - q[:, low]) + outside
    return total / 2.5


def own_forecasts():
    """Forecasts of this project with the outcomes they are scored on."""
    winter = pd.read_parquet(ROOT / "results/forecasts.parquet")
    winter = winter[~winter.model.str.contains(".", regex=False)]
    parts, truth = [winter], [pd.read_parquet(ROOT / "results/labels.parquet")]
    parts.append(pd.read_parquet(ROOT / "later_results/forecasts.parquet"))
    truth.append(pd.read_parquet(ROOT / "later_results/outcomes.parquet"))
    extra = ROOT / "extra_winter/forecasts.parquet"
    if extra.exists():
        parts.append(pd.read_parquet(extra))
    rows = pd.concat([p[["model", *KEY, *Q]] for p in parts], ignore_index=True)
    y = pd.concat([t[[*KEY, "y"]] for t in truth], ignore_index=True).dropna()
    return rows, y


def score(rows, y, by):
    d = rows.merge(y, on=KEY, validate="many_to_one")
    d["wis"] = interval_score(d[Q], d.y)
    d["wis_log"] = interval_score(np.log1p(d[Q]), np.log1p(d.y))
    d["miss"] = (d.q500 - d.y).abs()
    d["inside95"] = d.y.between(d.q025, d.q975)
    return d.rename(columns={by: "name"})


def ranking(scored):
    """One row per method, period and lead time. The baseline is averaged over the same rows as each method."""
    table = []
    for period, (start, end) in PERIODS.items():
        part = scored[scored.origin.between(start, end)]
        base = part[part.name.eq(BASELINE)].set_index(KEY)[["wis", "wis_log"]].add_prefix("base_")
        part = part.join(base, on=KEY, how="inner")
        for lead in (0, 1, 2, 3):
            d = part if lead == 0 else part[part.horizon.eq(lead)]
            rows = len(base) if lead == 0 else int((base.index.get_level_values("horizon") == lead).sum())
            g = d.groupby("name")
            t = g.agg(rows=("wis", "size"), dates=("origin", "nunique"), wis=("wis", "mean"), miss=("miss", "mean"), inside95=("inside95", "mean"))
            t["relative"] = g.wis.sum() / g.base_wis.sum()
            t["relative_log"] = g.wis_log.sum() / g.base_wis_log.sum()
            t["share"] = t.rows / rows
            table.append(t.reset_index().assign(period=period, lead=lead))
    t = pd.concat(table, ignore_index=True)
    t = t[t.share.ge(SHARE)].copy()
    t["kind"] = np.select([t.name.str.startswith(CDC), t.name.str.startswith("own:")], ["cdc", "own"], "entry")
    for column, target in (("relative", "ahead_of"), ("relative_log", "ahead_of_log")):
        entries = t[t.kind.eq("entry")]
        t[target] = [int(entries[entries.period.eq(r.period) & entries.lead.eq(r.lead)][column].gt(getattr(r, column)).sum()) for r in t.itertuples()]
    t["entries"] = [int((t.period.eq(p) & t.lead.eq(l) & t.kind.eq("entry")).sum()) for p, l in zip(t.period, t.lead)]
    return t.sort_values(["period", "lead", "relative"]).reset_index(drop=True)


def rank_range(scored, table, name, period, length=4, draws=2000):
    """How far the position moves when runs of neighboring dates are drawn again."""
    ranked = table[table.period.eq(period) & table.lead.eq(0) & table.kind.eq("entry")].name.tolist()
    d = scored[scored.origin.between(*PERIODS[period]) & scored.name.isin([*ranked, name, BASELINE])]
    base = d[d.name.eq(BASELINE)].set_index(KEY).wis.rename("base")
    d = d.join(base, on=KEY, how="inner")
    own, ref = (d.pivot_table(index="origin", columns="name", values=v, aggfunc="sum").fillna(0) for v in ("wis", "base"))
    rng, n = np.random.default_rng(17), len(own)
    starts = rng.integers(0, n - length + 1, size=(draws, int(np.ceil(n / length))))
    take = (starts[:, :, None] + np.arange(length)).reshape(draws, -1)[:, :n]
    ratio = own.to_numpy()[take].sum(axis=1) / ref.to_numpy()[take].sum(axis=1)
    column = {k: i for i, k in enumerate(own.columns)}
    ahead = (ratio[:, [column[k] for k in ranked]] > ratio[:, [column[name]]]).sum(axis=1)
    low, high = np.quantile(ahead, [0.025, 0.975])
    return dict(name=name, period=period, entries=len(ranked), low=int(low), high=int(high), length=length, dates=n)


def same_view(entries, anchors):
    """The CDC baseline uses the newest count as its median, so it shows what was public that day."""
    d = entries[entries.entry.eq(BASELINE)].merge(anchors, on=KEY, validate="one_to_one")
    same = (d.q500 - d.anchor_count).abs() < 0.5
    return dict(rows=len(d), same=int(same.sum()))


def build(out=ROOT / "teams", cache=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, y = own_forecasts()
    if cache is not None:
        entries, note = collect(sorted(y.origin.unique()), cache)
        entries.to_parquet(out / "forecasts.parquet", index=False, compression="zstd", compression_level=19)
        (Path(cache) / "entries.csv").replace(out / "entries.csv")
        (out / "source.json").write_text(json.dumps(note, indent=2) + "\n")
    entries = pd.read_parquet(out / "forecasts.parquet")
    own = rows.assign(model="own:" + rows.model)
    scored = pd.concat([score(entries, y, "entry"), score(own, y, "model")], ignore_index=True)
    table = ranking(scored)
    table.round(6).to_csv(out / "ranking.csv", index=False)
    spread = [rank_range(scored, table, f"own:{m}", p) for p in ("winter_2024", "winter_2025") for m in dict.fromkeys((FIRST[p], "C3"))]
    pd.DataFrame(spread).to_csv(out / "rank_range.csv", index=False)
    anchors = pd.concat([pd.read_parquet(ROOT / p, columns=["model", *KEY, "anchor_count"]) for p in ("results/forecasts.parquet", "later_results/forecasts.parquet")])
    (out / "same_view.json").write_text(json.dumps(same_view(entries, anchors[anchors.model.eq("C3")].drop(columns="model"))) + "\n")
    return scored, table


if __name__ == "__main__":
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="read the entries again from the CDC archive")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        _, t = build(cache=Path(tmp) / "hub" if args.download else None)
    show = t[t.lead.eq(0) & (t.name.isin(["own:C3", "own:v1", "own:v1_refit", "own:C0", "own:persistence", "FluSight-ensemble", BASELINE]))]
    print(show[["period", "name", "relative", "ahead_of", "entries", "miss"]].round(3).to_string(index=False))
