"""Compare forecasts on identical keys. Counts of lower scores are specific to this replay."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import teams
from teams import KEY, Q, PERIODS, FIRST, BASELINE
from flstudy.verify import require

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "phase"
ENSEMBLE = "FluSight-ensemble"
NEW = ["forest", "forest_history", "half_mix"]
MODELS = ["C3", "T3", "H3", "G3", "persistence", *NEW]


def losses(q, y, log=False):
    """Return twice the mean pinball loss, independently of teams.interval_score."""
    q, y = np.asarray(q, dtype=float), np.asarray(y, dtype=float)
    if not (
        np.isfinite(q).all()
        and np.isfinite(y).all()
        and (q >= 0).all()
        and (np.diff(q, axis=1) >= -1e-6).all()
    ):
        raise ValueError("Check quantiles and outcomes")
    if log:
        q, y = np.log1p(q), np.log1p(y)
    e = y[:, None] - q
    return 2 * (e * (np.asarray(teams.LEVELS) - (e < 0))).mean(axis=1)


def score(rows, truth):
    require(not rows.duplicated(["model", *KEY]).any(), "Duplicate model prediction")
    d = rows.merge(truth, on=KEY, validate="many_to_one")
    d["wis"] = losses(d[Q], d.y)
    d["log_wis"] = losses(d[Q], d.y, True)
    d["mae"] = (d.q500 - d.y).abs()
    d["width"] = d.q975 - d.q025
    d["coverage"] = d.y.between(d.q025, d.q975)
    d["bias"] = d.q500 - d.y
    return d


def paired_counts(wide, model, eligible, level=0.90):
    """Missing rows are excluded from BOTH scores in a head-to-head comparison."""
    reference = wide[model].to_numpy()[:, None]
    entries = wide[eligible].to_numpy()
    mask = np.isfinite(entries) & np.isfinite(reference)
    size = mask.sum(axis=0)
    diff = np.where(mask, entries - reference, 0.0)
    total = diff.sum(axis=0)
    keep = size >= len(wide) * level
    paired = pd.DataFrame(
        dict(
            entry=eligible,
            pairs=size,
            model_score=np.where(mask, reference, 0).sum(axis=0) / np.maximum(1, size),
            entry_score=np.where(mask, entries, 0).sum(axis=0) / np.maximum(1, size),
        )
    )
    # Fix eligibility before dropping a date. This is a sensitivity check, not a confidence interval.
    day = wide.index.get_level_values("origin")
    without = [
        int(np.sum((total - diff[day == d].sum(axis=0) > 1e-8) & keep))
        for d in day.unique()
    ]
    result = dict(
        rows=len(wide),
        dates=day.nunique(),
        entries=int(keep.sum()),
        ahead=int(((total > 1e-8) & keep).sum()),
        ties=int(((abs(total) <= 1e-8) & keep).sum()),
        low=min(without),
        high=max(without),
        full=int((size == len(wide)).sum()),
        ahead_full=int(((total > 1e-8) & (size == len(wide))).sum()),
    )
    return result, paired[keep].copy()


def overview(d):
    a = d.groupby("model")
    summary = a.agg(
        rows=("y", "size"),
        dates=("origin", "nunique"),
        mae=("mae", "mean"),
        wis=("wis", "mean"),
        coverage=("coverage", "mean"),
        width=("width", "mean"),
        direction=("right_direction", "mean"),
        bias=("bias", "mean"),
        log_wis=("log_wis", "mean"),
    )
    by_day = d.groupby(["origin", "model"]).wis.mean().unstack()
    summary["date_wis"] = by_day.mean()
    summary["wins_vs_C3"] = by_day.lt(by_day["C3"], axis=0).sum()
    return summary.reset_index()


def turn(d):
    tmp = d[d.horizon.eq(2)].copy()
    r = tmp.groupby(["origin", "target_end", "model"])[["q500", "y"]].agg(
        lambda x: x.sum(min_count=52)
    )
    return r.dropna().reset_index()


def build(out=FOLDER):
    out = Path(out)
    orig, y = teams.own_forecasts()
    extra = pd.read_parquet(out / "forecasts.parquet")
    use = [*KEY, *Q, "model"]
    local = pd.concat(
        [orig[orig.model.isin([*MODELS, *FIRST.values()])][use], extra[use]],
        ignore_index=True,
    )
    individual = score(local, y)
    hub = pd.read_parquet(HERE / "teams/forecasts.parquet").rename(
        columns={"entry": "model"}
    )
    external = score(hub, y)
    protected = external[external.model.eq(BASELINE)][KEY]
    common = pd.concat([individual, external], ignore_index=True).merge(
        protected, on=KEY, validate="many_to_one"
    )
    cases = turn(individual)
    cases.to_csv(out / "turn.csv", index=False)
    cols = ["model", "origin", "horizon", "target_end", "location", "anchor_count"]
    anchors = pd.concat(
        [
            pd.read_parquet(HERE / sub / "forecasts.parquet", columns=cols)
            for sub in ["results", "later_results"]
        ]
    )
    exact = hub[hub.model.eq(BASELINE)][KEY + ["q500"]].merge(
        anchors[anchors.model.eq("C3")], on=KEY, validate="one_to_one"
    )
    gaps = exact[(exact.q500 - exact.anchor_count).abs() >= 0.5]
    gaps.to_csv(out / "baseline_disagreements.csv", index=False)

    def direction(rows):
        start = anchors.loc[anchors.model.eq("C3"), [*KEY, "anchor_count"]]
        d = rows.merge(start, on=KEY, validate="many_to_one", how="left")
        require(d.anchor_count.notna().all(), "Missing anchor")
        d["right_direction"] = np.sign(d.q500 - d.anchor_count) == np.sign(
            d.y - d.anchor_count
        )
        return d

    individual, common = direction(individual), direction(common)
    results, details, counts = [], [], []
    for period, (start, end) in PERIODS.items():
        # Keep the three different original recipes explicit.
        first = FIRST[period]
        room = individual[
            individual.origin.between(start, end)
            & individual.model.isin([first, *MODELS])
        ]
        complete = room[room.model.eq("C3")].groupby("origin").size()
        room_full = room[room.origin.isin(complete[complete.eq(156)].index)]
        reference = common[common.origin.between(start, end)]
        methods = [first, "C3", "half_mix", ENSEMBLE]
        entries = sorted(
            set(reference.model)
            - set(local.model)
            - {e for e in reference.model.unique() if e.startswith(teams.CDC)}
        )
        matched = reference[reference.model.isin([first, *MODELS, ENSEMBLE, BASELINE])]
        for tag, subset in [("study", room), ("complete", room_full), ("hub", matched)]:
            for h in (0, 1, 2, 3):
                d = subset if not h else subset[subset.horizon == h]
                expected = [first, *MODELS] + (
                    [BASELINE, ENSEMBLE] if tag == "hub" else []
                )
                require(
                    set(d.model) == set(expected)
                    and d.groupby(KEY).model.nunique().eq(len(expected)).all(),
                    "Unpaired methods",
                )
                results.append(overview(d).assign(period=period, lead=h, sample=tag))
        for h in (0, 1, 2, 3):
            d = reference if not h else reference[reference.horizon == h]
            for scale in ("wis", "log_wis"):
                wide = d.pivot(index=KEY, columns="model", values=scale).reindex(
                    columns=[*methods, *entries]
                )
                require(wide[methods].notna().all().all(), "Missing reference row")
                for name in methods:
                    stats, each = paired_counts(wide, name, entries)
                    specs = dict(period=period, model=name, lead=h, scale=scale)
                    counts.append({**specs, **stats})
                    details.append(each.assign(**specs))

    tables = {
        "scores": pd.concat(results, ignore_index=True),
        "head_to_head": pd.DataFrame(counts),
        "pairs": pd.concat(details, ignore_index=True),
    }
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
    return tables


def public_data(folder=FOLDER):
    def read(name):
        return pd.read_csv(folder / (name + ".csv"))

    scores = read("scores")
    scores = scores[scores.model.isin(["C3", *NEW, ENSEMBLE, "persistence"])]

    def records(df):
        return json.loads(df.to_json(orient="records", double_precision=6))

    cases = read("turn")
    return dict(
        counts=records(read("head_to_head")),
        scores=records(scores),
        rise=records(cases[cases.origin.eq("2025-12-17")]),
        turn=records(cases[cases.origin.eq("2026-01-07")]),
        first=FIRST,
    )


if __name__ == "__main__":
    result = build()
    print(
        result["head_to_head"].query("lead==0 and scale=='wis'").to_string(index=False)
    )
