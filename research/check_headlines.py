"""Rebuild the headline table directly from archived observations and quantiles.

Run from the repository root. This audit uses neither the training code nor
the outcome and scoring helpers used to create the reports.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["origin", "location", "horizon", "target_end"]
Q = ["q025", "q250", "q500", "q750", "q975"]
PERIODS = {
    "winter_2024": ("2024-11-20", "2025-04-30", "C0"),
    "winter_2025": ("2025-11-12", "2026-05-13", "v1"),
    "autumn_2026": ("2026-09-30", "2026-12-16", "v1_refit"),
}


def recorded():
    source = pd.read_parquet(ROOT / "inputs/time-series.parquet")
    flu = source.loc[
        (source.target == "wk inc flu hosp") & (source.location != "US")
    ].copy()
    label = pd.to_datetime(flu.as_of)
    flu["release"] = label + pd.to_timedelta((2 - label.dt.dayofweek) % 7, unit="D")
    flu["target_end"] = pd.to_datetime(flu.target_end_date)
    age = (flu.release - flu.target_end).dt.days
    # Select the release for the whole target week before looking at any value.
    dated = flu.loc[age.between(28, 42)]
    first = dated.groupby("target_end").release.transform("min")
    out = dated.loc[dated.release == first, ["target_end", "location", "observation"]]
    return out.dropna().rename(columns={"observation": "actual"})


def wis(q, y):
    """Compute the score as a weighted sum of interval widths and misses."""
    low, lower, middle, upper, high = q.T
    total = np.abs(middle - y) / 2
    for a, b, weight in [(low, high, 0.025), (lower, upper, 0.25)]:
        total += (b - a) * weight + np.maximum(0, a - y) + np.maximum(0, y - b)
    return total / 2.5


def check():
    if not __debug__:
        raise RuntimeError("Run this check with Python assertions enabled.")
    outcomes = recorded()
    part = []
    for folder in ("results", "later_results", "phase", "teams"):
        df = pd.read_parquet(ROOT / folder / "forecasts.parquet").rename(
            columns={"entry": "model"}
        )
        if folder != "teams":
            df = df[
                df.model.isin(["C0", "v1", "v1_refit", "C3", "half_mix", "persistence"])
            ]
        part.append(df[KEY + ["model"] + Q])
    all_rows = pd.concat(part, ignore_index=True)
    assert not all_rows.duplicated(["model", *KEY]).any()
    assert (
        (all_rows.target_end - all_rows.origin)
        .dt.days.eq(all_rows.horizon * 7 + 3)
        .all()
    )
    actual = all_rows.merge(
        outcomes, on=["target_end", "location"], validate="many_to_one"
    )
    q = actual[Q].to_numpy(float)
    y = actual.actual.to_numpy(float)
    assert (
        np.isfinite(q).all() and (q >= 0).all() and (np.diff(q, axis=1) >= -1e-6).all()
    )
    actual["wis"] = wis(q, y)
    actual["log_wis"] = wis(np.log1p(q), np.log1p(y))
    actual["mae"] = abs(q[:, 2] - y)
    actual["coverage"] = (q[:, 0] <= y) & (y <= q[:, -1])
    report = pd.read_csv(ROOT / "phase/scores.csv")
    counts = pd.read_csv(ROOT / "phase/head_to_head.csv")
    participants = [m for m in part[-1].model.unique() if not m.startswith("FluSight-")]
    rankings = pd.read_csv(ROOT / "teams/ranking.csv")
    matched = 0
    for period, (start, end, first) in PERIODS.items():
        frame = actual[actual.origin.between(start, end)]
        key = frame.loc[frame.model == "FluSight-baseline", KEY]
        data = frame.merge(key, on=KEY, validate="many_to_one")
        for lead in (0, 1, 2, 3):
            use = data if lead == 0 else data[data.horizon == lead]
            for scale in ("wis", "log_wis"):
                scores = use.pivot(index=KEY, columns="model", values=scale)
                entries = scores.reindex(columns=participants)
                eligible = entries.loc[:, 10 * entries.count() >= 9 * len(scores)]
                # A ratio uses each participant's baseline on its own covered rows.
                # The direct comparison below restricts BOTH forecasts to the intersection.
                baseline = scores["FluSight-baseline"]
                ratios = eligible.sum() / eligible.notna().mul(baseline, axis=0).sum()
                ours = scores.C3.sum() / baseline.sum()
                rank = rankings.loc[
                    (rankings.period == period)
                    & (rankings.lead == lead)
                    & (rankings.name == "own:C3")
                ].squeeze()
                reported = rank.ahead_of if scale == "wis" else rank.ahead_of_log
                assert int((ratios > ours).sum()) == reported
                if period == "autumn_2026" and lead == 0 and scale == "wis":
                    same_rows = eligible.sub(scores.C3, axis=0).sum() > 1e-8
                    discrepancies = same_rows[same_rows != (ratios > ours)]
                    assert discrepancies.index.tolist() == ["NEU_ISI-FluBcast"]
                    subset = eligible["NEU_ISI-FluBcast"].dropna()
                    assert len(subset) == 724
                    print(
                        "Autumn, paired vs relative",
                        int(same_rows.sum()),
                        int(reported),
                        "| differing entry",
                        subset.name,
                        len(subset),
                        "shared forecasts",
                    )
                expected = counts[
                    (counts.period == period)
                    & (counts.lead == lead)
                    & (counts.scale == scale)
                ].set_index("model")
                for method in [first, "C3", "half_mix", "FluSight-ensemble"]:
                    assert scores[method].notna().all()
                    delta = eligible.sub(scores[method], axis=0).sum()
                    row = expected.loc[method]
                    assert (
                        len(delta) == row.entries and (delta > 1e-8).sum() == row.ahead
                    )
                    matched += 1
            main = report[
                (report.period == period)
                & (report.lead == lead)
                & (report["sample"] == "hub")
            ].set_index("model")
            for method in [first, "C3", "half_mix", "FluSight-ensemble", "persistence"]:
                d = use[use.model == method]
                row = main.loc[method]
                assert len(d) == row.rows and d.origin.nunique() == row.dates
                for metric in ("wis", "mae", "coverage", "log_wis"):
                    np.testing.assert_allclose(
                        d[metric].mean(), row[metric], atol=1e-6, rtol=1e-7
                    )
            if not lead:
                print(
                    period,
                    len(use[use.model == "C3"]),
                    main.loc[["C3", "half_mix", "FluSight-ensemble"], "wis"]
                    .round(2)
                    .to_dict(),
                )
    assert matched == 96
    winter = outcomes[outcomes.target_end.between("2025-11-01", "2026-05-31")]
    totals_by_week = winter.groupby("target_end").actual.sum(min_count=52)
    assert totals_by_week.idxmax() == pd.Timestamp("2026-01-03")
    rise = actual[(actual.origin == "2025-12-17") & (actual.target_end == "2026-01-03")]
    early = rise.groupby("model").q500.sum(min_count=52)
    expected_rise = {"v1": 23727, "C3": 15788, "half_mix": 19556, "persistence": 9569}
    assert totals_by_week.max() == 42144
    for method, value in expected_rise.items():
        assert round(early[method]) == value, method
    print("January 3", expected_rise, "recorded", totals_by_week.max())
    case = actual[(actual.origin == "2026-01-07") & (actual.target_end == "2026-01-24")]
    totals = case.groupby("model").q500.sum(min_count=52).dropna()
    observed = case[case.model == "C3"].actual.sum(min_count=52)
    peers = totals[totals.index.isin(participants)]
    assert (
        len(peers) == 32
        and peers.min() > observed
        and (peers > totals["v1"]).sum() == 1
    )
    assert round(observed) == 16633
    expected = {
        "v1": 63998,
        "C3": 43451,
        "half_mix": 54606,
        "persistence": 39066,
        "FluSight-ensemble": 37144,
    }
    for method, value in expected.items():
        assert round(totals[method]) == value, method
    print("January 24", expected, "recorded", observed)
    print("Reconciled", matched, "comparisons from the dated source")
    return matched


if __name__ == "__main__":
    check()
