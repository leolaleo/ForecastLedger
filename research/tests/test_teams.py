import json

import numpy as np
import pandas as pd
import pytest

import teams
from teams import BASELINE, KEY, Q, ROOT


@pytest.fixture(scope="module")
def entries():
    return pd.read_parquet(ROOT / "teams/forecasts.parquet")


@pytest.fixture(scope="module")
def own():
    return teams.own_forecasts()


def test_score_by_hand():
    # the median is off by 10, the 50% range by 8 and the 95% range by 1
    q, y = [[90.0, 98.0, 100.0, 102.0, 109.0]], [110.0]
    by_hand = (0.5 * 10 + (0.25 * 4 + 8) + (0.025 * 19 + 1)) / 2.5
    assert teams.interval_score(q, y)[0] == pytest.approx(by_hand)
    pinball = np.mean([2 * max(a * (y[0] - v), (a - 1) * (y[0] - v)) for a, v in zip(teams.LEVELS, q[0])])
    assert by_hand == pytest.approx(pinball)


def test_tidy_reads_only_the_shared_part():
    columns = ["target", "output_type", "location", "horizon", "output_type_id", "target_end_date", "value"]
    levels = ("0.01", "0.025", "0.25", "0.5", "0.75", "0.975", "0.99")
    rows = [("wk inc flu hosp", "quantile", "6", str(h), level, "2026-01-17", str(i)) for h in (0, 1) for i, level in enumerate(levels)]
    rows += [("wk inc flu hosp", "quantile", "US", "1", level, "2026-01-17", "5") for level in levels]                 # the national row
    rows += [("wk inc flu hosp", "quantile", "08", "1", "0.5", "2026-01-17", "5"), ("wk flu hosp rate change", "pmf", "06", "1", "stable", "2026-01-17", "1")]
    raw = pd.DataFrame(rows, columns=columns)
    got = teams.tidy(raw, "group", pd.Timestamp("2026-01-07"))
    assert got[["location", "horizon", *Q]].to_numpy().tolist() == [["06", 1, 1, 2, 3, 4, 5]]


def test_file_is_complete_and_aligned(entries, own):
    _, y = own
    source = json.loads((ROOT / "teams/source.json").read_text())
    who = pd.read_csv(ROOT / "teams/entries.csv")
    assert set(entries.entry) == set(who.entry) and who.license.str.startswith("CC").all()
    assert source["commit"] == teams.COMMIT and source["no_files"] == ["2025-11-12", "2026-09-30"]
    assert set(entries.origin) == set(y.origin) - {pd.Timestamp(d) for d in source["no_files"]}
    assert (entries.target_end - entries.origin).dt.days.eq(3 + 7 * entries.horizon).all()
    teams.check(entries.copy())


def test_groups_saw_the_same_counts(entries):
    # the CDC baseline repeats the newest public count, so it reveals what was known that Wednesday
    known = pd.concat([pd.read_parquet(ROOT / f, columns=["model", *KEY, "anchor_count"]) for f in ("results/forecasts.parquet", "later_results/forecasts.parquet")])
    seen = teams.same_view(entries, known[known.model.eq("C3")].drop(columns="model"))
    assert seen == json.loads((ROOT / "teams/same_view.json").read_text()) and seen["same"] / seen["rows"] > 0.998


def test_ranking_from_scratch(entries, own):
    rows, y = own
    saved = pd.read_csv(ROOT / "teams/ranking.csv")
    start, end = teams.PERIODS["winter_2025"]
    truth = y[y.origin.between(start, end)].set_index(KEY).y
    base = entries[entries.entry.eq(BASELINE)].set_index(KEY)[Q]
    base = base.loc[base.index.intersection(truth.index)]
    loss = lambda q: pd.Series(np.mean([2 * np.maximum(a * (truth.loc[q.index] - q[c]), (a - 1) * (truth.loc[q.index] - q[c])) for a, c in zip(teams.LEVELS, Q)], axis=0), index=q.index)
    ratio = {}
    for name, part in entries[entries.origin.between(start, end)].groupby("entry"):
        q = part.set_index(KEY)[Q]
        q = q.loc[q.index.intersection(base.index)]
        if len(q) >= 0.9 * len(base) and not name.startswith("FluSight-"):
            ratio[name] = loss(q).sum() / loss(base.loc[q.index]).sum()
    mine = rows[rows.model.eq("C3")].set_index(KEY)[Q]
    mine = loss(mine.loc[base.index]).sum() / loss(base).sum()
    line = saved[saved.period.eq("winter_2025") & saved.lead.eq(0) & saved.name.eq("own:C3")].iloc[0]
    assert mine == pytest.approx(line.relative, abs=1e-5)
    assert len(ratio) == line.entries and sum(v > mine for v in ratio.values()) == line.ahead_of
