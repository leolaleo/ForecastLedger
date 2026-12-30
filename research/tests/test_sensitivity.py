"""Independent row counts and a brute-force check of the four-date omissions."""

import json
import pandas as pd
import pytest

import paired
import stability


def test_charts_use_saved_numbers():
    site = stability.ROOT.parent / "src/forecastledger/site/data.json"
    audit = json.loads(site.read_text(encoding="utf8"))["audit"]
    for key, rows in paired.public_data().items():
        assert audit[key] == rows
    summary = pd.read_csv(stability.OUT / "summary.csv")
    assert audit["omissions"] == json.loads(summary.to_json(orient="records"))


def test_four_date_omissions_by_weighted_mean(tmp_path):
    got = stability.evaluate(tmp_path)
    for table in ("by_place", "by_issue", "omissions", "summary"):
        name = table + ".csv"
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / name), pd.read_csv(stability.OUT / name)
        )
    by_date = pd.read_csv(tmp_path / "by_issue.csv")
    part = by_date.query("period == 'winter_2025'").sort_values("origin")
    # All leads and places were present on each of these 25 issue dates.
    result = got.query(
        "period == 'winter_2025' and dropped == 4 and metric == 'wis'"
    ).iloc[0]
    assert result.rows == len(part) * 156
    window = part.wis.rolling(4).sum().dropna()
    kept = (part.wis.sum() - window) / (len(part) - 4)
    assert result.min_gain == pytest.approx(kept.min())
    assert result.max_gain == pytest.approx(kept.max())
