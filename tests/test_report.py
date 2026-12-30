"""Keep the public tables tied to the rows used to score each forecast."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research"


def rows(path):
    with (STUDY / path).open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_readme_forecasts_match_reference_sample():
    report = (ROOT / "README.md").read_text(encoding="utf8")
    summary = rows("phase/scores.csv")
    for period, title in [
        ("winter_2024", "Winter 2024 to 2025"),
        ("winter_2025", "Winter 2025 to 2026"),
        ("autumn_2026", "Autumn 2026"),
    ]:
        data = {
            r["model"]: r
            for r in summary
            if (r["period"], r["sample"], r["lead"]) == (period, "hub", "0")
        }
        lead = data["C3"]
        fields = [title, lead["dates"], f"{int(lead['rows']):,}"]
        for name in ("persistence", "C3", "half_mix", "FluSight-ensemble"):
            value = data[name]
            assert (value["rows"], value["dates"]) == (lead["rows"], lead["dates"])
            fields.append(f"{float(value['wis']):.2f}")
        assert "| " + " | ".join(fields) + " |" in report.replace("**", "")


def test_two_january_weeks_have_different_winners():
    site = json.loads((ROOT / "src/forecastledger/site/data.json").read_text())
    for split, target, closer in [
        ("rise", "2026-01-03", "v1"),
        ("turn", "2026-01-24", "C3"),
    ]:
        cases = site["audit"][split]
        assert {r["target_end"] for r in cases} == {target}
        assert len({r["y"] for r in cases}) == 1
        errors = {r["model"]: abs(r["q500"] - r["y"]) for r in cases}
        assert min(("v1", "C3"), key=errors.get) == closer
        assert "half_mix" in errors


def test_autumn_comparison_changes_for_one_incomplete_entry():
    peers = {
        r["entry"]: r
        for r in rows("phase/pairs.csv")
        if (r["period"], r["model"], r["lead"], r["scale"])
        == ("autumn_2026", "C3", "0", "wis")
    }
    rank = {
        r["name"]: float(r["relative"])
        for r in rows("teams/ranking.csv")
        if (r["period"], r["lead"]) == ("autumn_2026", "0")
    }
    direct = {
        k for k, r in peers.items() if float(r["model_score"]) < float(r["entry_score"])
    }
    relative = {k for k in peers if rank["own:C3"] < rank[k]}
    assert (len(peers), len(direct), len(relative)) == (42, 19, 18)
    assert direct ^ relative == {"NEU_ISI-FluBcast"}
    assert peers["NEU_ISI-FluBcast"]["pairs"] == "724"
