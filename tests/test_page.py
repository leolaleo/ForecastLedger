"""The public page: numbers in sentences and charts come from the saved tables, and nothing is loaded from outside."""
from pathlib import Path
import json
import re

import pandas as pd
import pytest

from forecastledger.page_build import SITE, build_page

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def page():
    return build_page(None)


@pytest.fixture(scope="module")
def data():
    return json.loads((SITE / "data.json").read_text(encoding="utf8"))


def test_page_is_whole_and_offline(page):
    assert "{{" not in re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    assert not re.search(r"<script[^>]+src=|<link|@import|url\((?!data:|#)", page)
    assert set(re.findall(r'href="(http[^"]+)"', page)) == {"https://github.com/cdcepi/FluSight-forecast-hub", "https://github.com/leolaleo/ForecastLedger"}
    tabs = re.findall(r'<a href="#(\w+)">', page.split("</nav>")[0])
    assert tabs == ["start", "teams", "map", "wrong", "built", "live"] and all(f'<section id="page-{t}">' in page for t in tabs)


def test_positions_match_the_ranking(data):
    table = pd.read_csv(ROOT / "research/teams/ranking.csv")
    first = {"winter_2024": "own:C0", "winter_2025": "own:v1", "autumn_2026": "own:v1_refit"}
    for key, period in (("w1", "winter_2024"), ("w2", "winter_2025"), ("au", "autumn_2026")):
        for name, model in (("first", first[period]), ("revised", "own:C3")):
            row = table[table.period.eq(period) & table.lead.eq(0) & table.name.eq(model)].iloc[0]
            entries = table[table.period.eq(period) & table.lead.eq(0) & table.kind.eq("entry")]
            assert data["facts"][f"{key}_{name}"] == row.ahead_of == (entries.relative > row.relative).sum()
            assert data["facts"][f"{key}_n"] == len(entries)


def test_charts_and_sentences_agree(data):
    day, facts = data["days"]["2026-01-07"], data["facts"]
    whole = lambda text: int(text.replace(",", ""))
    assert day["total"]["y"][1] == whole(facts["jan_recorded"]) == 16633
    assert day["total"]["first"][1] == whole(facts["jan_first"]) == 63998
    sums = [t[1] for _, _, t in day["entries"] if all(v is not None for v in t)]
    assert len(sums) == facts["jan_n"] and min(sums) > 16633 and sum(v > 63998 for v in sums) == facts["jan_worse"]
    for d in data["days"].values():
        for name in ("first", "revised"):
            assert len(d[name]) == 5 and all(len(q) == 156 for q in d[name])


def test_published_page_holds_this_study(data):
    published = (ROOT / "docs/index.html").read_text(encoding="utf8")
    block = published.split('<script type="application/json" id="data">')[1].split("</script>")[0]
    assert json.loads(block) == data
