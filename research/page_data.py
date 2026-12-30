"""Collect everything the public page draws into one JSON file. All numbers come from the saved tables."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

import teams
from flstudy.data import c, prepare
from teams import BASELINE, CDC, FIRST, KEY, PERIODS, Q

ROOT = Path(__file__).resolve().parent
TARGET = ROOT.parent / "src/forecastledger/site/data.json"
TITLES = {"winter_2024": "Winter 2024 to 2025", "winter_2025": "Winter 2025 to 2026", "autumn_2026": "Autumn 2026"}
ENSEMBLE = CDC + "ensemble"
TRIED = [                                        # name in the files, what it is, study it belongs to
    ("C0", "All inputs, equal training", 1), ("C1", "Without the time of year", 1), ("C2", "Without last year's count", 1),
    ("C3", "Without either one (the revised model)", 1), ("T1", "All inputs, two trend signals", 1), ("T2", "All inputs, four trend signals", 1),
    ("T3", "Revised model, four trend signals", 1), ("L1", "Trained on counts instead of growth", 1), ("L2", "Trained on counts, four trend signals", 1),
    ("blend", "Leans on no change when most places fall", 1), ("calibrated", "Ranges widened with past misses", 1),
    ("H0", "All inputs, one more winter", 2), ("H3", "Revised model, one more winter", 2), ("H5", "Revised model, trends, one more winter", 2),
    ("G3", "Boosted trees, no seasonal inputs, one more winter", 2), ("M1", "Average of G3 and H3", 2), ("M2", "Average of G3 and H5", 2),
    ("trees", "Boosted trees, all inputs", 0), ("seasonal", "Same week last year", 0), ("persistence", "Nothing changes", 0),
]

# postal letters with the row and column of each place on the tile map
LETTERS = {code: (letters, row, col) for code, letters, row, col in (
    line.split() for line in """02 AK 0 0|23 ME 0 10|50 VT 1 9|33 NH 1 10|55 WI 1 5|53 WA 2 0|16 ID 2 1|30 MT 2 2|38 ND 2 3|27 MN 2 4|17 IL 2 5
26 MI 2 6|36 NY 2 8|25 MA 2 9|41 OR 3 0|32 NV 3 1|56 WY 3 2|46 SD 3 3|19 IA 3 4|18 IN 3 5|39 OH 3 6|42 PA 3 7|34 NJ 3 8|09 CT 3 9|44 RI 3 10
06 CA 4 0|49 UT 4 1|08 CO 4 2|31 NE 4 3|29 MO 4 4|21 KY 4 5|54 WV 4 6|51 VA 4 7|24 MD 4 8|10 DE 4 9|04 AZ 5 1|35 NM 5 2|20 KS 5 3|05 AR 5 4
47 TN 5 5|37 NC 5 6|45 SC 5 7|11 DC 5 8|40 OK 6 3|22 LA 6 4|28 MS 6 5|01 AL 6 6|13 GA 6 7|15 HI 7 0|48 TX 7 3|12 FL 7 8|72 PR 7 10""".replace("\n", "|").split("|"))}
LETTERS = {code: (a, int(r), int(k)) for code, (a, r, k) in LETTERS.items()}


def whole(values):
    return [None if pd.isna(v) else int(round(float(v))) for v in values]


def recorded(panel, first="2024-09-07"):
    """For each week, the first count published at least 28 days later."""
    days = pd.DatetimeIndex(panel.calendar.origin)
    weeks, table = [], []
    for i, week in enumerate(panel.weeks):
        later = np.flatnonzero(days >= week + 28 * c.DAY)
        if week < pd.Timestamp(first) or not len(later):
            continue
        weeks.append(week)
        table.append(panel.values[later[0], i])
    return pd.DataFrame(table, index=weeks, columns=panel.locations)


def total(values):
    """The sum over places for each lead time, from unrounded numbers. None if any place is missing."""
    return [int(round(v)) if ok else None for v, ok in zip(values.groupby(level="horizon").sum(), values.notna().groupby(level="horizon").all())]


def grid(rows, places, columns):
    """Values in a fixed order: lead time, then place."""
    index = pd.MultiIndex.from_product([(1, 2, 3), places], names=["horizon", "location"])
    return rows.set_index(["horizon", "location"])[columns].reindex(index)


def facts(table, tried, entries, totals):
    """Numbers used in sentences. The page fills them in, so text and charts cannot disagree."""
    whole_table = table[table.lead.eq(0)].set_index(["period", "name"])
    out = {}
    for period, short in (("winter_2024", "w1"), ("winter_2025", "w2"), ("autumn_2026", "au")):
        for name, key in ((f"own:{FIRST[period]}", "first"), ("own:C3", "revised"), (ENSEMBLE, "cdc")):
            row = whole_table.loc[(period, name)]
            out[f"{short}_{key}"], out[f"{short}_{key}_miss"] = int(row.ahead_of), f"{row.miss:.1f}"
        out[f"{short}_n"], out[f"{short}_dates"] = int(row.entries), int(row.dates)
        out[f"{short}_rows"] = f"{int(row.rows):,}"
    jan = totals[(totals.origin == "2026-01-07") & (totals.horizon == 2)].set_index("name").total
    names = [n for n in jan.index if not n.startswith((CDC, "own:")) and n != "recorded"]
    out.update(jan_recorded=f"{jan['recorded']:,.0f}", jan_first=f"{jan['own:v1']:,.0f}", jan_revised=f"{jan['own:C3']:,.0f}",
               jan_flat=f"{jan['own:persistence']:,.0f}", jan_cdc=f"{jan[ENSEMBLE]:,.0f}", jan_n=len(names),
               jan_above=int((jan[names] > jan["recorded"]).sum()), jan_worse=int((jan[names] > jan["own:v1"]).sum()), jan_low=f"{jan[names].min():,.0f}")
    out["jan_worse_word"] = ["none", "one", "two", "three"][out["jan_worse"]]
    groups = entries[~entries.entry.str.startswith(CDC)]
    look = json.loads((ROOT / "teams/same_view.json").read_text())
    source = json.loads((ROOT / "teams/source.json").read_text())
    out.update(view_same=f"{look['same']:,}", view_rows=f"{look['rows']:,}", hub_files=f"{source['files']:,}", hub_entries=int(groups.entry.nunique()),
               hub_rows=f"{len(groups):,}")
    ranges = pd.read_csv(ROOT / "teams/rank_range.csv").set_index(["period", "name"])
    for short, period in (("w1", "winter_2024"), ("w2", "winter_2025")):
        for key, name in (("first", f"own:{FIRST[period]}"), ("revised", "own:C3")):
            r = ranges.loc[(period, name)]
            out[f"{short}_{key}_low"], out[f"{short}_{key}_high"] = int(r.low), int(r.high)
    t = tried.set_index("name")
    flat = t.loc["persistence"]
    for name in ("C0", "C3", "H0", "H3", "G3"):
        for column in ("winter_2024", "winter_2025", "autumn_2026"):
            out[f"{name}_{column[:2]}{column[-2:]}"] = f"{t.loc[name, column]:.0f}"
            out[f"{name}_{column[:2]}{column[-2:]}_share"] = f"{100 * t.loc[name, column] / flat[column]:.0f}"
        out[f"{name}_rule"] = f"{t.loc[name, 'rule']:.1f}"
        out[f"{name}_autumn"] = f"{t.loc[name, 'autumn_2026']:.1f}"
        out[f"{name}_autumn_miss"] = f"{t.loc[name, 'autumn_miss']:.1f}"
    out["flat_autumn"], out["flat_autumn_miss"] = f"{flat.autumn_2026:.1f}", f"{flat.autumn_miss:.1f}"
    published = pd.read_csv(ROOT / "inputs/overall.csv").set_index("model")
    out["v1_wi25"] = f"{published.loc['gru', 'WIS']:.0f}"
    out["fits"] = 108 + 30 + 45
    return out


def tried_models():
    """Average error score per period for every candidate. Winters weigh each date equally, as in the choice."""
    rule = pd.read_csv(ROOT / "extra_winter/selection.csv").set_index("model").wis
    winters = pd.read_csv(ROOT / "extra_winter/by_winter.csv").pivot(index="model", columns="period", values="wis")
    later = pd.read_csv(ROOT / "extra_winter/autumn.csv").set_index("model")
    rows = [dict(name=n, about=text, study=s, rule=rule.get(n), winter_2024=winters.winter_2024.get(n), winter_2025=winters.winter_2025.get(n),
                 autumn_2026=later.wis.get(n), autumn_miss=later.abs_error.get(n)) for n, text, s in TRIED]
    return pd.DataFrame(rows)


def build(target=TARGET):
    panel, x, labels = prepare()
    entries = pd.read_parquet(ROOT / "teams/forecasts.parquet")
    own, y = teams.own_forecasts()
    table = pd.read_csv(ROOT / "teams/ranking.csv")
    places = sorted(panel.locations, key=lambda code: panel.names[code])
    anchors = x.drop_duplicates(["origin", "location"]).set_index(["origin", "location"]).anchor_count
    truth = recorded(panel)
    names = sorted(n for n in entries.entry.unique() if not n.startswith(CDC))
    number = {name: i for i, name in enumerate(names)}
    data = dict(places=[[code, *LETTERS[code], panel.names[code]] for code in places], names=names, periods=[], days={}, rank=[], q=Q)
    totals = []
    for period, (start, end) in PERIODS.items():
        dates = [d for d in sorted(y.origin.unique()) if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
        data["periods"].append(dict(id=period, title=TITLES[period], dates=[str(d.date()) for d in dates],
                                    first="published" if period == "winter_2025" else "same recipe"))
        for day in dates:
            mine = own[own.origin.eq(day)]
            sent = entries[entries.origin.eq(day)]
            table_of = {name: grid(part, places, ["q500"]).q500 for name, part in sent.groupby("entry") if name in number or name == ENSEMBLE}
            answer = grid(y[y.origin.eq(day)], places, ["y"]).y
            first, revised = (grid(mine[mine.model.eq(m)], places, Q) for m in (FIRST[period], "C3"))
            data["days"][str(day.date())] = dict(
                last=str((day - 4 * c.DAY).date()), known=whole(anchors[day].reindex(places)), y=whole(answer),
                entries=[[number[n], whole(v), total(v)] for n, v in table_of.items() if n in number], cdc=whole(table_of[ENSEMBLE]) if ENSEMBLE in table_of else None,
                first=[whole(first[q]) for q in Q], revised=[whole(revised[q]) for q in Q],
                total=dict(y=total(answer), first=total(first.q500), revised=total(revised.q500), cdc=total(table_of[ENSEMBLE]) if ENSEMBLE in table_of else None))
            whole_set = {"recorded": answer, "own:C3": revised.q500, f"own:{FIRST[period]}": first.q500,
                         "own:persistence": grid(mine[mine.model.eq("persistence")], places, ["q500"]).q500}
            whole_set.update(table_of)
            for name, v in whole_set.items():
                for h in (1, 2, 3):
                    if v[h].notna().all():
                        totals.append((day, h, name, float(v[h].sum())))
    used = [week for week in truth.index if week >= pd.Timestamp("2024-10-05")]
    data["recorded"] = dict(weeks=[str(w.date()) for w in used], counts=[whole(truth.loc[used, code]) for code in places])
    scored_y = y.merge(truth.stack().rename("shown").rename_axis(["target_end", "location"]).reset_index(), on=["target_end", "location"])
    if len(scored_y) != len(y) or not np.allclose(scored_y.y, scored_y.shown):
        raise ValueError("The recorded line differs from the outcomes used for scoring")
    keep = table.kind.ne("own") | table.name.isin(["own:C3", "own:persistence", *(f"own:{m}" for m in FIRST.values())])
    for r in table[keep].itertuples():
        if r.kind == "own" and r.name not in ("own:C3", "own:persistence", f"own:{FIRST[r.period]}"):
            continue
        name = {"own:C3": "revised", "own:persistence": "flat", f"own:{FIRST[r.period]}": "first"}.get(r.name, r.name)
        data["rank"].append([r.period, r.lead, name, r.kind, round(r.relative, 4), round(r.relative_log, 4), round(r.miss, 1), round(r.inside95, 3), r.ahead_of, r.ahead_of_log, r.entries])
    tried = tried_models()
    data["tried"] = [[r.name, r.about, r.study, *(None if pd.isna(v) else round(v, 2) for v in (r.rule, r.winter_2024, r.winter_2025, r.autumn_2026))] for r in tried.itertuples()]
    totals = pd.DataFrame(totals, columns=["origin", "horizon", "name", "total"])
    import paired
    data["audit"] = paired.public_data()
    data["audit"]["omissions"] = json.loads(pd.read_csv(ROOT / "sensitivity/summary.csv").to_json(orient="records"))
    data["facts"] = facts(table, tried, entries, totals)
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    if target is not None:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text(text + "\n", encoding="utf8", newline="\n")
    return data


if __name__ == "__main__":
    d = build()
    print(TARGET.name, round(TARGET.stat().st_size / 1e6, 2), "MB")
    print(json.dumps(d["facts"], indent=1))
