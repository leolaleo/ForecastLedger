"""Audit how much a reported gain depends on the particular dates and places."""

from pathlib import Path

import numpy as np
import pandas as pd

import teams
from teams import KEY, Q

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sensitivity"


def differences():
    own, answers = teams.own_forecasts()
    blend = pd.read_parquet(ROOT / "phase/forecasts.parquet")
    groups = pd.read_parquet(ROOT / "teams/forecasts.parquet")
    base = groups.loc[groups.entry.eq(teams.BASELINE), KEY]
    common = answers.merge(base, on=KEY, validate="one_to_one")
    for name, frame in [("C3", own), ("half_mix", blend)]:
        forecast = frame.loc[frame.model.eq(name), KEY + Q]
        d = common[KEY + ["y"]].merge(
            forecast, how="left", on=KEY, validate="one_to_one"
        )
        if d[Q].isna().any().any():
            raise ValueError("Missing forecast")
        # Independent interval form. The main comparison uses pinball losses.
        miss = (d.q500 - d.y).abs()
        wis = miss / 2
        for tail, lower, upper in [(0.025, d.q025, d.q975), (0.25, d.q250, d.q750)]:
            wis += (
                tail * (upper - lower)
                + (lower - d.y).clip(lower=0)
                + (d.y - upper).clip(lower=0)
            )
        common[name + "_wis"] = wis / 2.5
        common[name + "_mae"] = miss
    for score in ("wis", "mae"):
        common[score] = common["C3_" + score] - common["half_mix_" + score]
    return common


def evaluate(out=OUT):
    d = differences()
    groups, windows, locations, dates = [], [], [], []
    main = pd.read_csv(ROOT / "phase/scores.csv").query("sample == 'hub' and lead == 0")
    for period, (start, end) in teams.PERIODS.items():
        part = d[d.origin.between(start, end)]
        for column, frames in [("location", locations), ("origin", dates)]:
            frame = part.groupby(column)[["wis", "mae"]].mean().reset_index()
            frames.append(frame.assign(period=period))
        reference = main[main.period.eq(period)].set_index("model")
        for metric in ["wis", "mae"]:
            gain = part[metric].mean()
            np.testing.assert_allclose(
                gain,
                reference.loc["C3", metric] - reference.loc["half_mix", metric],
                atol=1e-6,
            )
            # Remove whole issue dates. No remaining row from that Wednesday can leak back in.
            for size in [1, 4] if part.origin.nunique() >= 12 else [1]:
                runs = []
                origins = sorted(part.origin.unique())
                for i in range(len(origins) - size + 1):
                    removed = origins[i : i + size]
                    kept = part[~part.origin.isin(removed)]
                    change = kept[metric].mean()
                    runs.append(change)
                    windows.append(
                        dict(
                            period=period,
                            metric=metric,
                            dropped=size,
                            start=removed[0],
                            end=removed[-1],
                            gain=change,
                        )
                    )
                groups.append(
                    dict(
                        period=period,
                        metric=metric,
                        rows=len(part),
                        gain=gain,
                        places_better=int(locations[-1][metric].gt(0).sum()),
                        dates_better=int(dates[-1][metric].gt(0).sum()),
                        dates=len(origins),
                        dropped=size,
                        min_gain=min(runs),
                        max_gain=max(runs),
                    )
                )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    summary = pd.DataFrame(groups)
    for name, table in [
        ("summary", summary),
        ("by_place", pd.concat(locations)),
        ("by_issue", pd.concat(dates)),
        ("omissions", pd.DataFrame(windows)),
    ]:
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.8f")
    return summary


if __name__ == "__main__":
    print(evaluate().round(2).to_string(index=False))
