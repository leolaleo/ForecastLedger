"""Out-of-time forecasts, paired comparisons and the locked research decision."""

import numpy as np
import pandas as pd
import torch
from .data import c, INPUTS, KEY, Q, BLOCKS, split
from .fit import VARIANTS, ORDER, RULES, infer, load

CASES = ["2025-12-17", "2025-12-31", "2026-01-07", "2026-01-14"]


def blend(x, model, base):
    use = (x.decline_share.to_numpy() >= RULES["trigger"]) & (
        model[:, 2] > x.anchor_count.to_numpy()
    )
    w = np.where(use, RULES["weight"], 1.0)[:, None]
    return w * model + (1.0 - w) * base, use


def correction(past, labels, boundary):
    moves = (
        {} if not len(past) else c.fit_range_correction(past[KEY + Q], labels, boundary)
    )
    for h in ["1", "2", "3"]:
        item = moves.setdefault(h, dict(rows=0, dates=0))
        item["active"] = (
            item["rows"] >= RULES["min_rows"] and item["dates"] >= RULES["min_dates"]
        )
        if not item["active"]:
            item.update({q: 0.0 for q in c.SIDES})
    return moves


def make_predictions(root, x, labels, cfg):
    """Keep the scoring labels separate from model inputs and all saved quantiles."""
    torch.set_num_threads(1)
    out, past, history, moves = [], [], [], {}
    for block, (cut, _) in BLOCKS.items():
        train, y, test, _ = split(x, labels, block)
        base = c.fit_baselines(train, y)
        q = {m: c.predict_baseline(test, base, m) for m in ("persistence", "seasonal")}
        trans = c.fit_transforms(train)
        trees = c.fit_trees(
            train, y, trans, c.TREE_TRIALS["depth3"], c.TREE_COMMON, 17, threads=1
        )
        q["trees"] = c.to_counts(
            c.predict_trees(trees, test, trans)[0], test.anchor_count
        )
        groups = (
            train.groupby("location")
            .anchor_count.mean()
            .rank(pct=True, method="average")
        )
        rows = test[
            KEY
            + [
                "anchor",
                "anchor_count",
                "prior_count",
                "v2_hash",
                "regime",
                "latest_change",
                "decline_share",
                "neighbors",
                "acceleration",
                "decline_change",
                "off_high",
            ]
        ].copy()
        rows["volume"] = np.where(rows.location.map(groups) > 0.5, "larger", "smaller")
        for v in VARIANTS:
            seeds = []
            for seed in cfg["seeds"]:
                folder = root / "fits" / block / v / str(seed)
                net, meta = load(folder)
                if (meta["block"], meta["variant"], meta["seed"]) != (block, v, seed):
                    raise ValueError(f"Wrong checkpoint at {folder}")
                forecasts = infer(net, meta, test)
                np.testing.assert_allclose(
                    forecasts, np.load(folder / "check.npy"), atol=0.001, rtol=1e-5
                )
                seeds.append(forecasts)
                q[f"{v}.{seed}"] = forecasts
                for epoch in meta["epochs"]:
                    history.append(
                        dict(
                            block=block,
                            model=v,
                            seed=seed,
                            parameters=meta["parameters"],
                            weight_change=meta["weight_change"],
                            **epoch,
                        )
                    )
            q[v] = np.mean(seeds, axis=0)
        q["blend"], trigger = blend(test, q["T2"], q["persistence"])
        moves[block] = correction(
            pd.concat(past) if past else [], labels, pd.Timestamp(cut)
        )
        q["calibrated"] = c.widen(q["T2"], test.horizon.to_numpy(), moves[block])
        q["calibrated"][:, 2] = q["T2"][:, 2]
        q["calibrated"][:, :2] = np.minimum(q["calibrated"][:, :2], q["T2"][:, 2:3])
        q["calibrated"][:, 3:] = np.maximum(q["calibrated"][:, 3:], q["T2"][:, 2:3])
        active = test.horizon.map(lambda h: moves[block][str(h)]["active"]).to_numpy()
        q["calibrated"][~active] = q["T2"][~active]
        for name, quantiles in q.items():
            data = rows.assign(
                model=name,
                block=block,
                trigger=trigger if name == "blend" else False,
                adjusted=active if name == "calibrated" else False,
            )
            data[Q] = quantiles
            out.append(data)
            if name == "T2":
                past.append(data)
        if block in ("A", "B"):
            public = pd.read_parquet(INPUTS / "replay.parquet")
            ref = public.loc[(public.model == "gru") & (public.block == block), KEY + Q]
            v1 = rows.merge(ref, on=KEY, validate="one_to_one", how="left")
            out.append(
                v1.assign(model="v1", block=block, trigger=False, adjusted=False)
            )
    c.write_json(root / "calibration.json", moves)
    pd.DataFrame(history).to_csv(root / "training.csv", index=False)
    df = pd.concat(out, ignore_index=True)
    check(df)
    df.to_parquet(root / "forecasts.parquet", index=False)
    return df


def check(df):
    values = df[Q].to_numpy()
    if df.duplicated(KEY + ["model"]).any() or not np.isfinite(values).all():
        raise ValueError("Missing, duplicate or infinite predictions")
    if (values < 0).any() or (np.diff(values, axis=1) < 0).any():
        raise ValueError("Negative or crossed quantiles")
    for k, block in df.groupby("block"):
        n = block.groupby("model").size()
        if n.nunique() != 1 or n.iloc[0] != block[KEY].drop_duplicates().shape[0]:
            raise ValueError(f"Unpaired methods in {k}")


def score(df, labels):
    joined = df.merge(labels, on=KEY, how="left", validate="many_to_one")
    if joined.label_status.isna().any():
        raise ValueError("Incomplete labels table")
    a = joined[joined.label_status == "observed"].reset_index(drop=True)
    a = a.join(c.score_rows(a.y.to_numpy(), a[Q].to_numpy()).reset_index(drop=True))
    a["below"] = a.y < a.q025
    a["above"] = a.y > a.q975
    a["big"] = a.abs_error.ge(1000 - 1e-6)
    a["extreme"] = a.abs_error.ge(2000 - 1e-6)
    for col, label in [("q500", "predicted"), ("y", "actual")]:
        gap = a[col] - a.anchor_count
        a[label] = np.select([gap > 1e-6, gap < -1e-6], ["up", "down"], "flat")
    a["wrong"] = ((a.predicted == "up") & (a.actual == "down")) | (
        (a.predicted == "down") & (a.actual == "up")
    )
    a["wrong_error"] = a.wrong * a.abs_error
    return a


def summary(a, by):
    r = (
        a.groupby(["model"] + by, observed=True)
        .agg(
            rows=("wis", "size"),
            dates=("origin", "nunique"),
            WIS=("wis", "mean"),
            MAE=("abs_error", "mean"),
            median_abs=("abs_error", "median"),
            p90=("abs_error", lambda v: v.quantile(0.90)),
            bias=("error", "mean"),
            cover50=("in_50", "mean"),
            cover95=("in_95", "mean"),
            width50=("width_50", "mean"),
            width95=("width_95", "mean"),
            below=("below", "mean"),
            above=("above", "mean"),
            over1000=("big", "sum"),
            over2000=("extreme", "sum"),
            opposite=("wrong", "sum"),
            wrong_total=("wrong_error", "sum"),
            abs_total=("abs_error", "sum"),
            triggered=("trigger", "sum"),
            corrected=("adjusted", "sum"),
        )
        .reset_index()
    )
    r["opposite_share"] = r.wrong_total / r.abs_total.replace(0, np.nan)
    return r


def choose(a, log):
    """Give each date equal weight within a block, then each block equal weight."""
    a = a[a.model.isin(["C0", *ORDER, "persistence", "trees", "seasonal"])]
    daily = (
        a.groupby(["model", "block", "origin", "regime"])[["wis", "abs_error"]]
        .mean()
        .reset_index()
    )
    blocked = daily.groupby(["model", "block"])[["wis", "abs_error"]].mean()
    rank = blocked.groupby(level=0).mean()
    rank["winter"] = blocked.xs("A", level="block").abs_error
    rising = daily[daily.regime == "rising"]
    rank["rise"] = rising.groupby("model").abs_error.mean()
    rank["rising_dates"] = rising.origin.nunique()
    rank["rows"] = a.groupby("model").size()
    ref = rank.loc["C0"]
    rank["allowed"] = (
        rank.index.isin(ORDER)
        & (rank.abs_error <= ref.abs_error)
        & (rank.winter < ref.winter)
        & (rank.rows == ref.rows)
        & (rank.rising_dates >= RULES["min_rising_dates"])
        & (rank.rise <= RULES["max_rising_loss"] * ref.rise)
    )
    rank["rules"] = rank.index.isin(["blend", "calibrated"]).astype(int)
    sizes = log.groupby("model").parameters.max().to_dict()
    rank["parameters"] = [
        sizes.get(m, sizes["T2"] if m in ("blend", "calibrated") else 0)
        for m in rank.index
    ]
    options = rank[rank.allowed].copy()
    winner = None
    if not options.empty:
        options["order"] = [ORDER.index(m) for m in options.index]
        tied = options[options.wis <= options.wis.min() * RULES["near_tie"]]
        winner = tied.sort_values(["rules", "parameters", "abs_error", "order"]).index[
            0
        ]
    return rank.sort_values("wis").reset_index(), winner


def uncertainty(dates):
    """Resample forecast origins together across locations, targets and methods."""
    wide = dates.pivot(index=["block", "origin"], columns="model", values="WIS")
    out = []
    for length in (2, 4, 6):
        rng = np.random.default_rng(17)
        total = np.zeros((2000, len(wide.columns)))
        for _, part in wide.groupby(level=0):
            n = len(part)
            starts = rng.integers(
                0, n - length + 1, size=(2000, int(np.ceil(n / length)))
            )
            take = (starts[:, :, None] + np.arange(length)).reshape(2000, -1)[:, :n]
            total += part.to_numpy()[take].sum(axis=1)
        total /= len(wide)
        for m in wide.columns:
            for other in ("v1", "persistence"):
                if m == other:
                    continue
                diff = (
                    total[:, wide.columns.get_loc(m)]
                    - total[:, wide.columns.get_loc(other)]
                )
                lo, hi = np.quantile(diff, [0.025, 0.975])
                delta = wide[m] - wide[other]
                out.append(
                    dict(
                        model=m,
                        reference=other,
                        length=length,
                        mean=delta.mean(),
                        low=lo,
                        high=hi,
                        dates_won=(delta < -1e-6).sum(),
                        ties=(delta.abs() <= 1e-6).sum(),
                    )
                )
    return pd.DataFrame(out)


def evaluate(root, x, labels, cfg):
    df = make_predictions(root, x, labels, cfg)
    answers = df[KEY].drop_duplicates().merge(labels, on=KEY, validate="one_to_one")
    answers.to_parquet(root / "labels.parquet", index=False)
    scored = score(df, answers)
    seed = scored.model.str.contains(".", regex=False)
    slim = scored[~seed].copy()
    ab = slim[slim.block.isin(["A", "B"])].copy()
    base = ab[ab.model == "persistence"].wis.mean()
    totals = summary(ab, [])
    totals["skill"] = 1 - totals.WIS / base
    totals = totals.sort_values("WIS")
    tables = {
        "overall": totals,
        "by_seed": summary(scored[seed], ["block"]),
        "by_block": summary(slim, ["block"]),
        "by_origin": summary(slim, ["block", "origin"]),
        "training_periods": summary(slim[slim.model != "v1"], ["regime"]),
        "correction": summary(
            slim[slim.model.isin(["T2", "calibrated"])], ["block", "adjusted"]
        ),
    }
    for field in ("horizon", "regime", "volume", "location", "month"):
        if field == "month":
            ab[field] = ab.origin.dt.strftime("%Y-%m")
        tables["by_" + field] = summary(ab, [field])
    dates = summary(ab, ["block", "origin"])
    tables["bootstrap"] = uncertainty(dates)
    dif = dates.pivot(index="origin", columns="model", values="WIS")
    gap = dif.sub(dif.persistence, axis=0)
    tables["leave_one_out"] = ((gap.sum() - gap) / (len(gap) - 1)).reset_index()
    tables["cumulative_gap"] = gap.cumsum().reset_index()
    tables["worst_dates"] = (
        gap.stack()
        .rename("WIS_gap")
        .reset_index()
        .sort_values("WIS_gap", ascending=False)
        .groupby("model")
        .head(5)
    )
    tables["direction"] = (
        ab.groupby(["model", "predicted", "actual"]).size().reset_index(name="rows")
    )
    tables["cases"] = (
        ab[(ab.origin.isin(pd.to_datetime(CASES))) & (ab.horizon == 2)]
        .assign(
            up=lambda z: z.predicted == "up",
            fell=lambda z: z.actual == "down",
            closer=lambda z: z.abs_error < (z.y - z.anchor_count).abs() - 1e-6,
        )
        .groupby(["model", "origin", "target_end"])
        .agg(
            forecast_sum=("q500", "sum"),
            outcome_sum=("y", "sum"),
            up=("up", "sum"),
            fell=("fell", "sum"),
            closer=("closer", "sum"),
            MAE=("abs_error", "mean"),
        )
        .reset_index()
    )
    tables["reliability"] = pd.concat(
        [
            ab.assign(observed=ab.y <= ab[q])
            .groupby(["model", "horizon"])["observed"]
            .mean()
            .reset_index()
            .assign(nominal=t)
            for q, t in zip(Q, c.QUANTILES)
        ],
        ignore_index=True,
    )
    rank, winner = choose(slim, pd.read_csv(root / "training.csv"))
    tables["selection"] = rank
    for title, table in tables.items():
        table.to_csv(root / (title + ".csv"), index=False)
    c.write_json(
        root / "decision.json",
        dict(
            mode=cfg["mode"],
            challenger=winner if cfg["mode"] == "full" else None,
            preview=(winner or "T2") if cfg["mode"] == "full" else "T2",
            published=False,
            live=False,
            scope="Retrospective development only",
        ),
    )
    return ab, rank, winner
