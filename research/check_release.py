"""Check packaged sources, recompute the decision and re-predict from every fit."""

import ast
import json
from pathlib import Path
import tempfile
import torch
import numpy as np
import pandas as pd
from flstudy.data import ROOT, INPUTS, KEY, Q, BLOCKS, prepare, split, features, audit
from flstudy.fit import load, infer
from flstudy.freeze import predict
from flstudy.verify import require, sha, verify, manifest, check_v1

R = ROOT / "results"


def notebook_parity():
    doc = json.loads(
        (ROOT.parent / "ForecastLedger_Study.ipynb").read_text(encoding="utf8")
    )
    expected = {
        "inputs/overall.csv",
        "tests/test_replay.py",
        "later.py",
        "more_history.py",
        "teams.py",
        "stability.py", "phase.py", "paired.py", "tests/test_phase.py",
        "tests/test_teams.py",
        "page_data.py",
        "page_build.py",
        "site/page.html",
        "site/style.css",
        "site/app.js",
        "flstudy/fit.py",
        "flstudy/compare.py",
        "flstudy/data.py",
        "flstudy/verify.py",
        "flstudy/freeze.py",
    }
    written = set()
    for entry in doc["cells"]:
        if entry["cell_type"] != "code":
            continue
        cell = "".join(entry["source"])
        if not cell.startswith("%%writefile "):
            ast.parse(cell)
            continue
        first, body = cell.split("\n", 1)
        name = first.split()[1]
        require(name in expected and name not in written, f"Unexpected source {name}")
        written.add(name)
        source = ROOT / name
        if name == "page_build.py" or name.startswith("site/"):
            source = ROOT.parent / "src/forecastledger" / name
        require(body == source.read_text(encoding="utf8"), f"Stale copy of {name}")
        if name.endswith(".py"):
            ast.parse(body)
    require(written == expected, "Missing source in notebook")
    require(sha(ROOT / "flstudy/core.py") in json.dumps(doc), "Missing core digest")
    print("Notebook source parity", len(written), "files")


def review():
    """A separate expression of the predeclared gate and tie break."""
    s = pd.read_csv(R / "selection.csv").set_index("model")
    control = s.loc["C0"]
    order = ["C1", "C2", "C3", "T1", "T2", "T3", "L1", "L2", "blend", "calibrated"]
    ok = []
    for k in order:
        d = s.loc[k]
        eligible = (
            d.rows == control.rows
            and d.winter < control.winter
            and d.abs_error <= control.abs_error
            and d.rising_dates >= 3
            and d.rise <= 1.05 * control.rise
        )
        require(eligible == bool(d.allowed), f"Eligibility {k}")
        if eligible:
            ok.append(k)
    bound = 1.01 * min(s.loc[k, "wis"] for k in ok)
    finalists = [k for k in ok if s.loc[k, "wis"] <= bound]
    winner = min(
        finalists,
        key=lambda k: (
            k in ("blend", "calibrated"),
            s.loc[k, "parameters"],
            s.loc[k, "abs_error"],
            order.index(k),
        ),
    )
    decision = json.loads((R / "decision.json").read_text())
    require(
        decision["mode"] == "full" and decision["challenger"] == winner,
        "Wrong research selection",
    )
    require(
        json.loads((R / "candidate/bundle.json").read_text())["model"] == winner,
        "Wrong bundle",
    )
    print("Decision", winner)


def replay_models():
    p, x, y = prepare()
    audit(x, y)
    cfg = json.loads((R / "plan.json").read_text())
    forecasts = pd.read_parquet(R / "forecasts.parquet")
    torch.set_num_threads(1)
    keys = forecasts.set_index(["block", "model"] + KEY).sort_index()
    count = 0
    for block in BLOCKS:
        _, _, test, _ = split(x, y, block)
        for v in cfg["variants"]:
            for seed in cfg["seeds"]:
                model, meta = load(R / "fits" / block / v / str(seed))
                require(
                    (meta["variant"], meta["block"], meta["seed"]) == (v, block, seed),
                    "Wrong fit",
                )
                saved = keys.loc[(block, f"{v}.{seed}")].reindex(
                    pd.MultiIndex.from_frame(test[KEY])
                )
                np.testing.assert_allclose(
                    infer(model, meta, test), saved[Q].to_numpy(), rtol=1e-5, atol=0.001
                )
                count += 1
    print("Reloaded and matched", count, "replay fits")
    folder = R / "candidate"
    cut = pd.Timestamp(json.loads((folder / "bundle.json").read_text())["fit_before"])
    rows = features(p, cut)
    saved = pd.read_csv(
        R / "rehearsal" / str(cut.date()) / "preview.csv",
        dtype={"location": str},
        parse_dates=["origin", "target_end"],
    )
    preview = predict(folder, rows.iloc[::-1]).sort_values(KEY)
    np.testing.assert_allclose(
        preview[Q], saved.sort_values(KEY)[Q], rtol=1e-5, atol=0.001
    )
    pd.testing.assert_frame_equal(
        preview[KEY].reset_index(drop=True),
        saved.sort_values(KEY)[KEY].reset_index(drop=True),
        check_dtype=False,
    )
    for invalid in [
        rows.iloc[1:],
        rows.assign(y=0),
        rows.assign(origin=cut - pd.Timedelta(days=7)),
    ]:
        try:
            predict(folder, invalid)
        except ValueError:
            continue
        raise ValueError("An invalid request was accepted")
    print("Verified rehearsal and invalid input checks", len(preview), "forecasts")


def main():
    import shutil
    from flstudy.report import build, PAGE

    print("Run manifest", manifest(R), "files")
    for file, h in json.loads((R / "source_hashes.json").read_text()).items():
        require(sha(ROOT / file) == h, f"Source changed {file}")
    notebook_parity()
    check_v1(INPUTS)
    print("Scoring", verify(R)["scores"])
    review()
    replay_models()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in (
            "forecasts.parquet",
            "labels.parquet",
            "selection.csv",
            "bootstrap.csv",
            "overall.csv",
            "decision.json",
        ):
            shutil.copy2(R / name, tmp / name)
        payload = (
            (R / PAGE)
            .read_text(encoding="utf8")
            .split('<script id="ledger" type="application/json">')[1]
            .split("</script>")[0]
        )
        require(
            build(tmp, json.loads(payload)["places"]).read_bytes()
            == (R / PAGE).read_bytes(),
            "Dashboard changes on rebuild",
        )
    print("Report regenerated exactly")


if __name__ == "__main__":
    main()
