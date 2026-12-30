"""Run the historical flu admissions experiment in its own directory."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import argparse
import json
import zipfile


def setup(home, smoke=False, device="auto", workers=1):
    import torch
    from flstudy.data import c, ROOT
    from flstudy.fit import plan

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime or use cpu.")
    if workers < 1 or (device == "cuda" and workers != 1):
        raise ValueError("Choose at least one worker and exactly one on a GPU.")
    cfg = plan(smoke, device)
    out = Path(home).expanduser().resolve()
    if out == ROOT or out == ROOT / "results" or ROOT / "results" in out.parents:
        raise ValueError("Use a separate directory for reruns.")
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "plan.json"
    if saved.exists():
        if json.loads(saved.read_text()) != json.loads(json.dumps(cfg)):
            raise ValueError("Plan or environment changed. Choose a new run directory.")
    elif any(out.iterdir()):
        raise ValueError("Choose an empty run directory.")
    c.write_json(saved, cfg)
    info = dict(
        workers=workers,
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
    )
    c.write_json(out / "runtime.json", info)
    print(out, info, flush=True)
    return out, cfg


def finish(out, panel, x, y, cfg):
    from flstudy.data import c, ROOT
    from flstudy.freeze import freeze
    from flstudy.verify import verify, manifest
    from flstudy.report import build

    preview = freeze(out, panel, x, y, cfg)
    if preview is not None:
        print("Historical rehearsal", len(preview), "rows")
    report = build(out, panel.names)
    audit = verify(out)
    audit["viewer_rows"] = 4056
    audit["rehearsal_rows"] = 0 if preview is None else len(preview)
    c.write_json(out / "verification.json", audit)
    c.write_json(
        out / "source_hashes.json",
        {
            p.relative_to(ROOT).as_posix(): c.file_digest(p)
            for p in sorted(
                [
                    ROOT / "run.py",
                    *list((ROOT / "flstudy").glob("*.py")),
                    ROOT / "flstudy/report.html",
                ]
            )
        },
    )
    manifest(out, True)
    print("Verified", manifest(out), "files")
    return report, audit


def archive(out, zip_path):
    from flstudy.verify import manifest

    manifest(out)
    if Path(zip_path).resolve().is_relative_to(out.resolve()):
        raise ValueError("Save the archive outside the run.")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, "results/" + f.relative_to(out).as_posix())
    return Path(zip_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", type=Path, metavar="RUN_DIR")
    a = p.parse_args()
    if a.verify:
        from flstudy.verify import manifest, verify

        print("Verified files", manifest(a.verify))
        print(json.dumps(verify(a.verify), indent=2))
        return
    from flstudy.data import prepare, INPUTS, audit
    from flstudy.fit import train_all
    from flstudy.compare import evaluate
    from flstudy.verify import check_v1

    out, cfg = setup(
        a.out or ("runs/smoke" if a.smoke else "runs/full"),
        a.smoke,
        a.device,
        a.workers,
    )
    panel, x, y = prepare()
    check_v1(INPUTS)
    audit(x, y).to_csv(out / "splits.csv", index=False)
    train_all(out, x, y, cfg, a.workers)
    evaluate(out, x, y, cfg)
    page, checks = finish(out, panel, x, y, cfg)
    print((out / "decision.json").read_text())
    print(page)


if __name__ == "__main__":
    main()
