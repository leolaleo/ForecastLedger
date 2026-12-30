"""Paired GRU fits. Only training rows and their observed outcomes enter fit()."""

import json
import os
import platform
import pyarrow, sklearn
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .data import c, EXTRA, BLOCKS, SOURCES, ROOT, split

VARIANTS = ("C0", "C1", "C2", "C3", "T1", "T2", "T3", "L1", "L2")
ORDER = (*VARIANTS[1:], "blend", "calibrated")
RULES = dict(
    trigger=0.60,
    weight=0.25,
    min_dates=12,
    min_rows=300,
    max_rising_loss=1.05,
    near_tie=1.01,
    min_rising_dates=3,
)


def plan(smoke, device):
    return dict(
        mode="smoke" if smoke else "full",
        blocks=BLOCKS,
        variants=VARIANTS,
        sources=SOURCES,
        epochs=2 if smoke else 20,
        seeds=[17] if smoke else list(c.SEEDS),
        batch=128,
        lr=0.001,
        decay=0.0001,
        clip=1.0,
        rules=RULES,
        device=device,
        python=platform.python_version(),
        pyarrow=pyarrow.__version__,
        sklearn=sklearn.__version__,
        torch=str(torch.__version__),
        pandas=c.pd.__version__,
        numpy=np.__version__,
        xgboost=c.xgb.__version__,
        code={
            p.name: c.file_digest(p)
            for p in sorted(Path(__file__).parent.glob("*.py"))
            if p.name in ("data.py", "fit.py", "core.py")
        },
    )


def settings(x, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    fields = (
        EXTRA[:2] if variant == "T1" else EXTRA if variant in ("T2", "T3", "L2") else []
    )
    t = c.fit_transforms(x)
    t["extra"] = {
        f: [
            float(x[f].mean()) if x[f].notna().any() else 0.0,
            float(x[f].std(ddof=0)) if x[f].std(ddof=0) > 0 else 1.0,
        ]
        for f in fields
    }
    t["variant"] = variant
    return t


def arrays(x, t):
    if {"y", "label_vintage"} & set(x):
        raise ValueError("Outcomes in feature matrix")
    v = t["variant"]
    a = c.gru_arrays(x, t)
    if v in ("C1", "C3", "T3"):
        a["context"][:, 3:5] = 0
    if v in ("C2", "C3", "T3"):
        a["context"][:, 5:7] = 0
    for field, (mu, sd) in t["extra"].items():
        missing = x[field].isna()
        a["context"] = np.column_stack(
            [a["context"], ((x[field] - mu) / sd).fillna(0), missing]
        ).astype(np.float32)
    if not np.isfinite(a["context"]).all():
        raise ValueError("Invalid context")
    return a


def count_quantiles(z, anchor):
    return torch.expm1(torch.log1p(anchor[:, None]) + z).clamp_min(0)


def fit(x, y, variant, seed, cfg):
    c.seed_everything(seed)
    shuffle = torch.Generator().manual_seed(seed)
    device = cfg["device"]
    t = settings(x, variant)
    inputs = [torch.from_numpy(a).to(device) for a in arrays(x, t).values()]
    anchor = torch.tensor(x.anchor_count.to_numpy(), dtype=torch.float32, device=device)
    raw = variant in ("L1", "L2")
    target = torch.tensor(
        y if raw else c.log_change(y, x.anchor_count),
        dtype=torch.float32,
        device=device,
    )
    scale = max(1.0, float(np.mean(y))) if raw else 1.0
    model = c.QuantileGRU(len(t["locations"]), inputs[2].shape[1]).to(device)
    start = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log = []
    for epoch in range(1, cfg["epochs"] + 1):
        tick = time.perf_counter()
        total, norms, clipped = 0.0, [], 0
        model.train()
        for i in torch.randperm(len(x), generator=shuffle).split(cfg["batch"]):
            i = i.to(device)
            opt.zero_grad(set_to_none=True)
            z = model(*(part[i] for part in inputs))
            if raw:
                z = count_quantiles(z, anchor[i])
                clipped += int((z <= 0).sum())
            loss = c.pinball_loss(z, target[i]) / scale
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["clip"], error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(i)
            norms.append(float(norm))
        if not np.isfinite(total) or max(norms) <= 0:
            raise ArithmeticError("Invalid loss or no learning")
        log.append(
            dict(
                epoch=epoch,
                loss=total / len(x),
                gradient=np.mean(norms),
                clipped=clipped / (5 * len(x)),
                seconds=time.perf_counter() - tick,
            )
        )
    change = sum(
        float((a - b.detach()).abs().sum()) for a, b in zip(start, model.parameters())
    )
    if not np.isfinite(change) or change <= 0:
        raise ArithmeticError("Weights did not update correctly")
    return model.cpu(), dict(
        settings=model.settings,
        transforms=t,
        scale=scale,
        epochs=log,
        weight_change=change,
        parameters=sum(p.numel() for p in model.parameters()),
        cuda_peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
    )


def load(folder):
    folder = Path(folder)
    meta = json.loads((folder / "fit.json").read_text())
    if c.file_digest(folder / "weights.pt") != meta["weights_sha256"]:
        raise ValueError("Weights differ from the training receipt")
    net = c.QuantileGRU(**meta["settings"])
    net.load_state_dict(
        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    )
    return net.eval(), meta


def infer(net, meta, x):
    return c.to_counts(
        c.predict_gru(net, arrays(x, meta["transforms"])), x.anchor_count
    )


def task(args):
    folder, block, v, seed, cfg, fingerprint, train, y, test = args
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / "fit.json"
    if note.exists():
        meta = json.loads(note.read_text())
        if meta["fingerprint"] != fingerprint:
            raise ValueError(
                f"Stale training cache at {folder}. Use a fresh directory."
            )
    else:
        model, meta = fit(train, y, v, seed, cfg)
        torch.save(model.state_dict(), folder / "weights.tmp")
        os.replace(folder / "weights.tmp", folder / "weights.pt")
        meta.update(
            seed=seed,
            block=block,
            variant=v,
            fingerprint=fingerprint,
            train_rows=len(train),
            weights_sha256=c.file_digest(folder / "weights.pt"),
        )
        np.save(folder / "check.npy", infer(model, meta, test))
        c.write_json(note, meta)
    model, meta = load(folder)
    q = infer(model, meta, test)
    np.testing.assert_allclose(q, np.load(folder / "check.npy"), rtol=1e-5, atol=0.001)
    return f"{block} {v} seed {seed}  {sum(r['seconds'] for r in meta['epochs']):.1f}s"


def train_all(root, x, labels, cfg, workers=1, variants=VARIANTS):
    if cfg["device"] == "cuda" and workers != 1:
        raise ValueError("Use a single worker per GPU")
    torch.set_num_threads(1)
    for block in BLOCKS:
        train, y, test, _ = split(x, labels, block)
        # Only training outcomes and the unlabeled input schema affect a fit.
        fp = c.digest_of(
            [cfg, block, train.v2_hash.tolist(), y.tolist(), test.v2_hash.tolist()]
        )
        tasks = []
        for v in variants:
            for seed in cfg["seeds"]:
                folder = root / "fits" / block / v / str(seed)
                tasks.append(
                    (
                        folder,
                        block,
                        v,
                        seed,
                        cfg,
                        c.digest_of([fp, v, seed]),
                        train,
                        y,
                        test,
                    )
                )
        if workers == 1:
            for args in tasks:
                print(task(args), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for result in pool.map(task, tasks):
                    print(result, flush=True)
