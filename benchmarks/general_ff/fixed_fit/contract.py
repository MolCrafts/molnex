"""Immutable input ledger for fitting one small readout against frozen graph embeddings.

The only data dependency for the accelerator is a reviewed NPZ, JSON metadata
and a training protocol. Any code or task dependency change invalidates the
preflight. Full data access and held-out evaluation live outside this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

SEED = 137
SMOKE = 192
RESUME = 128
BENCHMARK_STEPS = 48
TINY = 512
BUCKETS = ("small", "mid", "large", "fit")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, expected=None):
    if expected and digest(path) != expected:
        raise ValueError(f"Digest mismatch {path}")
    return json.loads(path.read_bytes())


def serialized(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def signature(obj):
    return hashlib.sha256(serialized(obj)).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".new")
    staged.write_bytes(serialized(obj))
    os.replace(staged, path)
    return digest(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tiny_steps(model):
    """Allow a longer bounded overfit when fitting increments on a trained head."""
    steps = getattr(model, "TINY_STEPS", TINY)
    require(
        type(steps) is int and TINY <= steps <= min(model.TOTAL, 2048),
        "Invalid tiny-set update budget",
    )
    return steps


def files(src):
    return {str(p.relative_to(src)): digest(p) for p in sorted(src.rglob("*.py"))}


def manifest(root, model):
    meta = read(root / "evidence/task.json")
    require(
        meta["name"] == model.NAME and meta["files"] == files(root / "src"), "Compiled code changed"
    )
    here = Path(__file__).resolve()
    require(
        here == (root / "src/fixed_fit/contract.py").resolve()
        and Path(model.__file__).resolve()
        == (root / "src" / meta["module"] / "kernel.py").resolve(),
        "Mixed execution environment",
    )
    require(meta["protocol"] == digest(root / "evidence/training.md"), "Fitting protocol changed")
    h = read(root / "cache/fitting.json", meta["inputs"])
    require(
        h["arrays"] == digest(root / "cache/fitting.npz") and h["protocol"] == meta["protocol"],
        "Cache mismatch",
    )
    require(
        len(model.ARMS) == model.SHAPE[1] == len(set(model.ARMS))
        and model.TOTAL % model.REPORT == 0,
        "Invalid shape",
    )
    return dict(
        profile=digest(root / "evidence/task.json"),
        inputs=meta["inputs"],
        arrays=h["arrays"],
        name=model.NAME,
        arms=list(model.ARMS),
        shape=list(model.SHAPE),
        steps=model.TOTAL,
        tasks=list(model.TASKS),
        caps=list(model.CAPS),
        report=model.REPORT,
        seed=SEED,
        tolerance=model.TOL,
        smoke=SMOKE,
        resume=RESUME,
        tiny=tiny_steps(model),
    )


def load(root, device):
    h = read(root / "evidence/task.json")
    meta = read(root / "cache/fitting.json", h["inputs"])
    path = root / "cache/fitting.npz"
    require(
        meta["arrays"] == digest(path)
        and meta["protocol"] == digest(root / "evidence/training.md"),
        "Stale inputs",
    )
    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    require(all(np.isfinite(v).all() for v in a.values()), "Nonfinite inputs")
    return meta, a


def setup(device):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch._dynamo.config.cache_size_limit = 32
    common = dict(
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        float="fp64",
        threads=torch.get_num_threads(),
        device=device,
    )
    if device == "cpu":
        return common
    require(
        device == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Expected one CUDA device",
    )
    props = torch.cuda.get_device_properties(0)
    require(
        "A100" in props.name
        and props.total_memory >= 76 * 2**30
        and (props.major, props.minor) == (8, 0),
        "Uncalibrated accelerator",
    )
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    return dict(
        **common,
        name=props.name,
        bytes=props.total_memory,
        capability=[8, 0],
        driver=driver,
        cuda=torch.version.cuda,
        count=torch.cuda.device_count(),
    )
