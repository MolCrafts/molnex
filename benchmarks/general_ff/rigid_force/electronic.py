"""Replay the exact 27 dimer SCFs with analytic gradients. No learned quantities enter here."""

from __future__ import annotations

import gc
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from generalization.dft import method, versions
from rigid_force import gradient
from rigid_force.references import (
    GRAD,
    MONO,
    PILOT,
    POSES,
    certify,
    digest,
    pilot_ids,
    poses,
    read,
    settings,
    validate,
    write,
)

STATE = {}
DEFAULTS = dict(energy=0.001, net=0.002)


@lru_cache(maxsize=256)
def isolated(name):
    folder = STATE["base"] / "qm/isolated"
    path = folder / (name + ".npz")
    meta = read(path.with_suffix(".json"), STATE["mono"][name]["file"])
    v = STATE["data"]["orientations"][name]
    if (
        meta["name"] != name
        or digest(path) != meta["array"]
        or meta["input"] != POSES
        or meta["pilot"] != PILOT
        or meta["report"]["electron_error"] > 1.0e-7
    ):
        raise ValueError("Unverified monomer density")
    with np.load(path, allow_pickle=False) as f:
        dm = f["dm"]
    n = meta["report"]["nao"]
    if dm.shape != (n, n) or not np.isfinite(dm).all():
        raise ValueError("Wrong AO order")
    z = STATE["data"]["monomers"][v["id"]]["z"]
    return z, np.asarray(v["x"]), dm


def initialize(base, qm, split, limits):
    STATE.clear()
    isolated.cache_clear()
    data = poses(base)
    info = settings(base, qm)
    if (
        info["config"] != method()
        or versions(True) != info["status"]
        or digest(Path(gradient.__file__)) != GRAD
    ):
        raise ValueError("Wrong software stack")
    import cupy as cp

    cp.get_default_memory_pool().set_limit(size=22 * 2**30)
    expected = read(base / "qm" / (split + ".json"), info["partitions"][split])
    mono = read(base / "qm/isolated.json", MONO)
    STATE.update(
        base=base,
        data=data,
        mono=mono["records"],
        refs=expected["records"],
        split=split,
        limits=limits,
        qm=qm,
    )


def reference(i):
    p = STATE["data"]["records"][i]
    split = STATE["split"]
    path = STATE["base"] / "qm" / split / (str(i) + ".json")
    h = STATE["refs"][str(i)]["file"]
    prior = read(path, h)
    if (
        p["split"] != split
        or prior["partition"] != split
        or prior["pair"] != p["pair"]
        or prior["input"] != POSES
        or prior["pilot"] != PILOT
        or len(prior["values"]) != 3
    ):
        raise ValueError("Different dimer reference")
    return p, prior, h


def compute(i, gpu=True):
    p, prior, stamp = reference(i)
    rows = []
    for pose, record in zip(p["poses"], prior["values"], strict=True):
        za, xa, da = isolated(pose["a"])
        zb, xb, db = isolated(pose["b"])
        orientations = STATE["data"]["orientations"]
        if (
            p["left"] != orientations[pose["a"]]["id"]
            or p["right"] != orientations[pose["b"]]["id"]
        ):
            raise ValueError("Different ordering")
        x = np.concatenate((xa, xb + pose["shift"]))
        if record["initial"] not in ("fragment", "default"):
            raise ValueError("Unknown SCF initialization")
        first = block_diag(da, db) if record["initial"] == "fragment" else None
        report, _ = gradient.gradient(za + zb, x, len(za), method(), gpu, first)
        report["initial"] = record["initial"]
        delta, net = validate(record, report, p["basis"], STATE["limits"])
        report.update(energy_error=delta, translation=net)
        if gpu:
            import cupy as cp

            report["pool"] = cp.get_default_memory_pool().total_bytes()
        rows.append(report)
        gc.collect()
    return dict(
        input=POSES,
        gradient=GRAD,
        qm=STATE["qm"],
        pair=p["pair"],
        split=p["split"],
        index=i,
        source=stamp,
        values=rows,
    )


def pool(base, qm, split, workers, limits, **options):
    if workers not in (1, 2):
        raise ValueError("Unsupported concurrency")
    return ProcessPoolExecutor(
        workers,
        mp_context=mp.get_context("spawn"),
        initializer=initialize,
        initargs=(base, qm, split, limits),
        **options,
    )


def speed(base, root, qm, gpu_hash):
    gpu, errors = certify(root, gpu_hash)
    status = settings(base, qm)
    if gpu["provenance"] != status["status"] or gpu["settings"] != status["config"]:
        raise ValueError("Stale calibration")
    print("pilot errors", errors, flush=True)
    ids = pilot_ids(poses(base)["records"])
    trials = []
    poses0 = None
    for workers in (1, 2):
        with pool(base, qm, "fit", workers, DEFAULTS) as client:
            warm = list(client.map(compute, ids[:2]))
            t = time.monotonic()
            rows = list(client.map(compute, ids))
            total = time.monotonic() - t
        values = [r for p in rows for r in p["values"]]
        peak = max(r["pool"] for r in values)
        net = max(r["translation"] for r in values)
        delta = max(r["energy_error"] for r in values)
        forces = np.array([r["force"] for r in values])
        if poses0 is None:
            poses0 = forces.copy()
        repeat = max(
            float(abs(poses0 - forces).max()),
            float(
                abs(forces[:6] - np.array([r["force"] for p in warm for r in p["values"]])).max()
            ),
        )
        if repeat > 1.0e-4 or peak * workers > 60 * 2**30:
            raise ValueError("Gradient disagreement or inadequate HBM")
        result = dict(
            workers=workers,
            count=len(values),
            seconds=total,
            frames_s=len(values) / total,
            peak=peak,
            net=net,
            energy=delta,
            repeat=repeat,
        )
        print("speed", result, flush=True)
        trials.append(dict(**result, rows=rows))
    h = write(
        root / "evidence/speed.json",
        dict(
            qm=qm,
            pilot=gpu_hash,
            validation=errors,
            panels=ids,
            code=digest(Path(__file__)),
            trials=trials,
        ),
    )
    print(h, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("qm")
    p.add_argument("gpu_hash")
    speed(**vars(p.parse_args()))
