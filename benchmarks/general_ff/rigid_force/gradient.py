"""Calibration only. Check force sign, moving integration grids and rigid translations."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import molpy as mp
import numpy as np
from pyscf.data.nist import BOHR

from generalization.dft import KCAL, PILOT, method, scf, versions

INDICES = (0, 1, 3, 4, 12, 20)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gradient(z, x, n, configuration, gpu, first=None):
    start = time.monotonic()

    def record(mol, solver, dm, result):
        deriv = solver.nuc_grad_method()
        deriv.grid_response = True
        deriv.auxbasis_response = True
        value = deriv.kernel()
        if gpu and hasattr(value, "get"):
            value = value.get()
        f = -np.asarray(value, float) * KCAL / BOHR
        if f.shape != x.shape or not np.isfinite(f).all():
            raise ValueError("Invalid forces")
        left, right = f[:n].sum(0), f[n:].sum(0)
        net = left + right
        result.update(
            force=(0.5 * (right - left)).tolist(),
            net=net.tolist(),
            wall=time.monotonic() - start,
        )

    return scf(z, x, configuration, gpu, first=first, observe=record)


def pilot(task):
    idx, item, gpu, h = task
    z, x, n = item["z"], np.asarray(item["x"]), item["n"]
    config = method()
    r, dm = gradient(z, x, n, config, gpu)
    axis = mp.op.normalize(mp.op.centroid(x[n:]) - mp.op.centroid(x[:n]))

    # Translate in opposite directions to target 1/2(F_B - F_A).
    def shifted(step):
        delta = 0.5 * step * axis
        y = np.concatenate(
            (
                mp.op.transform_points(x[:n], np.eye(3), -delta),
                mp.op.transform_points(x[n:], np.eye(3), delta),
            )
        )
        t, _ = scf(z, y, config, gpu, first=dm)
        return t["energy"]

    positive = shifted(h)
    negative = shifted(-h)
    fd = -(positive - negative) * KCAL / (2 * h)
    pred = float(axis @ np.asarray(r["force"]))
    r.update(
        index=idx,
        axis=axis.tolist(),
        finite_difference=fd,
        gradient=pred,
        delta=pred - fd,
        step=h,
        plus=positive,
        minus=negative,
    )
    print(
        "probe",
        idx,
        r["nao"],
        round(r["wall"], 2),
        np.linalg.norm(r["net"]),
        fd,
        pred,
        r["delta"],
        flush=True,
    )
    return r


def calibrate(src, target, gpu, workers):
    if digest(src) != PILOT:
        raise ValueError("Not the registered DES training pilot")
    data = json.loads(src.read_bytes())["records"]
    tasks = [(i, data[i], gpu, 0.001) for i in INDICES]
    status = versions(gpu)
    if not 1 <= workers <= (1 if gpu else 4):
        raise ValueError("Capacity")
    print(status, flush=True)
    if workers > 1:
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            values = list(pool.map(pilot, tasks))
    else:
        values = list(map(pilot, tasks))
    metrics = dict(
        input=PILOT,
        provenance=status,
        settings=method(),
        unit_KCAL=KCAL,
        unit_BOHR=BOHR,
        program=digest(Path(__file__)),
        probes=values,
    )
    target.write_text(json.dumps(metrics, sort_keys=True, allow_nan=False, indent=2) + "\n")
    print(digest(target), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--workers", default=1, type=int)
    a = p.parse_args()
    calibrate(a.source, a.target, a.gpu, a.workers)
