"""Generate or audit PBE0 targets, with one signed catalog per purpose.

The optimizer can access development files only. The confirmation set lives in
a different directory and never contributes to gradients or model selection.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path

import challenge_qm
import numpy as np
from challenge_qm import BASIS, digest

import qm_provenance
from production.quantum import CALC, SCALES
from production.recover_qm import compute, live_usage

REGISTER = "bf9263ec2d80cb20fe93e2c07876402d3b8a4d261817579dbf0b34530afc0fca"


def panels(root, stamp):
    lock = root / "panels.json"
    if digest(lock) != stamp:
        raise ValueError("Different data lock")
    desc = json.loads(lock.read_bytes())
    if (
        digest(root / "evidence/acceptance.md") != REGISTER
        or desc["acceptance"] != REGISTER
        or desc["calculator"] not in (CALC, qm_provenance.MOLPY)
        or desc["purpose"] not in ("confirm", "train")
    ):
        raise ValueError("Different purpose or calculator")
    out = {}
    for name in ("independent", "alternate"):
        d = root / name
        f = d / "panel.json"
        key = desc["panels"][name]
        if digest(f) != key or (d / "panel.sha256").read_text().split()[0] != key:
            raise ValueError(name)
        info = json.loads(f.read_bytes())
        rows = info["records"]
        n = desc["per_charge"][name]
        if (
            n < 1
            or digest(d / "selection.json") != info["selection"]
            or digest(d / "points.npz") != info["points_sha256"]
            or info["acceptance"] != REGISTER
            or info["method"] != "density-fitted RKS PBE0"
            or info["basis"] != BASIS
            or info["grid_level"] != 4
            or info["spin"] != 0
            or tuple(info["scales"]) != SCALES
            or info["origin"] != "geometric centre"
            or Counter(v["net"] for v in rows) != {k: n for k in (-1, 0, 1)}
            or len({v["group"] for v in rows}) != len(rows)
            or len({v["uid"] for v in rows}) != len(rows)
        ):
            raise ValueError(f"Invalid sample {name}")
        out[name] = {v["uid"]: v for v in rows}
        for uid, v in out[name].items():
            held = int(v["group"][:8], 16) / 2**32 >= 0.8
            if held != (desc["purpose"] == "confirm") or v["band"] != f"medium_{v['net']}":
                raise ValueError("Scaffold partition mismatch")
            x = np.asarray(v["x"])
            if (
                x.shape != (len(v["z"]), 3)
                or not np.isfinite(x).all()
                or np.max(abs(x.mean(0))) > 1e-9
            ):
                raise ValueError("Invalid coordinates")
            if name == "independent":
                if "reference" not in v:
                    raise ValueError(uid)
            else:
                src = out["independent"][uid]
                if (
                    info["primary"] != desc["panels"]["independent"]
                    or any(v[k] != src[k] for k in ("group", "net", "smiles", "z", "graph"))
                    or v["x"] == src["x"]
                    or "reference" in v
                    or not 0.2 <= v["rmsd"] < float("inf")
                ):
                    raise ValueError("Pose reuse error")
    if desc["purpose"] == "confirm":
        if desc["per_charge"]["independent"] != 256 or desc["per_charge"]["alternate"] > 192:
            raise ValueError("Invalid confirmatory sample")
    elif set(out["independent"]) != set(out["alternate"]):
        raise ValueError("Unpaired training set")
    return desc, out


def check(row, values, points, key, *, calculator=CALC):
    qm_provenance.calculator(values, calculator)
    target = sum(row["z"]) - row["net"]
    delta = abs(float(values["electrons"]) - target)
    if (
        str(values["panel_hash"]) != key
        or str(values["version"]) != "2.15.1"
        or bool(values["iodine"]) != (53 in row["z"])
        or target % 2
        or not delta < 1e-6
        or not float(values["seconds"]) > 0
        or values["dipole"].shape != (3,)
        or not np.isfinite(
            [
                *values["dipole"],
                float(values["energy"]),
                float(values["homo"]),
                float(values["seconds"]),
            ]
        ).all()
    ):
        raise ValueError("Invalid PBE0 target")
    count = 0
    for s in SCALES:
        surf = points[row["uid"] + "_base_" + str(s)]
        y = values[str(s)]
        if (
            y.ndim != 1
            or surf.shape != (len(y), 3)
            or len(y) == 0
            or not np.isfinite(surf).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Invalid ESP")
        count += len(y)
    return dict(
        points=count,
        net=row["net"],
        electron_error=delta,
        homo=float(values["homo"]),
        positive_homo=bool(values["homo"] > 0),
        newton=bool(values["newton"]),
        seconds=float(values["seconds"]),
    )


def audit(root, desc, books, *, partial):
    data = {}
    stats = {}
    names = ["independent", "alternate"] if desc["purpose"] == "confirm" else ["alternate"]
    for name in names:
        result = {}
        with np.load(root / name / "points.npz") as points:
            for uid, row in books[name].items():
                ref = root / name / (uid + "_base.npz")
                if partial and not ref.is_file():
                    continue
                with np.load(ref) as v:
                    m = check(row, v, points, desc["panels"][name], calculator=desc["calculator"])
                result[uid] = dict(sha256=digest(ref), **m)
        data[name] = result
        block = result.values()
        stats[name] = dict(
            frames=len(block),
            expected=len(books[name]),
            points=sum(v["points"] for v in block),
            max_electron_error=max((v["electron_error"] for v in block), default=None),
            newton=sum(v["newton"] for v in block),
            positive_homo=dict(Counter(v["net"] for v in block if v["positive_homo"])),
            wall_per_frame_sum_s=sum(v["seconds"] for v in block),
        )
    return dict(**desc, references=data, stats=stats)


def run(root, stamp, workers, *, verify_only):
    desc, books = panels(root, stamp)
    if (
        version("pyscf") != "2.15.1"
        or (not verify_only and desc["calculator"] != qm_provenance.writer(challenge_qm))
        or not 1 <= workers <= 20
        or os.environ.get("OMP_NUM_THREADS") != "4"
    ):
        raise ValueError("Different environment")
    start = time.monotonic()
    before = audit(root, desc, books, partial=True)
    items = []
    for name, good in before["references"].items():
        for uid, v in books[name].items():
            if uid in good:
                continue
            # challenge_qm returns a legacy source-dipole diagnostic after writing
            # the target. Ignore that diagnostic on a different conformation.
            job = dict(v, reference=books["independent"][uid]["reference"])
            items.append((root / name, job, 4, desc["panels"][name], SCALES))
    count = len(items)
    print(
        "purpose",
        desc["purpose"],
        stamp,
        "todo",
        count,
        "workers",
        workers,
        "cpu",
        len(os.sched_getaffinity(0)),
        flush=True,
    )
    if count and verify_only:
        raise ValueError("Incomplete run")
    items.sort(key=lambda item: -sum(3 if z == 1 else 8 if z < 11 else 12 for z in item[1]["z"]))
    last = start
    done = 0
    failures = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {pool.submit(compute, j): (j[0].name, j[1]["uid"]) for j in items[-4:] + items[:-4]}
        pending = set(jobs)
        while pending:
            ready, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            now = time.monotonic()
            if now - last >= 60 or last == start and now - start >= 28:
                print(
                    "resources", round(now - start, 1), done, len(pending), live_usage(), flush=True
                )
                last = now
            for f in ready:
                name, uid = jobs[f]
                try:
                    actual, duration, newton, elapsed, peak = f.result()
                    if actual != uid:
                        raise ValueError("Different task")
                except Exception as e:
                    failures.append((name, uid))
                    print("FAIL", name, uid, repr(e), flush=True)
                    continue
                done += 1
                print(
                    done,
                    round(time.monotonic() - start, 2),
                    name,
                    uid,
                    duration,
                    newton,
                    elapsed,
                    peak,
                    flush=True,
                )
    if failures or done != count:
        raise ValueError(failures)
    final = audit(root, desc, books, partial=False)
    file = root / "cpu/references.json"
    report = json.dumps(final, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if file.exists():
        if file.read_text() != report:
            raise ValueError("Different audit")
    else:
        if verify_only:
            raise FileNotFoundError(file)
        tmp = file.with_suffix(".tmp")
        tmp.write_text(report)
        tmp.replace(file)
    print("verified", final["stats"], digest(file), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    run(args.root, args.stamp, args.workers, verify_only=args.verify_only)
