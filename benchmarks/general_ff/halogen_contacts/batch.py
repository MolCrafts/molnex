"""Produce fixed-geometry reference energies. No fitted-model inputs or inference."""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halogen_contacts import pilot
from halogen_contacts import quantum as q


def layout(book):
    mono = {}
    jobs = {}
    for row in book["records"]:
        label = row["key"]
        n = row["n"]
        for k, p in enumerate(row["poses"]):
            left = f"{row['left']}-{p['angle']}"
            right = row["right"]
            for sl, tag in ((slice(None, n), left), (slice(n, None), right)):
                z = row["z"][sl]
                x = np.array(p["x"][sl])
                z0, x0 = mono.setdefault(tag, (z, x))
                if z != z0 or np.max(abs((x - x0) - (x - x0)[0])) > 1e-12:
                    raise ValueError("Not a translation")
            name = f"{label}-{k}"
            jobs[name] = (row, k, left, right)
    if len(mono) != 36 or len(jobs) != 640:
        raise ValueError("Missing geometry")
    return mono, jobs


def record(path, tag):
    data = json.loads(path.read_bytes())
    if (
        data["source"] != q.DESIGN
        or data["tag"] != tag
        or data["engine"] != q.digest(Path(q.__file__))
    ):
        raise ValueError("Different data or code")
    return data


def metadata(tag):
    return dict(source=q.DESIGN, tag=tag, engine=q.digest(Path(q.__file__)))


def read_mono(folder, name):
    file = folder / (name + ".npz")
    item = record(folder / (name + ".json"), name)
    if q.digest(file) != item["density"]:
        raise ValueError("Monomer changed")
    with np.load(file, allow_pickle=False) as f:
        dm = f["density"]
    info = item["info"]
    if dm.shape != (info["basis"],) * 2 or not np.isfinite(dm).all():
        raise ValueError("Invalid monomer")
    return info, dm


def calculate_mono(job):
    folder, name, (z, x) = job
    path = folder / (name + ".json")
    if path.exists():
        read_mono(folder, name)
        return name, q.digest(path)
    q.validate_workers()
    info, dm = q.solve(z, x)
    file = folder / (name + ".npz")
    np.savez(file, density=dm)
    out = dict(**metadata(name), info=info, density=q.digest(file))
    stamp = q.write(path, out)
    print("single", name, round(info["seconds"], 2), info["rss_kib"], flush=True)
    return name, stamp


def calculate_pair(job):
    folder, name, (row, k, left, right) = job
    path = folder / row["role"] / (name + ".json")
    if not path.exists():
        q.validate_workers()
        monomers = [read_mono(folder / "mono", a) for a in (left, right)]
        start = time.monotonic()
        result = q.dimer(row, k, monomers)
        q.write(
            path,
            dict(
                **metadata(name),
                left=left,
                right=right,
                result=result,
                seconds=time.monotonic() - start,
            ),
        )
        gc.collect()
    data = record(path, name)
    block = data["result"]
    if (
        block["pose"] != k
        or block["identity"] != row["identity"]
        or data["left"] != left
        or data["right"] != right
        or block["key"] != row["key"]
    ):
        raise ValueError("Pair identity changed")
    return name, q.digest(path), block["combined"]["rss_kib"], block["combined"]["cycles"]


def authorize(root, manifest):
    path = root / "evidence/approved.json"
    if not manifest or q.digest(path) != manifest:
        raise ValueError("Unapproved computation")
    conf = json.loads(path.read_bytes())
    if (
        conf["code"] != q.digest(Path(__file__))
        or conf["source"] != q.DESIGN
        or conf["plan"] != q.PLAN
        or conf["workers"] > 20
        or conf["workers"] < 1
        or not conf["passed"]
    ):
        raise ValueError("Approval mismatch")
    folder = root / "pilot" / conf["pilot"]
    report = folder / "index.json"
    if q.digest(report) != conf["index"]:
        raise ValueError("Changed pilot")
    info = json.loads(report.read_bytes())
    if (
        info["source"] != q.DESIGN
        or info["code"] != q.digest(Path(pilot.__file__))
        or info["engine"] != q.digest(Path(q.__file__))
        or not info["passed"]
        or any(q.digest(folder / p) != h for p, h in info["files"].items())
    ):
        raise ValueError("Invalid pilot")
    return conf


def run(root, manifest):
    start = time.monotonic()
    q.validate_workers()
    approval = authorize(root, manifest)
    workers = approval["workers"]
    mono, jobs = layout(q.load(root))
    disk = shutil.disk_usage(os.environ["PYSCF_TMPDIR"]).free / 2**30
    if disk < workers * 3 or len(os.sched_getaffinity(0)) < workers * q.THREADS:
        raise ValueError("Insufficient resources")
    folder = root / "reference"
    for part in ("fit", "dev", "confirm", "mono"):
        (folder / part).mkdir(exist_ok=True, parents=True)
    if (folder / "manifest.json").exists():
        raise FileExistsError("Complete run")
    print("workers", workers, "tmp_free_GiB", disk, len(mono), len(jobs), flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        singles = dict(
            pool.map(calculate_mono, [(folder / "mono", name, v) for name, v in mono.items()])
        )
        for name in mono:
            read_mono(folder / "mono", name)
        order = sorted(jobs, key=lambda name: -sum(q.AO[z] for z in jobs[name][0]["z"]))
        pairs = {}
        peak = 0
        max_cycles = 0
        for name, stamp, rss, cycles in pool.map(
            calculate_pair, [(folder, n, jobs[n]) for n in order]
        ):
            peak = max(peak, rss)
            max_cycles = max(cycles, max_cycles)
            pairs[name] = stamp
            if len(pairs) % 8 == 0:
                print(
                    "pairs",
                    len(pairs),
                    round(time.monotonic() - start, 1),
                    peak,
                    max_cycles,
                    flush=True,
                )
    if set(singles) != set(mono) or set(pairs) != set(jobs):
        raise ValueError("Incomplete list")
    print(
        q.write(
            folder / "manifest.json",
            dict(
                approval=manifest,
                source=q.DESIGN,
                workers=workers,
                peak_rss_kib=peak,
                max_cycles=max_cycles,
                seconds=time.monotonic() - start,
                monomers=singles,
                records=pairs,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("manifest")
    run(**vars(p.parse_args()))
