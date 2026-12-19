"""Apply one measured CPU placement to a live, explicitly identified MPI water trial."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep

import numpy as np

import native_water_placement as test
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from rank_water import overlap, series

BEFORE = (29, 30, 33, 34)
AFTER = (29, 30, 26, 27)


def proof(root, dest, token):
    p = read(root / "records/placement.json", token)
    require(
        len(token) == 64
        and p["permitted"]
        and len(p["trials"]) == 6
        and p["output"] == "P36-6-np4-2137"
        and p["driver"] == digest(Path(test.__file__))
        and p["terms"] == digest(Path(overlap.__file__))
        and p["spec"] == digest(Path(series.__file__).with_name("RECOVERY.md")),
        "No verified placement trial",
    )
    rows = {k: [] for k in test.PLACEMENTS}
    for j, (kind, row) in enumerate(zip(test.ORDER, p["trials"], strict=True)):
        d = dest / f"{j:02d}-{kind}"
        item = read(d / "status.json", row["status"])
        require(
            row["kind"] == kind
            and item["pass_native"]
            and not item["exit"]
            and item["native"] == p["binary"]
            and item["cores"] == test.PLACEMENTS[kind]
            and all(digest(d / k) == v for k, v in (item["inputs"] | item["outputs"]).items())
            and row["prefix"]["through"] == 256,
            "Unverified performance test",
        )
        rows[kind].append(row["seconds"])
    t = {k: float(np.median(x)) for k, x in rows.items()}
    require(t == p["times"] and max(t["one"], t["two"]) <= 0.8 * t["across"], "No measured benefit")
    return p


def identity(pid, target, engine, core):
    proc = Path("/proc") / str(pid)
    require(
        proc.stat().st_uid == os.geteuid()
        and (proc / "cwd").resolve() == target.resolve()
        and (proc / "exe").resolve() == engine.resolve()
        and (proc / "cmdline").read_bytes().strip(b"\0").split(b"\0")[1:]
        == [b"-in", b"system.in", b"-screen", b"none"],
        "Not this simulation",
    )
    tids = sorted(int(f.name) for f in (proc / "task").iterdir())
    require(
        tids and all(os.sched_getaffinity(t) == {core} for t in tids), "Unexpected process binding"
    )
    return dict(pid=pid, threads=tids, start=(proc / "stat").read_text().split()[21])


def occupancy():
    targets = set(AFTER) - set(BEFORE)
    siblings = {
        c: [
            int(v)
            for v in Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
            .read_text()
            .split(",")
        ]
        for c in targets
    }
    if siblings != {26: [26, 410], 27: [27, 411]}:
        raise ValueError("Unexpected host or topology")

    def counters():
        observed = {}
        for line in Path("/proc/stat").read_text().splitlines():
            tag, *values = line.split()
            if not tag.startswith("cpu") or not tag[3:].isdigit():
                continue
            ticks = list(map(int, values[:8]))
            observed[int(tag[3:])] = np.array([sum(ticks), ticks[3]])
        return observed

    current = counters()
    sleep(1.0)
    next_sample = counters()
    busy = {}
    for cpu in sorted({v for group in siblings.values() for v in group}):
        total, idle = next_sample[cpu] - current[cpu]
        require(0 <= idle <= total and total > 0, "Invalid utilization sample")
        busy[str(cpu)] = float((total - idle) / total)
    return busy


def move(a):
    p = proof(a.root, a.dest, a.token)
    trial = a.main / "production" / p["output"]
    output = a.root / "records/rebind.json"
    require(
        len(set(a.pids)) == 4
        and not output.exists()
        and not (trial / "status.json").exists()
        and all(digest(trial / k) == v for k, v in p["inputs"].items())
        and len(set(test.l3(c) for c in AFTER)) == 1
        and set(AFTER) <= os.sched_getaffinity(0)
        and digest(a.lmp) == p["binary"][0],
        "Wrong simulation, host, input or executable",
    )
    busy = occupancy()
    print("Target CPU load", busy, flush=True)
    if not a.dry:
        require(max(busy.values()) <= 0.1, "Target CPU busy. No change.")
    prior = overlap.thermo((trial / "log.lammps").read_bytes())
    prefix = overlap.same_rows(b"\n".join(prior), b"\n".join(prior), False)
    data = [identity(pid, trial, a.lmp, core) for pid, core in zip(a.pids, BEFORE, strict=True)]
    current = {
        "trial": p["output"],
        "target_busy": busy,
        "before": BEFORE,
        "after": AFTER,
        "ranks": data,
        "test": a.token,
        "utc": datetime.now(timezone.utc).isoformat(),
        "prefix": prefix,
        "program": digest(Path(__file__)),
        "inputs": p["inputs"],
    }
    print(current)
    if a.dry:
        return
    changed = {}
    start = monotonic()
    try:
        for pid, info, old, new in zip(a.pids, data, BEFORE, AFTER, strict=True):
            if old == new:
                continue
            require(identity(pid, trial, a.lmp, old) == info, "Stale process")
            for t in info["threads"]:
                changed[t] = old
                os.sched_setaffinity(t, {new})
        after = [identity(pid, trial, a.lmp, c) for pid, c in zip(a.pids, AFTER, strict=True)]
        require(
            after == data
            and all(digest(trial / k) == v for k, v in p["inputs"].items())
            and overlap.thermo((trial / "log.lammps").read_bytes())[: len(prior)] == prior,
            "Process, trajectory or input changed",
        )
        print(save(output, dict(current, elapsed=monotonic() - start)))
    except BaseException:
        for t, k in changed.items():
            if (Path("/proc") / str(t) / "cwd").resolve() == trial.resolve():
                os.sched_setaffinity(t, {k})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "main", "lmp", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("token")
    parser.add_argument("pids", type=int, nargs=4)
    parser.add_argument("--dry", action="store_true")
    move(parser.parse_args())
