"""Re-export each 79 trajectory case twice in isolated Python processes."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline import verify as offline


def one(a, tag, trial):
    dest = a.dest / tag
    dest.mkdir()
    src = a.kit / "requests" / (tag + ".json")
    program = a.kit / "flex79.py"
    cmd = [program, src, "--base", a.base]
    if trial["quick"]:
        cmd.append("--quick")
    if offline.sha(src) != trial["inputs"]["request.json"]:
        raise ValueError("Different example")
    plan = offline.execute(dest, [*cmd, "--plan"])
    selected = offline.execute(dest, [*cmd, "--slice", "selected"])
    files = offline.index(dest / "selected")
    if plan != selected or plan["files"] != files:
        raise ValueError("Incorrect selection or unexpected weights")
    elements = sorted(int(m[1]) for k in files if (m := re.fullmatch(r"b8m/z(\d+)\.pt", k)))
    _, mode, count = tag.split("-")
    version = "60A" if mode[1] == "2" else "30A"
    arm = "four_mutual" if mode[0] == "P" else "four_static"
    expected = {f"{version}/{p}" for p in ("manifest.json", "projection.npz", arm + ".npy")}
    inputs = json.loads(src.read_bytes())
    if (
        plan["elements"] != elements
        or plan["arm"] != arm
        or inputs["steps"] != int(count)
        or inputs["short_range"] != version
        or inputs["permanent_rank"] != int(mode[1])
        or inputs["polarization"] != (mode[0] == "P")
        or {k for k in files if not k.startswith("b8m/")} != expected
    ):
        raise ValueError("Wrong readout or elements")
    given = offline.execute(dest, [*cmd, "--out", "full"])
    isolated = [program, src, "--base", a.dest / "stripped", "--weights", "selected"]
    if trial["quick"]:
        isolated.append("--quick")
    actual = offline.execute(dest, [*isolated, "--out", "restricted"])
    if (
        given != actual
        or not all(given[k] == v for k, v in plan.items())
        or offline.index(dest / "full") != trial["inputs"]
        or offline.index(dest / "restricted") != trial["inputs"]
    ):
        raise ValueError(("Full and restricted deployment differ", tag))
    failures = []
    if tag in ("ethanol-P2-256", "methanol-P0-256"):
        k = next(p for p in files if re.fullmatch(r"b8m/z\d+\.pt", p))
        w = dest / "selected" / k
        spare = dest / "spare"
        w.rename(spare)
        try:
            failures.append(offline.execute(dest, [*isolated, "--out", "unavailable"], True))
        finally:
            spare.rename(w)
        if (dest / "unavailable").exists():
            raise ValueError("Silent fallback to available weights")
        req = json.loads(src.read_bytes())
        label = req["templates"][0]["name"]
        missing = json.loads(json.dumps(req["harmonic"]))
        missing[label]["dihedrals"].pop()
        duplicate = json.loads(json.dumps(req["harmonic"]))
        q = duplicate[label]["dihedrals"]
        q[1] = list(reversed(q[0][:4])) + q[0][4:]
        for i, patch in enumerate(
            (
                dict(penetration=False),
                dict(velocity_A_fs={}),
                dict(box_A=24.0),
                dict(short_range="off"),
                dict(harmonic={}),
                dict(timestep_fs=0.2),
                dict(harmonic=missing),
                dict(harmonic=duplicate),
                dict(scale14={"permanent_and_penetration": 0.5, "repulsion_and_dispersion": 5 / 6}),
                dict(scale14={"permanent_and_penetration": 0.0, "repulsion_and_dispersion": 0.0}),
            )
        ):
            bad = dest / f"invalid-{i}.json"
            bad.write_text(json.dumps(dict(req, **patch)))
            failures.append(offline.execute(dest, [program, bad, "--base", a.base, "--plan"], True))
    size = sum((dest / "selected" / k).stat().st_size for k in files)
    print(tag, "exact", given["graphs"], given["retained_r1_parameters"], len(failures), flush=True)
    return tag, dict(
        plan=plan, bytes=size, graphs=given["graphs"], report=trial["report"], rejected=failures
    )


def main(a):
    if (
        not 1 <= a.workers <= 4
        or not all(p.is_absolute() for p in (a.base, a.dest, a.kit))
        or offline.sha(a.kit / "SHA256SUMS") != a.stamp
        or sys.flags.no_site != 1
    ):
        raise ValueError("Use absolute input roots and a clean -S interpreter")
    expected = {
        k: v for v, k in (s.split("  ", 1) for s in (a.kit / "SHA256SUMS").read_text().splitlines())
    }
    offline.verify_tree(a.kit, expected)
    table = json.loads((a.kit / "index.json").read_bytes())
    if len(table["cases"]) != 22 or len(table["points"]) != 20:
        raise ValueError("Incomplete fixture set")
    a.dest.mkdir()
    bare = a.dest / "stripped"
    shutil.copytree(a.base / "src", bare / "src")
    shutil.copyfile(a.base / "SHA256SUMS", bare / "SHA256SUMS")
    if (bare / "weights").exists():
        raise ValueError("Contaminated code-only base")
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        running = [pool.submit(one, a, k, r) for k, r in table["cases"].items()]
        results = dict(f.result() for f in running)
    static = {}
    for tag, stamp in table["points"].items():
        s = a.dest / (tag + "-point")
        if s.exists():
            raise ValueError("Output already exists")
        args = [
            a.kit / "flex79.py",
            a.kit / "requests" / (tag + "-point.json"),
            "--base",
            a.base,
            "--out",
            s,
        ]
        offline.execute(a.dest, args)
        if offline.sha(s / "inference.json") != stamp:
            raise ValueError(("Strict point mismatch", tag))
        static[tag] = stamp
        print(tag, "point restored", flush=True)
    token = dict(
        static=static,
        program=offline.sha(Path(__file__)),
        kit=a.stamp,
        cases=results,
        interpreter=os.path.basename(sys.executable),
    )
    path = a.dest / "verified.json"
    path.write_text(json.dumps(token, allow_nan=False, sort_keys=True) + "\n")
    print(offline.sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("--workers", type=int, default=2)
    main(p.parse_args())
