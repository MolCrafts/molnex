"""Re-export each 74 trajectory case twice in isolated Python processes."""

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
    program = a.kit / "box74.py"
    cmd = [program, src, "--base", a.base]
    if offline.sha(src) != trial["inputs"]["request.json"]:
        raise ValueError("Different example")
    plan = offline.execute(dest, [*cmd, "--plan"])
    selected = offline.execute(dest, [*cmd, "--slice", "selected"])
    files = offline.index(dest / "selected")
    if plan != selected or plan["files"] != files:
        raise ValueError("Incorrect selection or unexpected weights")
    elements = sorted(int(m[1]) for k in files if (m := re.fullmatch(r"b8m/z(\d+)\.pt", k)))
    if plan["elements"] != elements or any(k.startswith("60A/") for k in files) != tag.endswith(
        "2"
    ):
        raise ValueError("Wrong readout or elements")
    given = offline.execute(dest, [*cmd, "--out", "full"])
    isolated = [program, src, "--base", a.dest / "stripped", "--weights", "selected"]
    actual = offline.execute(dest, [*isolated, "--out", "restricted"])
    if (
        given != actual
        or not all(given[k] == v for k, v in plan.items())
        or offline.index(dest / "full") != trial["inputs"]
        or offline.index(dest / "restricted") != trial["inputs"]
    ):
        raise ValueError(("Full and restricted deployment differ", tag))
    failures = []
    if tag in ("ether-P2", "butane-P0"):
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
        for i, patch in enumerate(
            (
                dict(penetration=False),
                dict(velocity_A_fs={}),
                dict(box_A=24.0),
                dict(short_range="off"),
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
    if len(table["cases"]) != 10:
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
    token = dict(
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
