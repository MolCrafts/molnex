"""Run each new exporter from an isolated, dependency-only Python process."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_sections import tables
from nonbonded.identity import digest, read, save
from offline import verify as old

POINTS = ("benzene-P2-point", "dmso-P2-point")
RIGID = ("butane-P2", "butane-S2", "ether-P2")
STARS = (
    "chloromethane-P2-256",
    "chloromethane-S2-256",
    "methane-P0-256",
    "methane-P2-256",
    "methane-P2-512",
    "cf4-P2-point",
    "sulfide-P2-point",
)
CHAINS = ("ethanol-P2-256", "methanol-P1-256", "ethane-S2-256", "dme-P2-512")
FAST = ("water-60A-S", "water-60A-P", "mix-60A-P", "mix-60A-S")
SPLIT = ("cluster-60A-P", "cluster-60A-S", "far-60A-P", "cluster-27A")


def suite(additions):
    yield from (("box", k) for k in FAST)
    yield from (("cluster", k) for k in SPLIT)
    yield from (("extended-box", k) for k in (*RIGID, *POINTS))
    yield from (("flexible", k) for k in (*STARS, *CHAINS))
    if "65A" in additions:
        yield from (("cluster", "cluster-65A-" + k) for k in ("S", "P"))
    if "72A" in additions:
        yield from (
            ("electrostatics", f"{kind}-72A-r{r}") for kind in ("sites", "energy") for r in range(3)
        )


def donor(a, k, fast):
    if k in FAST:
        return a.v63 / "package2" / k if fast else a.v61 / "newcheck1" / k / "full"
    if k in RIGID:
        return a.v75 / "kit1" / k if fast else a.v74 / "traj1" / (k + "-initial") / "input"
    if k in POINTS:
        code = k.removesuffix("-point") + "-initial"
        if fast:
            (path,) = (a.v75 / "points1").glob("*-" + code + "-quick-0")
            return path / "input"
        return a.v74 / "all1" / code / "input"
    if k in CHAINS and fast:
        return a.v79 / "kit1/native" / k
    if k in STARS:
        if k.endswith("-point"):
            tag = "quick" if fast else "strict"
            return a.v76 / (tag + "1") / (k.removesuffix("-point") + "-start-" + tag) / "input"
        if fast:
            return a.v76 / "kit1/native" / k
    if k in SPLIT and not fast:
        return (
            a.v61
            / "newcheck1"
            / ("regression/cluster-27A/regression" if k == "cluster-27A" else k + "/full")
        )
    return None


def verify_deck(folder, out, example):
    if read(folder / "inference.json") != out or out["graph_calls_per_step"] != 0:
        raise ValueError("Inconsistent graph provenance")
    if "deck" in out:
        d = read(folder / "deck.json", out["deck"])
        if d["network_calls_per_step"]:
            raise ValueError("Unexpected evaluation in native deck")
        old.verify_tree(folder, d["files"])
    if example:
        for k, v in old.index(folder).items():
            if digest(example / k) != v:
                raise ValueError((str(example), k, "Differs from checked export"))
    return old.index(folder)


def example(a, pair):
    backend, name = pair
    run = a.dest / name
    run.mkdir()
    request = a.kit / "requests" / (name + ".json")
    shutil.copyfile(request, run / "request.json")
    cmd = [backend, "request.json"]
    general = [a.kit / "ff.py", *cmd]
    limited = [a.dest / "stripped/ff.py", *cmd, "--weights", "selected"]
    plan = old.execute(run, [*general, "--plan"])
    selected = old.execute(run, [*general, "--slice", "selected"])
    raw = old.index(run / "selected")
    z = sorted(int(m.group(1)) for k in raw if (m := re.fullmatch(r"b8m/z([0-9]+)\.pt", k)))
    if (
        plan != selected
        or z != plan["elements"]
        or raw != plan["files"]
        or any(digest(a.kit / "weights" / k) != v for k, v in raw.items())
    ):
        raise ValueError((name, "Unexplained files or different elements"))
    points = name.startswith("sites-")
    flag = "--quick" if backend in ("flexible", "box", "extended-box") else "--compact"
    runs = {}
    for fast in (False,) if points else (False, True):
        key = flag[2:] if fast else "full"
        args = [flag] if fast else []
        ref = donor(a, name, fast)
        full = old.execute(run, [*general, *args, "--out", key])
        result = verify_deck(run / key, full, ref)
        partial = old.execute(run, [*limited, *args, "--out", key + "-only"])
        if full != partial or result != old.index(run / (key + "-only")):
            raise ValueError((name, key, "Slice changed numerical output"))
        if fast and flag == "--compact":
            tables.verify(run / "full", run / key)
        runs[key] = dict(
            files=result,
            graphs=full["graphs"],
            donor=digest(ref / "inference.json") if ref else None,
        )
    absent = None
    if name in (
        "butane-P2",
        "chloromethane-S2-256",
        "cluster-65A-P",
        "energy-72A-r2",
        "cluster-60A-P",
    ):
        detached = next(run / "selected" / k for k in raw if k.endswith(".npy"))
        detached.rename(run / "detached")
        try:
            absent = old.execute(run, [*limited, "--out", "hidden"], True)
            if (run / "hidden").exists() or "Traceback" in absent:
                raise ValueError("Output on missing weights")
        finally:
            (run / "detached").rename(detached)
    print(name, plan["elements"], list(runs), flush=True)
    return name, dict(target=backend, input=digest(request), plan=plan, runs=runs, missing=absent)


def invalid(a, task):
    i, (backend, k, change, extra) = task
    folder = a.dest / ("reject-" + str(i))
    folder.mkdir()
    req = read(a.kit / "requests" / (k + ".json"))
    req.update(change)
    save(folder / "rejected.json", req)
    error = old.execute(folder, [a.kit / "ff.py", backend, "rejected.json", *extra], True)
    if (folder / "out").exists() or not ("error:" in error or error.startswith("Cannot build")):
        raise ValueError((k, error))
    return dict(target=backend, request=k, change=change, options=extra, reason=error)


def negatives(heads):
    compact = ["--compact", "--out", "out"]
    quick = ["--quick", "--out", "out"]
    yield "box", "mix-60A-P", {}, compact
    yield "box", "water-60A-P", {}, ["--quick", "--plan"]
    yield "box", "mix-60A-S", {"permanent_rank": 0, "short_range": "30A"}, quick
    yield "cluster", "cluster-charge", {}, compact
    yield "cluster", "cluster-60A-P", {}, quick
    yield "cluster", "cluster-60A-P", {"short_range": "65A"}, ["--plan"]
    yield "cluster", "cluster-60A-P", {"permanent_rank": 1}, compact
    yield "extended-box", "butane-P2", {"penetration": False}, quick
    yield "extended-box", "butane-P2", {"short_range": "65A"}, quick
    yield "flexible", "methane-P2-256", {"harmonic": {}}, quick
    yield "flexible", "methane-P2-256", {"timestep_fs": 1.0}, quick
    yield "flexible", "ethanol-P2-256", dict(scale14={}), quick
    yield (
        "flexible",
        "methanol-P1-256",
        dict(scale14={"permanent_and_penetration": 0.5, "repulsion_and_dispersion": 0.5}),
        quick,
    )
    yield "charge", "charges", {}, quick
    if "72A" in heads:
        yield "electrostatics", "energy-72A-r2", {"polarization": True}, compact
        yield "electrostatics", "energy-72A-r1", {"steps": 1}, compact
        yield "electrostatics", "sites-72A-r0", {}, compact


def check(a):
    before = old.index(a.kit)
    if not 1 <= a.workers <= 6 or a.dest.exists():
        raise ValueError("Expected 1 to 6 workers in a fresh directory")
    headers = read(a.kit / "sources.json")
    heads = headers["additions"]
    (a.dest / "stripped").mkdir(parents=True)
    shutil.copytree(a.kit / "src", a.dest / "stripped/src")
    shutil.copyfile(a.kit / "ff.py", a.dest / "stripped/ff.py")
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        records = dict(executor.map(lambda x: example(a, x), suite(heads)))
        rejected = list(executor.map(lambda x: invalid(a, x), enumerate(negatives(heads))))
    if before != old.index(a.kit) or (a.dest / "stripped/weights").exists():
        raise ValueError("Contaminated CPU validation")
    print(
        save(
            a.dest / "audit.json",
            dict(program=digest(__file__), files=before, samples=records, rejected=rejected),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "dest", "v61", "v63", "v74", "v75", "v76", "v79"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    check(p.parse_args())
