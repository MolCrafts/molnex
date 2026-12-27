"""Interleave measurements of unmodified LAMMPS with strictly equivalent input files."""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import molpy as mp
import numpy as np

from native_sections import tables
from native_tables import frames
from nonbonded.identity import digest, read, save

SPEC = "ef1ec7732abbdc22a7b7173e86cb1af3dbd7d2d29c97a389bebc3878134544b1"
ENGINE = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"
TIMER = Path(__file__).with_name("native_table_timer.py").resolve()
SAMPLES = (5, 41, 42, 66, 73, 76, 78, 100, 105, 129, 137, 146, 152, 157, 223, 260)


def fixtures(a):
    for arm in "PS":
        for i in (100, *(v for v in SAMPLES if v != 100)):
            tag = f"{arm.lower()}60r2-{i:04d}"
            (folder,) = list(a.dev.glob(f"*/{tag}/first"))
            yield tag, folder, i == 100
        for name in ("cluster", "water", "mix"):
            tag = f"{name}-60A-{arm}"
            yield tag, a.md / tag / "full", name == "cluster"
        tag = arm + "60"
        yield "03b-" + tag, a.three / tag / "03b" / "abc" / "input", False


def check_dump(path, steps, count):
    """Check every coordinate and force row in the finite and bulk layouts."""
    layouts = (
        ("id",) + frames.POSITION + frames.FORCE,
        frames.IDENTITY + frames.UNWRAPPED + frames.FORCE,
    )
    with mp.io.lammps.LammpsDumpReader(path) as reader:
        if len(reader) != len(steps) or not len(reader):
            raise ValueError("Invalid frame count")
        fields = tuple(reader[0]["atoms"].keys())
        if fields not in layouts:
            raise ValueError("Unexpected forces or positions")
        for step, frame in zip(steps, reader, strict=True):
            frames.dump_rows(frame, fields, count, step=step)


def native(a, src, dest, data):
    files = data["files"]
    cfg = dict(
        launcher=[sys.executable, "-I", "-S", str(TIMER)],
        executable=str(a.lmp),
        timeout=360,
        env_vars={"OMP_NUM_THREADS": "1"},
    )
    runner = mp.engine.LammpsEngine(config=mp.config.load_config({"engine": {"lammps": cfg}}))
    paths = [src / "system.in", *[src / k for k in sorted(files) if k != "system.in"]]
    dest.mkdir()
    start = perf_counter()
    result = runner.run(paths, workdir=dest, capture_output=True)
    duration = perf_counter() - start
    measured = read(dest / "elapsed.json")
    if (
        result.returncode
        or result.stderr.strip()
        or measured["rss_kib"] <= 0
        or not 0 < measured["native"] <= duration
        or any(digest(dest / k) != h for k, h in files.items())
    ):
        raise ValueError("Failed native measurement")
    log = dest / "log.lammps"
    text = log.read_text()
    report = mp.io.read_lammps_log(log)
    if (
        not text.startswith("LAMMPS (30 Sep 2026)")
        or "WARNING:" in text
        or "ERROR:" in text
        or report.warnings
        or len(report.runs) != 1
        or "Dangerous builds = 0" not in text
        or not text.splitlines()[-1].startswith("Total wall time:")
    ):
        raise ValueError("Unexpected native log")
    (stride,) = re.findall(r"^thermo (\d+)$", text, re.M)
    (wall,) = re.findall(
        r"Loop time of (\S+) on 1 procs for " + str(data["steps"]) + " steps with", text
    )
    t = report.runs[0].thermo
    np.testing.assert_array_equal(t["Step"], np.arange(0, data["steps"] + 1, int(stride)))
    dump = dest / "frames.dump"
    if not np.isfinite(t.rows).all():
        raise ValueError("Nonfinite thermodynamic quantities")
    system = mp.io.read_lammps_data(
        src / "system.data", atom_style="amoeba" if "system.prm" in files else "full"
    )
    check_dump(dump, t["Step"], system["atoms"].n_rows)
    stats = dict(
        measured,
        staged=duration,
        loop=float(wall),
        dump=digest(dump),
        log=digest(log),
        frames=len(t),
    )
    return stats, t.rows


def evaluate(a, tag, src, expanded, folder):
    base, identity, _ = tables.source(src)
    modes = ("original", "both")
    if expanded:
        modes += ("split", "ranges")
    times = []
    control = None
    for r in range(1 if a.pilot else 3):
        order = list(modes)
        if r == 1 or (r == 2 and tag.endswith("S")):
            order.reverse()
        elif r == 2:
            order = order[1:] + order[:1]
        for key in order:
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                work = Path(temp)
                inp = src
                elapsed = 0.0
                record = base
                if key != "original":
                    inp = work / "prepared"
                    start = perf_counter()
                    record = tables.compile_deck(src, inp, key)
                    elapsed = perf_counter() - start
                    if record["parent"] != identity:
                        raise ValueError("Changed input")
                stats, t = native(a, inp, work / "engine", record)
                if control is None:
                    control = stats["dump"], t
                if control[0] != stats["dump"] or not np.array_equal(control[1], t):
                    raise ValueError(
                        (tag, key, "Native outputs differ", np.max(np.abs(t - control[1])))
                    )
                if key == "original":
                    size = sum((src / k).stat().st_size for k in record["files"])
                    pairs = len(tables.parse((src / "system.in").read_text(), 100000, True)[1])
                    commands = pairs
                else:
                    size = record["output_bytes"]
                    pairs = record["pairs"]
                    commands = record["commands"]
                item = dict(
                    stats,
                    mode=key,
                    replica=r,
                    compile=elapsed,
                    steps=record["steps"],
                    size=size,
                    count=len(record["files"]),
                    pairs=pairs,
                    commands=commands,
                    curves=record["curves"],
                )
                times.append(item)
                print(
                    tag,
                    r,
                    key,
                    commands,
                    round(stats["native"], 4),
                    stats["rss_kib"],
                    round(elapsed, 4),
                    flush=True,
                )
    return dict(tag=tag, parent=identity, entries=times)


def run(a):
    if (
        digest(a.root / "evidence/spec.md") != SPEC
        or digest(a.lmp) != ENGINE
        or len(os.sched_getaffinity(0)) != 1
    ):
        raise ValueError("Unregistered protocol, binary or CPU allocation")
    sign = dict(
        protocol=SPEC,
        engine=ENGINE,
        program=digest(__file__),
        timer=digest(TIMER),
        converter=digest(tables.__file__),
        core=list(os.sched_getaffinity(0))[0],
        pilot=a.pilot,
    )
    a.work.mkdir(parents=True, exist_ok=True)
    records = {}
    for tag, src, expanded in fixtures(a):
        if a.pilot and tag != "p60r2-0100":
            continue
        out = a.root / ("pilot" if a.pilot else "cases") / (tag + ".json")
        if out.exists():
            x = read(out)
            if x["sign"] != sign or x["parent"] != digest(src / "deck.json"):
                raise ValueError("Existing run has different inputs")
            records[tag] = digest(out)
            continue
        with tempfile.TemporaryDirectory(dir=a.work) as temp:
            item = evaluate(a, tag, src, expanded, Path(temp))
        records[tag] = save(out, dict(item, sign=sign))
    if len(records) != (1 if a.pilot else 40):
        raise ValueError("Missing native cases")
    print(
        save(
            a.root / "records" / ("pilot.json" if a.pilot else "cases.json"),
            dict(sign=sign, cases=records),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "dev", "md", "three", "lmp"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args())
