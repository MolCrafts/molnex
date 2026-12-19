"""Controlled per-step NVE costs of exported tables. No model imports or model files."""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from pair_panel import digest, read, write

from bulk_md import series
from native_cloud import execute
from native_grid import relocate
from native_medium import ENGINE, LIBRARY, MODES, checked_engine
from native_tables import frames
from native_tables.frames import patch

START = "68c6ff96b316a28b1d31e3351ca3e212340d05911458f6d676bbc814653f1e53"
LEGACY = "227a5bcae5ead133e4effeb7736605a34eb59b661990c86bdc49d8a15ddc3bc4"
CASES = ("b7s", *MODES)
BASE = {"system.data", "system.in", "system.in.init", "system.in.settings"}
PROGRAM = """kspace_style pppm 1e-5
neigh_modify every 1 delay 0 check yes
thermo_style custom step temp pe ke etotal press
thermo_modify norm no lost error format float %.17g
thermo 16
timestep 0.25
velocity all create 298.15 9281 mom yes rot no dist gaussian loop all
fix advance all nve
run 32
run 128
"""


def no_charge(folder):
    raw = (folder / "system.data").read_bytes()
    f = frames.numbered(raw, 7800)
    if any(k in f["atoms"] for k in frames.IMAGE):
        raise ValueError("Unexpected image flags")
    masked = patch(raw, {int(i): 0.0 for i in f["atoms"]["id"]})
    return hashlib.sha256(masked).hexdigest()


def cases(periodic, legacy):
    data = read(periodic / "exports.json")
    result = {}
    for arm in CASES:
        source = legacy if arm == "b7s" else periodic / "exports" / arm
        stamp = LEGACY if arm == "b7s" else data[arm]["export"]
        export = read(source / "export.json", stamp)
        files = export["native"]
        expected = 124 if arm in ("cloud", "compact") else 4
        if len(files) != expected or not BASE <= set(files):
            raise ValueError("Incorrect engine inputs")
        folder = source / "native"
        for name, signature in files.items():
            if name not in BASE and not re.fullmatch(
                r"tables/[1-9][0-9]*-[1-9][0-9]*\.table", name
            ):
                raise ValueError("Unsupported native file")
            if digest(folder / name) != signature:
                raise ValueError("Changed input")
        result[arm] = dict(path=folder, stamp=stamp, files=files, unpriced=no_charge(folder))
    for k in ("point", "effective"):
        same = result[k]["unpriced"] == result["b7s"]["unpriced"] and all(
            result[k]["files"][f] == result["b7s"]["files"][f] for f in BASE - {"system.data"}
        )
        if not same:
            raise ValueError("Unexpected non-charge difference")
    a, b = result["cloud"]["files"], result["compact"]["files"]
    if set(a) != set(b) or {key for key in a if a[key] != b[key]} != {"system.in.settings"}:
        raise ValueError("Unexpected change in compact mode")
    return result


def observe(log):
    warm, run = series(log, "Step Temp PotEng KinEng TotEng Press".split())
    np.testing.assert_array_equal(warm[:, 0], np.arange(0, 33, 16))
    np.testing.assert_array_equal(run[:, 0], np.arange(32, 161, 16))
    np.testing.assert_allclose(warm[-1], run[0], atol=1e-8, rtol=0)
    values = np.vstack([warm, run[1:]])
    np.testing.assert_allclose(values[:, 2] + values[:, 3], values[:, 4], atol=1e-8, rtol=0)
    drift = float(abs(values[:, 4] - values[0, 4]).max() / 7800)
    matches = re.findall(r"Loop time of (\S+) on 1 procs for 128 steps with 7800 atoms", log)
    if len(matches) != 1 or not 0 < float(matches[0]) < 5400 or drift >= 0.002:
        raise ValueError(("Invalid native timing", matches, drift))
    return dict(ms=float(matches[0]) * 1000 / 128, drift=drift, thermo=values.tolist())


def run_once(case, x, engine, libs, out):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        for name, h in case["files"].items():
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(case["path"] / name, target)
            if digest(target) != h:
                raise ValueError("Failed to stage native table")
        relocate(work, x, None)
        start, marker, _ = (work / "system.in").read_text().partition("kspace_style ewald 1e-7")
        if not marker:
            raise ValueError("Unknown electrostatics engine")
        deck = start + PROGRAM
        (work / "in.timing").write_text(deck)
        (out / "in.timing").write_text(deck)
        log = execute(work, engine, libs, "in.timing", out)
        obs = observe(log)
        obs.update(
            log=digest(out / "in.timing.log"),
            script=digest(out / "in.timing"),
            source=case["stamp"],
            start=START,
        )
        write(out / "observation.json", obs)
        return obs


def orders():
    sequence = ("b7s", "effective", "cloud", "point", "compact")
    if set(sequence) != set(CASES):
        raise ValueError("Missing test case")
    return [sequence[i:] + sequence[:i] for i in (0, 3, 1, 4, 2)]


def run(a):
    engine = a.engine.resolve()
    checked_engine(engine)
    if digest(a.xyz) != START:
        raise ValueError("Undeclared starting coordinates")
    x = np.load(a.xyz)
    if x.shape != (7800, 3) or not np.isfinite(x).all():
        raise ValueError("Invalid starting positions")
    source = cases(a.root / "periodic", a.legacy)
    out = a.root / "periodic/analysis/timing"
    readings = {arm: [] for arm in CASES}
    for i, sequence in enumerate(orders()):
        for arm in sequence:
            case = source[arm]
            dest = out / str(i) / arm
            if (dest / "observation.json").exists():
                obs = read(dest / "observation.json")
                if (
                    obs["source"] != case["stamp"]
                    or obs["start"] != START
                    or obs["log"] != digest(dest / "in.timing.log")
                    or obs["script"] != digest(dest / "in.timing")
                ):
                    raise ValueError("Cached timing changed")
                results = observe((dest / "in.timing.log").read_text())
                if any(v != obs[k] for k, v in results.items()):
                    raise ValueError("Cached timing log mismatch")
            else:
                obs = run_once(case, x, engine, a.library_path, dest)
            history = readings[arm]
            if history:
                np.testing.assert_allclose(
                    obs["thermo"], history[0]["thermo"], atol=1e-7, rtol=0
                )
            history.append(obs)
            print(i, arm, round(obs["ms"], 4), obs["drift"], flush=True)
    stats = {}
    for arm, history in readings.items():
        times = np.array([r["ms"] for r in history])
        np.testing.assert_allclose(history[0]["thermo"][0][1], 298.15, atol=1e-7, rtol=0)
        stats[arm] = dict(
            ms=times.tolist(),
            median_ms=float(np.median(times)),
            range_ms=[float(min(times)), float(max(times))],
            max_drift=float(max(v["drift"] for v in history)),
            export=source[arm]["stamp"],
            files=len(source[arm]["files"]),
        )
    ratios = {}
    for numerator, denominator in (
        ("effective", "b7s"),
        ("point", "effective"),
        ("cloud", "point"),
        ("compact", "cloud"),
    ):
        x = np.asarray(stats[numerator]["ms"]) / np.asarray(stats[denominator]["ms"])
        ratios[numerator + "_over_" + denominator] = dict(
            values=x.tolist(), median=float(np.median(x))
        )
    report = dict(
        engine=ENGINE,
        library=LIBRARY,
        xyz=START,
        atoms=7800,
        warmup_steps=32,
        timed_steps=128,
        dt_fs=0.25,
        measured="single process native NVE loop",
        threads=1,
        orders=orders(),
        cases=stats,
        ratios=ratios,
        fixed_decks_identical_except_charge=source["b7s"]["unpriced"],
    )
    write(out / "report.json", report)
    print({k: v["median"] for k, v in ratios.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("legacy", type=Path)
    p.add_argument("xyz", type=Path)
    p.add_argument("engine", type=Path)
    p.add_argument("--library-path")
    run(p.parse_args())
