"""Interleaved one-core tests of short-range table storage and native timing."""

from __future__ import annotations

import argparse
import itertools
import os
import re
import shutil
import statistics
import tempfile
from pathlib import Path

import numpy as np

from native_switches import run_engine
from native_table_box import read_frames
from native_tables import frames
from native_tables.periodic import FILES
from nonbonded.identity import digest, read, save

SIGNED = "96003d0f88c9ebe580bf18550faaf11256cfbf4058a8efad7ebb6f07b27e84c1"
STUDY = "36f7236f14ab753bb6b03013923eb9fb6cb920af0280c5882b37043a4085569b"
BASE = (32769, 1.5, 0)
REF = {
    "point": ("coul/long 12.0", "pair_coeff * *"),
    "lj": (
        "lj/cut/coul/long 12.0",
        "pair_coeff 1 1 0.15 3.15\npair_coeff 1 2 0.0 1.0\npair_coeff 2 2 0.0 1.0",
    ),
}
CASES = list(itertools.product((32769, 8193, 4097, 2049), (1.5, 0.55), (0, 14)))


def substitute(s, old, new):
    if s.count(old) != 1:
        raise ValueError(old)
    return s.replace(old, new)


def setup(folder, work, config, dynamics, steps):
    for k in FILES:
        shutil.copyfile(folder / k, work / k)
    text = (work / "system.in").read_text()
    s, rest = text.split("timestep 0.1\n")
    if isinstance(config, str):
        style, coeff = REF[config]
        s = (
            s[: s.index("pair_style")]
            + f"pair_style {style}\n{coeff}\npair_modify table 0\n"
            + s[s.index("kspace_style") :]
        )
        s = substitute(s, "neighbor 1.5 bin", "neighbor 0.55 bin")
    else:
        n, skin, bits = config
        s = substitute(s, "table spline 32769", f"table spline {n}")
        s = substitute(s, "neighbor 1.5 bin", f"neighbor {skin} bin")
        s = substitute(s, "coul/long table 0", f"coul/long table {bits}")
    if dynamics:
        run = rest[: rest.index("run ")]
        if steps != read(folder / "deck.json")["steps"]:
            run = substitute(run, "thermo 128", "thermo 48")
            run = substitute(run, "custom 128", "custom 48")
        text = s + "timestep 0.1\n" + run + f"run {steps}\n"
    else:
        text = (
            s
            + """timestep 0.1
fix hold all move linear 0 0 0 units box
thermo 100
thermo_style custom step pe ecoul elong evdwl emol ke etotal
thermo_modify norm no lost error format float %.17g
"""
        )
        if steps:
            text += f"run 4\nrun {steps}\n"
        else:
            text += """dump audit all custom 1 frames.dump id mol type q xu yu zu fx fy fz
dump_modify audit sort id format float %.17g
run 0
"""
    (work / "system.in").write_text(text)


def relocate(path, x):
    path.write_bytes(frames.relocate(path, x))


def run(args, key, config, steps=0, dynamics=False, holdout=False):
    folder = args.study / "boxes" / key
    signed = args.book["profiles"][key]
    spec = read(folder / "deck.json", signed["deck"])
    params = read(folder / "parameters.json", spec["parameters"])
    if spec["files"] != {k: digest(folder / k) for k in FILES}:
        raise ValueError("Changed deck")
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in"
        src.mkdir()
        setup(folder, src, config, dynamics, steps)
        if holdout:
            if digest(folder / "audit.npz") != signed["trajectory"]:
                raise ValueError("Changed reference")
            with np.load(folder / "audit.npz") as z:
                relocate(src / "system.data", z["x"][-1])
        try:
            log = run_engine(src, Path(d), FILES, args.lmp, args.lib)
        except ValueError as exc:
            path = Path(d) / "log.lammps"
            if not path.is_file():
                raise
            warnings = [
                v for v in path.read_text().splitlines() if "WARNING:" in v or "ERROR:" in v
            ]
            if warnings:
                raise RuntimeError("; ".join(warnings)) from exc
            raise
        stats = re.findall(r"Per MPI rank memory allocation .*?= (\S+) \|", log)
        seconds = re.findall(
            r"Loop time of (\S+) on 1 procs for (\d+) steps with (\d+) atoms", log
        )
        if not stats or list(map(int, seconds[-1][1:])) != [steps, spec["atoms"]]:
            raise ValueError("Missing stats")
        result = dict(mib=float(stats[-1]), setup=digest(src / "system.in"))
        if steps:
            result["ms"] = 1000 * float(seconds[-1][0]) / steps
        if not steps or dynamics:
            interval = 48 if dynamics and steps != spec["steps"] else spec["save_every"]
            x, f, _, t = read_frames(
                Path(d), log, dict(spec, steps=steps, save_every=interval), params
            )
            if not steps:
                return result, x[0], f[0], t[0, 1]
            result.update(
                drift=float(np.abs(t[:, 7] - t[0, 7]).max() / spec["molecules"]),
                net=float(np.abs(f.sum(1)).max()),
                final=float(t[-1, 1]),
            )
        return result


def screen(args, options, holdout=False):
    stats = {str(c): {} for c in options}
    for k in ("mix", "water"):
        with np.load(args.study / "boxes" / k / "audit.npz") as d:
            at = -1 if holdout else 0
            x, f, e = d["x"][at], d["f"][at], d["thermo"][at, 1]
        for c in options:
            try:
                report, y, g, en = run(args, k, c, holdout=holdout)
            except RuntimeError as exc:
                if c == BASE or not str(exc).startswith("WARNING:"):
                    raise
                print(k, c, str(exc), flush=True)
                stats[str(c)][k] = dict(passed=False, rejected=str(exc))
                continue
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)
            diff = float(abs(en - e) / len(x))
            force = float(np.max(np.abs(g - f)))
            report.update(
                energy_per_atom=diff, force=force, passed=force <= 1e-4 and diff <= 1e-5
            )
            stats[str(c)][k] = report
            print(k, c, force, diff, report["passed"], flush=True)
    good = [c for c in options if all(s["passed"] for s in stats[str(c)].values())]
    return stats, good


def race(args, configs, dynamics=False, trials=2):
    data = {str(c): [] for c in configs}
    for i in range(trials):
        order = configs if i % 2 == 0 else configs[::-1]
        for c in order:
            stat = run(args, "water", c, 96 if dynamics else 32, dynamics=dynamics)
            print(
                "NVE" if dynamics else "fixed",
                i,
                c,
                round(stat["ms"], 4),
                stat["mib"],
                flush=True,
            )
            data[str(c)].append(stat)
    med = {k: statistics.median(t["ms"] for t in dis) for k, dis in data.items()}
    return data, med


def main(args):
    if len(os.sched_getaffinity(0)) != 1 or digest(args.study / "evidence/timing.md") != STUDY:
        raise ValueError("Bind to one core and verify plan")
    args.book = read(args.study / "boxes/report.json", SIGNED)
    if args.book["engine"] != digest(args.lmp):
        raise ValueError("Changed engine")
    out = args.study / "timing"
    out.mkdir(exist_ok=True)
    if args.stage == "select":
        stats, good = screen(args, CASES)
        save(out / "screen.json", stats)
        if BASE not in good:
            raise ValueError("Unstable base")
        raw, med = race(args, [*good, *REF])
        low = min(med[str(v)] for v in good)
        best = min(
            (c for c in good if med[str(c)] <= 1.05 * low),
            key=lambda c: (stats[str(c)]["mix"]["mib"], med[str(c)]),
        )
        hold, valid = screen(args, [best], True)
        print("selected", best, low, med[str(best)], "hold", valid, flush=True)
        print(
            save(
                out / "choice.json",
                dict(
                    signed=SIGNED,
                    study=STUDY,
                    stats=digest(out / "screen.json"),
                    cpu=list(os.sched_getaffinity(0)),
                    timing=raw,
                    median_ms=med,
                    selected=best,
                    passed=bool(valid),
                    holdout=hold,
                ),
            )
        )
    else:
        choice = read(out / "choice.json")
        candidate = tuple(choice["selected"])
        if not choice["passed"] or candidate == BASE:
            raise ValueError("No new setting")
        raw, med = race(args, [BASE, candidate], dynamics=True, trials=4)
        print(
            save(
                out / "dynamic.json",
                dict(
                    choice=digest(out / "choice.json"),
                    timing=raw,
                    median_ms=med,
                    speedup=med[str(BASE)] / med[str(candidate)],
                ),
            ),
            med,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "dynamic"))
    p.add_argument("study", type=Path)
    p.add_argument("lmp", type=Path)
    p.add_argument("--lib", required=True)
    main(p.parse_args())
