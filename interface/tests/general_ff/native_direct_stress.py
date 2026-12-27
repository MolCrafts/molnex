"""Diagnostic run 0 in an isolated LAMMPS build. Never substitute for stock results."""

from __future__ import annotations

import argparse
from pathlib import Path

import native_fft_water as native
import native_molecular_virial as volume
from direct_stress import control as c
from fixed_fit.contract import require
from liquid_check import system as water
from molecular_virial import pressure as p
from nonbonded.identity import read, save
from rank_water import audit


def run(a):
    header = c.contract(a.out, a.lmp, __file__, volume.__file__)
    engine = native.probe(a.lmp, a.mpx, a.out, "FFTW3")
    pins = engine["native"]
    require(pins[0] == c.BINARY, "Wrong diagnostic")
    a.engine = c.BINARY
    a.proof = a.stamp
    sources = c.records(a.prev, a.sample, a.stamp)
    if a.checked:
        for k, m in zip(a.checked, ("S-137", "P-137"), strict=True):
            rec = read(a.out / f"records/probe-{m}.json", k)
            require(
                rec["tag"] == m
                and rec["passed"]
                and rec["header"] == header
                and rec["engine"] == engine
                and len(rec["results"]) == 1,
                "Missing isolated control",
            )
    else:
        require(a.sample in ("S-137", "P-137"), "First frames only")
    split = "batch" if a.checked else "probe"
    target = a.out / f"records/{split}-{a.sample}.json"
    require(not target.exists(), "Would replace existing audit")
    results = {}
    for step in p.cases.STEPS if a.checked else p.cases.STEPS[:1]:
        tag = a.sample + "-" + str(step)
        record = sources[tag]
        rows = {}
        for f in p.FIELDS:
            old = record["observed"][f]["0"]
            name = f"{tag}-{f}+0"
            prior = a.work / name
            case, files = c.inputs(prior, old["status"], name, pins, a.cores)
            dest = a.dest / name
            new = volume.compute(a, dest, case, files, pins)
            x, y = [
                audit.trajectory(folder / "frames.dump", water.BOX, 0, False)[0]
                for folder in (prior, dest)
            ]
            rows[f] = c.compare(f, old, new, x, y, record["measure"][f]["extrap"])
        pairs = c.differences(rows)
        passed = bool(
            all(t["passed"] for t in rows.values()) and max(map(abs, pairs.values())) <= p.LIMIT
        )
        results[tag] = dict(fields=rows, pairs=pairs, passed=passed)
        print(
            tag,
            passed,
            [float(rows["D"][k]) for k in ("before", "after", "energy", "force")],
            flush=True,
        )
    ok = all(r["passed"] for r in results.values())
    print(
        save(
            target,
            dict(
                header=header,
                engine=engine,
                source=a.stamp,
                tag=a.sample,
                passed=ok,
                results=results,
                checked=a.checked,
            ),
        )
    )
    require(ok, "Keep failed control separate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "prev", "work", "dest", "lmp", "mpx"):
        parser.add_argument(k, type=Path)
    parser.add_argument("sample")
    parser.add_argument("stamp")
    parser.add_argument("--checked", nargs=2)
    parser.add_argument("--cores", type=int, nargs=4, required=True)
    run(parser.parse_args())
