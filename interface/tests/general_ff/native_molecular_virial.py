"""Run signed run-0 strain tests with the accepted FFTW MPI LAMMPS installation."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

import native_fft_water as native
from fft_water import terms
from fixed_fit.contract import require
from liquid_check import system as water
from molecular_virial import pressure as p
from nonbonded.identity import digest, read, save
from rank_water import audit
from water_terms import cases


def compute(a, folder, case, files, pins):
    need = {name: hashlib.sha256(payload).hexdigest() for name, payload in files.items()}
    if not folder.exists():
        folder.mkdir(parents=True)
        for name, payload in files.items():
            (folder / name).write_bytes(payload)
        native.launch(a, case, folder, need, pins)
    status = folder / "status.json"
    s = read(status)
    require(
        s["native"] == pins
        and s["program"] == digest(native.__file__)
        and s["engine"] == a.engine
        and s["approval"] == a.proof
        and s["trial"] == case
        and s["cores"] == a.cores
        and s["inputs"] == need
        and s["pass_native"]
        and s["exit"] == 0
        and set(s["outputs"]) == {"log.lammps", "frames.dump", "oxygen.dump"}
        and all(digest(folder / k) == v for k, v in (s["outputs"] | need).items()),
        "Invalid native launch",
    )
    box = water.BOX * (1 + case["strain"])
    values, _ = audit.thermo(folder, case, box)
    (row,) = values
    require(
        row[0] == row[1] == row[2] == row[15] == 0 and np.isfinite(row).all(),
        "Kinetic contamination",
    )
    return dict(
        status=digest(status),
        pe=row[3],
        raw=row[7],
        permanent=row[8],
        induction=row[9],
        radial=row[10],
        pressure=row[14],
        volume=row[6],
        offset=row[16],
    )


def run(a):
    a.engine = terms.ENGINE
    require(digest(a.out / "evidence/spec.md") == p.SPEC and a.proof, "Missing diagnostic")
    parent = p.origin(a.root, a.sample, a.proof)
    pins = native.verify(a)
    require(
        parent["header"]["engine"] == a.engine
        and parent["header"]["native"] == pins
        and parent["header"]["launcher"] == digest(native.__file__),
        "Unmatched build",
    )
    header = dict(
        spec=p.SPEC,
        driver=digest(__file__),
        module=digest(p.FILE),
        engine=a.engine,
        reader=digest(audit.__file__),
    )
    stamp = "pilot" if not a.pilot else "batch"
    target = a.out / f"records/{stamp}-{a.sample}.json"
    require(not target.exists(), "Existing record")
    if a.pilot:
        for k, tag in zip(a.pilot, ("S-137", "P-137"), strict=True):
            record = read(a.out / f"records/pilot-{tag}.json", k)
            require(
                record["header"] == header
                and record["tag"] == tag
                and record["passed"]
                and len(record["cases"]) == 1,
                "Missing paired preflight",
            )
    else:
        require(parent["seed"] == 137, "Preflight must use seed 137")
    result = {}
    for step in cases.STEPS if a.pilot else cases.STEPS[:1]:
        slot = f"{a.sample}-{step}"
        src = p.source(parent, a.work, slot)
        measured = {}
        for field in p.FIELDS:
            values = measured[field] = {}
            for i in p.OFFSETS:
                trial, files = p.deck(src, slot, field, i)
                folder = a.dest / trial["name"]
                values[i] = compute(a, folder, trial, files, pins)
        checks = p.summarize(measured, parent["rows"][slot]["data"])
        result[slot] = dict(observed=measured, measure=checks)
        print(
            slot,
            {
                k: [round(v[t], 4) for t in ("pressure", "extrap", "error", "spread")]
                for k, v in checks.items()
            },
            flush=True,
        )
    passed = all(v["ok"] for r in result.values() for v in r["measure"].values())
    print(
        save(
            target,
            dict(
                header=header,
                origin=a.proof,
                tag=a.sample,
                cases=result,
                passed=passed,
                pilot=a.pilot,
            ),
        )
    )
    require(passed, "Inspect anomalous rows before proceeding")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "root", "work", "dest", "lmp", "mpx"):
        parser.add_argument(k, type=Path)
    parser.add_argument("sample")
    parser.add_argument("proof")
    parser.add_argument("--pilot", nargs=2)
    parser.add_argument("--cores", type=int, nargs=4, required=True)
    run(parser.parse_args())
