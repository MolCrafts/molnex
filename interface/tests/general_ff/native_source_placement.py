"""Evaluate a source-placement control with stock MPI LAMMPS run 0."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import native_fft_water as native
import native_molecular_virial as original
from fft_water import terms
from fixed_fit.contract import require
from liquid_check import system as water
from molecular_virial import pressure as p
from nonbonded.identity import digest, read, save
from source_placement import placement as m
from water_terms import cases


def deck(source, slot, t, arm, field, i):
    case, files = p.deck(source, slot, field, i)
    m.verify(files["system.prm"].decode(), m.render(t["B"], field))
    if arm != "B":
        files["system.prm"] = m.render(t[arm], field).encode()
        files["system.data"] = m.replace(
            files["system.data"].decode(), t["B"]["q"], t[arm]["q"]
        ).encode()
    trial = dict(case, name=f"{slot}-{arm}-{field}{i:+d}", stage="placement", spec=m.SPEC, arm=arm)
    return trial, files


def evaluate(a, parent, slot, t, pins):
    source = p.source(parent, a.work, slot)
    offsets = (0,) if a.pilot else p.OFFSETS
    result = {}
    original_rows = parent["rows"][slot]["data"]
    for arm in m.LABELS:
        ticks = {}
        for i in offsets:
            vals = {}
            for field in ("S", "M"):
                trial, files = deck(source, slot, t, arm, field, i)
                vals[field] = original.compute(a, a.dest / trial["name"], trial, files, pins)
                if not i and arm == "B":
                    r = original_rows["SS" if field == "S" else "PS"]
                    b = vals[field]
                    np.testing.assert_allclose(
                        [
                            b["pe"] / water.N,
                            b["pressure"],
                            b["induction"] / water.N,
                            b["permanent"] / water.N,
                        ],
                        [r[k] for k in ("energy", "pressure", "induction", "permanent")],
                        atol=1e-5,
                        rtol=0,
                    )
            s, v = vals["S"], vals["M"]
            np.testing.assert_allclose(
                [s["induction"], s["permanent"], s["radial"], v["pe"] - s["pe"]],
                [0, v["permanent"], v["radial"], v["induction"]],
                rtol=0,
                atol=1.0e-7,
            )
            if arm != "B":
                np.testing.assert_allclose(
                    s["radial"], result["B"]["ticks"][i]["S"]["radial"], atol=1e-7, rtol=0
                )
            ticks[i] = vals
        prefix = ticks[0]
        obs = dict(
            pressure=prefix["M"]["pressure"] - prefix["S"]["pressure"],
            perm_pressure_shift=prefix["S"]["pressure"] - original_rows["SS"]["pressure"],
            permanent=prefix["S"]["permanent"] / water.N,
            induction=prefix["M"]["induction"] / water.N,
        )
        diag = {}
        if len(offsets) > 1:
            for field in ("S", "M", "M-S"):

                def delta(k, name, f=field):
                    b = ticks[k]
                    return b[f[0]][name] - (b["S"][name] if f == "M-S" else 0.0)

                fd = p.derivatives({i: delta(i, "pe") for i in offsets}, prefix["S"]["volume"])
                err = delta(0, "pressure") - fd["extrap"]
                diag[field] = dict(**fd, error=err, ok=bool(max(abs(err), fd["spread"]) <= p.LIMIT))
        result[arm] = dict(observed=obs, ticks=ticks, probe=diag)
        print(
            slot,
            arm,
            obs,
            "max FD",
            max((abs(v["error"]) for v in diag.values()), default=None),
            flush=True,
        )
    return result


def run(a):
    a.engine = terms.ENGINE
    require(digest(a.out / "evidence/spec.md") == m.SPEC and a.proof, "Missing controls")
    parent = p.origin(a.root, a.sample, a.proof)
    pins = native.verify(a)
    require(
        parent["header"]["engine"] == a.engine
        and parent["header"]["native"] == pins
        and parent["header"]["launcher"] == digest(native.__file__),
        "Unmatched build",
    )
    t, meta = m.templates(a.labels)
    header = dict(
        spec=m.SPEC,
        data=m.DATA,
        table=m.TABLE,
        model=digest(m.__file__),
        driver=digest(__file__),
        reference=digest(original.__file__),
        reader=digest(p.__file__),
        engine=a.engine,
        meta=meta,
        templates=t,
    )
    target = a.out / ("records/" + ("batch" if a.pilot else "pilot") + "-" + a.sample + ".json")
    require(not target.exists(), "Existing record")
    if a.pilot:
        for tag, stamp in zip(("S-137", "P-137"), a.pilot, strict=True):
            z = read(a.out / f"records/pilot-{tag}.json", stamp)
            require(
                z["header"] == header
                and z["sample"] == tag
                and z["passed"]
                and not z["pilot"]
                and len(z["cases"]) == 1,
                "Missing preflight",
            )
    else:
        require(a.sample in ("S-137", "P-137"), "Invalid pilot")
    cases_out = {}
    for step in cases.STEPS if a.pilot else cases.STEPS[:1]:
        slot = f"{a.sample}-{step}"
        cases_out[slot] = evaluate(a, parent, slot, t, pins)
    passed = all(
        v["ok"]
        for row in cases_out.values()
        for trial in row.values()
        for v in trial["probe"].values()
    )
    print(
        save(
            target,
            dict(
                header=header,
                origin=a.proof,
                sample=a.sample,
                pilot=a.pilot,
                passed=passed,
                cases=cases_out,
            ),
        )
    )
    require(passed, "Failed pressure or dispersion check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "root", "work", "labels", "dest", "lmp", "mpx"):
        parser.add_argument(k, type=Path)
    parser.add_argument("sample")
    parser.add_argument("proof")
    parser.add_argument("--pilot", nargs=2)
    parser.add_argument("--cores", type=int, nargs=4, required=True)
    run(parser.parse_args())
