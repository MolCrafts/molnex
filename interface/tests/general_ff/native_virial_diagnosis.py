"""Probe the failed DIRECT comparison and independently score energy derivatives."""

from __future__ import annotations

import argparse
from pathlib import Path

import native_fft_water as native
import native_molecular_virial as original
from fft_water import terms
from fixed_fit.contract import require
from liquid_check import system as water
from molecular_virial import diagnosis as d
from molecular_virial import pressure as p
from nonbonded.identity import digest, read, save
from rank_water import audit
from water_terms import cases


def evaluate(a, parent, slot, pins):
    data = p.source(parent, a.work, slot)
    full, more, forces = {}, {}, {}

    def measure(case, files):
        return original.compute(a, a.dest / case["name"], case, files, pins)

    for field in p.FIELDS:
        full[field] = {i: measure(*p.deck(data, slot, field, i)) for i in p.OFFSETS}
        if a.diagnosed:
            continue
        trial, inputs = p.deck(data, slot, field, 0)
        raw = a.dest / trial["name"]
        forces[field] = audit.trajectory(raw / "frames.dump", water.BOX, 0, False)[0]
        vector = d.vectors(forces[field][:, :, 4:7])
        more[field] = {}
        for q in d.PROBES:
            more[field][q] = {
                i: measure(*d.displace(trial, inputs, vector[q], q, i)) if i else full[field][0]
                for i in p.OFFSETS
            }
    check = p.summarize(full, parent["rows"][slot]["data"])
    detail = d.assess(more, check, full, forces) if not a.diagnosed else None
    ok = d.energy_approved(check, detail)
    print(slot, "FD ok", ok, {k: round(float(v["error"]), 4) for k, v in check.items()}, flush=True)
    if detail:
        for field, row in detail.items():
            print(
                field,
                {k: round(float(v["error"]), 5) for k, v in row["derivatives"].items()},
                "closure",
                float(row["closure"]),
                "net",
                row["net"],
            )
    return dict(
        observed=full,
        measure=check,
        detail=detail,
        perturbed=more,
        pass_energy=ok,
        pass_native=all(v["ok"] for v in check.values()),
    )


def run(a):
    a.engine = terms.ENGINE
    d.verify(a.out, original.__file__)
    parent = p.origin(a.root, a.sample, a.proof)
    pins = native.verify(a)
    require(
        parent["header"]["engine"] == a.engine
        and parent["header"]["native"] == pins
        and parent["header"]["launcher"] == digest(native.__file__),
        "Unmatched build",
    )
    header = d.stamp(__file__)
    if not a.diagnosed:
        require(a.sample in d.FAILED, "Wrong snapshot")
        prior = read(a.out / f"records/pilot-{a.sample}.json", d.FAILED[a.sample])
        require(prior["origin"] == a.proof, "Unrelated probe")
    else:
        for pin, tag in zip(a.diagnosed, d.FAILED, strict=True):
            diag = read(a.out / f"records/diagnosis-{tag}.json", pin)
            require(
                diag["header"] == header
                and diag["tag"] == tag
                and diag["energy_ok"]
                and not diag["native_ok"]
                and len(diag["cases"]) == 1,
                "Incomplete diagnostic",
            )
    label = "energy" if a.diagnosed else "diagnosis"
    target = a.out / f"records/{label}-{a.sample}.json"
    require(not target.exists(), "Existing results")
    rows = {}
    for step in cases.STEPS if a.diagnosed else cases.STEPS[:1]:
        slot = f"{a.sample}-{step}"
        rows[slot] = evaluate(a, parent, slot, pins)
    ok = all(v["pass_energy"] for v in rows.values())
    complete = all(v["pass_native"] for v in rows.values())
    print(
        save(
            target,
            dict(
                header=header,
                origin=a.proof,
                tag=a.sample,
                cases=rows,
                energy_ok=ok,
                native_ok=complete,
                diagnosed=a.diagnosed,
            ),
        )
    )
    require(ok, "Retain unexpected energy derivative failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "root", "work", "dest", "lmp", "mpx"):
        parser.add_argument(k, type=Path)
    parser.add_argument("sample")
    parser.add_argument("proof")
    parser.add_argument("--diagnosed", nargs=2)
    parser.add_argument("--cores", type=int, nargs=4, required=True)
    run(parser.parse_args())
