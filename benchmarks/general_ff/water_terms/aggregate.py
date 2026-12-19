"""Symmetric decomposition of two observed ensembles with the native fields held fixed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from liquid_check import system as water
from nonbonded.identity import digest, read, save
from rank_water import results
from water_terms import cases

PILOT = "9a89c7eb4117a5d899703ba473bb829b7f09311d238cab1cb1776fc5fcda5aa6"
QUANTITIES = dict(pressure="pressure_atm", energy="potential_kcal_mol")


def decomposition(values):
    """Mean values at S/P snapshots, with their original kinetic and full-window statistics."""
    if set(values) != {"S", "P"}:
        raise ValueError("Two original states required")
    out = {}
    for mode, v in values.items():
        d = dict(
            field=v["PS"] - v["SS"],
            table=v["SP"] - v["SS"],
            permanent_dipole_static=v["S1"] - v["S0"],
            quadrupole_static=v["SS"] - v["S1"],
            dipole_mutual=v["P1"] - v["P0"],
            quadrupole_mutual=v["PP"] - v["P1"],
        )
        out[mode] = d
    s, p = values["S"], values["P"]
    field, table = (0.5 * (out["P"][k] + out["S"][k]) for k in ("field", "table"))
    structure = 0.5 * ((p["PP"] + p["SS"]) - (s["PP"] + s["SS"]))
    kinetic = p["kinetic"] - s["kinetic"]
    replay = p["PP"] - s["SS"] + kinetic
    sampled = p["control"] - s["control"] + kinetic
    full = p["full"] - s["full"]
    closure = field + table + structure + kinetic - replay
    if not np.isfinite(closure) or abs(closure) > 1.0e-6:
        raise ValueError(("Broken additive identity", closure))
    total = dict(
        field=field,
        table=table,
        structure=structure,
        kinetic=kinetic,
        replayed=replay,
        observed=sampled,
        window=full,
        closure_error=closure,
        rescore_error=replay - sampled,
        sampling_error=sampled - full,
    )
    return dict(by_ensemble=out, contributions=total)


def prepare(a):
    base = read(a.parent / "records/results.json", a.parent_stamp)
    pilot = read(a.root / "records/warm.json", PILOT)
    header = pilot["header"]
    if (
        header["variants"] != digest(cases.__file__)
        or header["spec"] != cases.SPEC
        or digest(a.root / "evidence/spec.md") != cases.SPEC
        or not pilot["verified"]
        or digest(results.__file__) != base["program"]
        or base["source"] != header["parent"]
        or digest(a.parent / "records/results.npz") != base["arrays"]
    ):
        raise ValueError("Wrong native settings")
    records = {}
    recorded = set()
    for j, (signature, origin) in enumerate(zip(a.stamps, base["trials"], strict=True)):
        mode, seed = "SP"[j // 3], water.SEEDS[j % 3]
        key = f"{mode}-{seed}"
        rec = read(a.root / "records" / (key + ".json"), signature)
        if (
            not rec["verified"]
            or rec["header"] != header
            or rec["sample"] != mode
            or rec["seed"] != seed
            or rec["pilot"] != PILOT
            or rec["origin"] != origin
            or set(rec["rows"]) != {f"{key}-{step}" for step in cases.STEPS}
        ):
            raise ValueError("Incomplete or changed snapshot selection")
        records[key] = rec["rows"]
        for slot, v in records[key].items():
            if set(v["data"]) != set(cases.VARIANTS) or set(v["control"]) != {mode * 2}:
                raise ValueError("Missing terms")
            for k in cases.VARIANTS:
                status = v["status"][k]
                path = a.dest / "pressure" / f"{slot}-{k}"
                check = read(path / "status.json", status)
                if (
                    not check["pass_native"]
                    or check["approval"] != PILOT
                    or check["trial"]["steps"] != 0
                    or check["native"] != header["native"]
                    or check["program"] != header["driver"]
                    or any(
                        digest(path / f) != h
                        for f, h in (check["inputs"] | check["outputs"]).items()
                    )
                ):
                    raise ValueError("Unverified static evaluations")
                recorded.add(status)
    if len(recorded) != 384:
        raise ValueError("Incorrect number of single points")
    return base, records


def means(rows, mode, name, full):
    values = {
        k: float(np.mean([v["data"][k][name] for v in rows.values()])) for k in cases.VARIANTS
    }
    refs = [v["control"][mode * 2] for v in rows.values()]
    return dict(
        values,
        control=float(np.mean([r[name] for r in refs])),
        kinetic=float(np.mean([r["kinetic"] for r in refs])) if name == "pressure" else 0.0,
        full=full[QUANTITIES[name]],
    )


def average(rows):
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}


def run(a):
    parent, records = prepare(a)
    stats = {}
    checks = [v["checks"] for rows in records.values() for v in rows.values()]
    worst = dict(
        closure=np.max([v["closure"] for v in checks], 0).tolist(),
        rescore=np.max([x for v in checks for x in v["original"].values()], 0).tolist(),
    )
    for name in QUANTITIES:
        seeds = {}
        for seed in water.SEEDS:
            pair = {}
            for mode in "SP":
                label = f"{mode}-{seed}"
                pair[mode] = means(records[label], mode, name, parent["individual"][label]["all"])
            seeds[str(seed)] = dict(values=pair, **decomposition(pair))
        combined = {k: average([row["values"][k] for row in seeds.values()]) for k in "SP"}
        report = decomposition(combined)
        for k, v in report["contributions"].items():
            data = np.array([row["contributions"][k] for row in seeds.values()])
            np.testing.assert_allclose(data.mean(), v, rtol=0, atol=1.0e-8)
        print(name, report["contributions"])
        stats[name] = dict(seeds=seeds, combined=dict(values=combined, **report))
    result = dict(
        parent=a.parent_stamp,
        stamps=a.stamps,
        protocol=cases.SPEC,
        pilot=PILOT,
        source=digest(__file__),
        worst=worst,
        seeds=water.SEEDS,
        steps=cases.STEPS,
        results=stats,
    )
    print(save(a.root / "records/combined.json", result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("parent_stamp")
    p.add_argument("stamps", nargs=6)
    run(p.parse_args())
