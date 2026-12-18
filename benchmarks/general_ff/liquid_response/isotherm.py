"""Test a bracket at fixed coefficients without fitting an extrapolated equation of state."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response.common import digest, read, require, save
from liquid_response import confirmation

DENSITY = (972, 997, 1022)
KEYS = (
    "pressure_atm",
    "temperature_K",
    "potential_kcal_mol",
    "peak_A",
    "height",
    "neighbors_3_3",
    "far_rms",
    "minimum_A",
    "Smin",
    "oxygen_msd_4ps_A2",
)


def crossing(p):
    p = np.asarray(p, dtype=float)
    require(p.shape == (3,) and np.isfinite(p).all(), "Invalid isotherm")
    ordered = bool(np.all(np.diff(p) > 0))
    bracket = bool(p[0] <= 1 <= p[-1])
    slope = (p[-1] - p[0]) / 50
    result = dict(
        monotonic=ordered,
        bracket=bracket,
        slope_atm_per_kg_m3=float(slope),
        bulk_GPa=float(997 * slope * 101325e-9),
        pressure_atm=p.tolist(),
    )
    if bracket and ordered:
        value = float(np.interp(1, p, DENSITY))
        ends = float(np.interp(1, p[[0, 2]], DENSITY[::2]))
        result.update(density_kg_m3=value, outer_only=ends, interpolation_shift=value - ends)
    return result


def score(root, output, mode):
    path = root / f"records/confirmation-{mode}.json"
    d = read(path)
    lock = read(root / f"records/lock-{mode}.json", d["lock"])
    require(
        d["passed"]
        and d["runs"] == [confirmation.paired(root, mode, i, s, 65536) for i, s in lock["runs"]],
        "Wrong central data",
    )
    common = None
    by_arm = {k: [] for k in confirmation.ARMS}
    provenance = {}
    for j, r in enumerate(d["runs"]):
        entries = {}
        for rho in DENSITY[::2]:
            pilot = output / f"records/check-{mode}-{rho}.json"
            check = read(pilot)
            records = []
            for k in confirmation.ARMS:
                key = f"{mode}-{rho}-{j}-{k}"
                file = output / "records" / (key + ".json")
                rec = read(file)
                provenance[key] = digest(file)
                if common is None:
                    common = rec["proof"]
                require(
                    rec["proof"] == check["proof"] == common
                    and common["control"] == digest(path)
                    and common["plan"] == digest(output / "evidence/spec.md")
                    and rec["preflight"] == digest(pilot)
                    and rec["density"] == rho
                    and rec["origin"] == r["origin"]
                    and rec["seed"] == r["seed"]
                    and rec["arm"] == k
                    and rec["steps"] == 32768
                    and rec["statistics"]["samples"] == 256
                    and len(rec["statistics"]["blocks_atm"]) == 4
                    and rec["box"] == check["box"]
                    and abs(
                        rec["statistics"]["pressure_atm"] - np.mean(rec["statistics"]["blocks_atm"])
                    )
                    < 1.0e-8,
                    "Invalid pressure measurement",
                )
                records.append(rec)
            a, b = [v["inputs"] for v in records]
            require(
                all(a[t] == b[t] for t in ("system.data", "system.in", "system.key", "system.prm"))
                and a["system.table"] != b["system.table"],
                "Unpaired controls",
            )
            entries[rho] = [rec["statistics"] for rec in records]
        for m, k in enumerate(confirmation.ARMS):
            by_arm[k].append({t: [entries[972][m][t], r[t][m], entries[1022][m][t]] for t in KEYS})
    arms = {}
    for k, rows in by_arm.items():
        means = {t: np.mean([r[t] for r in rows], axis=0).tolist() for t in KEYS}
        p = [r["pressure_atm"] for r in rows]
        summary = crossing(means["pressure_atm"])
        arms[k] = dict(
            means=means,
            by_seed=[crossing(q) for q in p],
            aggregate=summary,
            pressure_seed_sd=np.std(p, axis=0, ddof=1).tolist(),
        )
        print(mode, k, summary, flush=True)
    print(
        save(
            output / f"records/slope-{mode}.json",
            dict(
                density_kg_m3=DENSITY,
                mode=mode,
                protocol=common,
                program=digest(__file__),
                measurements=provenance,
                arms=arms,
                pressure_shift=(
                    np.array(arms["trial"]["means"]["pressure_atm"])
                    - arms["ref"]["means"]["pressure_atm"]
                ).tolist(),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("mode", choices=("S", "P"))
    score(**vars(p.parse_args()))
