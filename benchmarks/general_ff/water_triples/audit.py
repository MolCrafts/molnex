"""Validate electronic records without importing an electronic structure program."""

from __future__ import annotations

import numpy as np

from field_response.common import require
from water_triples import registry as r

Z = (8, 1, 1)


def check(doc, row, header):
    require(
        doc["header"] == header
        and doc["key"] == row["key"]
        and doc["index"] == row["number"]
        and doc["seed"] == row["seed"]
        and doc["xyz"] == row["xyz"],
        "Mismatched quantum row",
    )
    case = doc["linear"]
    require(
        case["reciprocity"] < 1e-6
        and len(case["sites"]) == 3
        and abs(sum(p["cross"] for p in case["sites"]) - case["cross"]) < 1e-10
        and len(doc["monomers"]) == 3
        and all(m["electrons"] < 1e-7 and m["cycles"] > 0 for m in doc["monomers"]),
        "Unverified leading induction term",
    )
    worst = 0.0
    for j, p in enumerate(case["sites"]):
        q = p["checks"]
        require(
            p["target"] == j
            and p["partners"] == [i for i in range(3) if i != j]
            and set(p["sources"]) == {str(i) for i in range(3) if i != j}
            and max(v["difference"] for v in p["sources"].values()) < 1e-8
            and p["mutual"] < 1e-5
            and q["charge"] < 1e-8
            and q["residual"] < 1e-7
            and q["gap"] > 0
            and q["lowest"] > 0
            and (
                (p["fd"] is not None and p["fd"]["delta"] < 1e-4)
                if row["number"] == j == 0
                else p["fd"] is None
            ),
            "Wrong frozen-density check",
        )
        worst = max(worst, p["mutual"])
    energies = []
    records = doc["counterpoise"]
    require(set(records) == set(r.SUBSETS), "Require all seven electronic energies")
    frame = records["abc"]
    for name in r.SUBSETS:
        v = records[name]
        expected = [z if owner in name else 0 for owner in "abc" for z in Z]
        require(
            v["charges"] == expected
            and v["electrons"] == sum(expected) == 10 * len(name)
            and v["nao"] == frame["nao"] == 174
            and v["naux"] == frame["naux"] > 174
            and v["grid"] == frame["grid"] > 0
            and v["ao_error"] < 1e-10
            and v["aux_error"] < 1e-10
            and v["charge_error"] < 1e-7
            and v["converged"]
            and v["cycles"] > 0
            and np.isfinite(v["energy"])
            and v["energy"] < 0,
            ("Counterpoise basis or SCF mismatch", name),
        )
        energies.append(v["energy"])
    full = float(np.dot(r.SIGNS, energies) * r.KCAL)
    require(
        abs(full - doc["full"]) < 1e-9 and np.isfinite(case["cross"]), "Changed nonadditive energy"
    )
    return [case["cross"], full], dict(
        mixed=worst,
        reciprocity=case["reciprocity"],
        charge=max(v["charge_error"] for v in records.values()),
        residual=max(p["checks"]["residual"] for p in case["sites"]),
    )
