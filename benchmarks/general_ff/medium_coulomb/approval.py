"""Sign the six-case CPU check before assigning any development or fitting work."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from medium_coulomb import basis, pilot, project
from rigid_force.references import digest, read, write


def require(test, reason):
    if not test:
        raise ValueError(reason)


def assess(errors, parity):
    err = np.asarray(errors, dtype=float)
    direct = np.asarray(parity, dtype=float)
    require(
        err.shape == direct.shape == (6,) and np.isfinite([err, direct]).all(), "Missing probes"
    )
    rms = float(np.sqrt(np.mean(err**2)))
    peak = float(np.max(np.abs(err)))
    delta = float(np.max(np.abs(direct)))
    require(
        peak <= 0.01 and rms <= 0.005 and delta <= 1.0e-6, ("Numerical check", peak, rms, delta)
    )
    return dict(maximum=peak, rmse=rms, implementation=delta)


def validate_projection(r):
    x, y, z, u = r["terms"]
    if (
        not np.isfinite(list(r["terms"]) + [r["coulomb"]]).all()
        or not x > 0
        or not y < 0
        or not z < 0
        or not u > 0
        or not 0 <= r["residual"] < 1.0e-8
        or not 0 <= r["reciprocity"] < 1.0e-6
        or not abs(sum(r["terms"]) * basis.dft.KCAL - r["coulomb"]) < 1.0e-9
    ):
        raise ValueError("Invalid frozen electrostatic components")


def approve(root, parent, codes):
    roster = basis.Roster(root, parent, "fit")
    estimate = []
    cached = []
    peak = 0
    errors = []
    diffs = []
    checked = []
    require(len(codes) == 12 and len(set(codes)) == 12, "All calibration hashes required")
    for j, (i, k) in enumerate(roster.probes()):
        rows = []
        for u, (key, mod) in enumerate((("exact", pilot), ("project", project))):
            rec = read(root / "pilot" / f"{key}-{j}.json", codes[2 * j + u])
            require(
                rec["source"] == basis.ISOLATED
                and rec["program"] == digest(Path(mod.__file__))
                and rec["basis"] == digest(Path(basis.__file__))
                and rec["spec"] == basis.SPEC
                and rec["versions"] == roster.versions
                and rec["index"] == j
                and (rec["i"], rec["j"]) == (i, k)
                and rec["nao"] == roster.doc["records"][i]["basis"]
                and 0 <= rec["result"]["reciprocity"] < 1.0e-6,
                "Incorrect calibration record",
            )
            rows.append(rec)
        joint, fast = rows
        a = joint["result"]
        b = fast["result"]
        validate_projection(b)
        require(
            joint["exact"]
            and joint["split"] == "fit"
            and abs(a["exact_coulomb"] - a["coulomb"] - a["fit_error"]) < 1.0e-10,
            "Invalid conventional J",
        )
        errors.append(b["coulomb"] - a["exact_coulomb"])
        diffs.append(b["coulomb"] - a["coulomb"])
        estimate.append(fast["seconds"])
        cached.append(fast["own"] / 2.0)
        peak = max(peak, fast["rss_kib"])
        checked.append(
            dict(
                i=i,
                j=k,
                joint=a["coulomb"],
                projection=b["coulomb"],
                four_center=a["exact_coulomb"],
                basis=fast["nao"],
            )
        )
    agreement = assess(errors, diffs)
    require(0 < peak < 2 * 1024**2, "Pilot memory")
    budget = 4
    wall = (sum(basis.COUNTS.values()) * 3 * np.mean(estimate) + 1795 * np.mean(cached)) / budget
    return dict(
        spec=basis.SPEC,
        plan=basis.PLAN,
        densities=basis.ISOLATED,
        design=basis.ledger.DESIGN,
        program=digest(Path(__file__)),
        basis=digest(Path(basis.__file__)),
        projection=digest(Path(project.__file__)),
        versions=roster.versions,
        checks=checked,
        receipts=codes,
        agreement=agreement,
        workers=budget,
        peak_kib=peak,
        estimate=float(wall),
        projection_seconds=estimate,
        own_seconds=cached,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("codes", nargs=12)
    a = p.parse_args()
    h = approve(**vars(a))
    print(h["agreement"], h["peak_kib"], h["estimate"], flush=True)
    print(write(a.root / "evidence/approval.json", h))
