"""Training-side displacement directions and rigid forces of the fixed 27 terms.

All train/dev poses are included before the force quota is set. No reference
gradients, comparison models or held-out frames are opened.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from generalization.contacts import cartesian, sources
from generalization.geometry import CONTACTS, pull
from nonbonded.identity import digest, save
from rigid_force import radial
from rigid_force.references import SPEC


def build(base, root):
    if digest(root / "evidence/acceptance.md") != SPEC:
        raise ValueError("Changed translation convention")
    h, a = pull(base / "cache", "contacts", CONTACTS)
    data, catalog = sources(base)
    rows = [(i, g) for i, g in enumerate(data["records"]) if g["split"] in ("fit", "dev")]
    if [g["pair"] for _, g in rows] != h["records"] or len(rows) != 4608:
        raise ValueError("Different fit or dev groups")
    out = {"direction": [], "cp_force": [], "pol_force": []}
    first = 0
    errs = np.zeros(4)
    pivot = 1.0
    for j, (i, g) in enumerate(rows):
        left, right = catalog[g["left"]], catalog[g["right"]]
        x = cartesian(data["orientations"], g)
        d, r = radial.displacement(x, len(left["z"]))
        cloud, cf = radial.charge(left, right, d, r)
        pol, pf, piv, res = radial.induction(left, right, x)
        sl = slice(3 * j, 3 * j + 3)
        if (
            not np.all(a["original"][sl] == i)
            or not np.all(a["dev"][sl] == (g["split"] == "dev"))
            or not np.all(a["n"][sl] == r.size // 3)
            or r.shape[0] != 3
        ):
            raise ValueError("Incorrect frame alignment")
        delta = float(abs(r.ravel() - a["r"][first : first + r.size]).max())
        errs = np.maximum(
            errs, [delta, abs(cloud - a["cp"][sl]).max(), abs(pol - a["pol"][sl]).max(), res.max()]
        )
        pivot = min(pivot, float(piv.min()))
        first += r.size
        out["direction"].append((d / r[..., None]).reshape(-1, 3))
        out["cp_force"].append(cf)
        out["pol_force"].append(pf)
        if (j + 1) % 512 == 0:
            print(j + 1, pivot, errs, flush=True)
    result = {k: np.concatenate(v) for k, v in out.items()}
    result.update(original=a["original"], dev=a["dev"], pair=a["pair"], n=a["n"])
    if (
        first != len(a["r"])
        or not (errs < [1.0e-12, 1.0e-9, 1.0e-9, 1.0e-10]).all()
        or pivot <= 0
        or not all(np.isfinite(x).all() for x in result.values())
    ):
        raise ValueError("Invalid fixed forces")
    np.testing.assert_allclose(
        np.linalg.norm(result["direction"], axis=1), 1.0, rtol=0, atol=1.0e-14
    )
    dst = root / "cache/directions.npz"
    dst.parent.mkdir(exist_ok=True, parents=True)
    np.savez(dst, **result)
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                input=CONTACTS,
                arrays=digest(dst),
                records=h["records"],
                convention=SPEC,
                maxima=errs.tolist(),
                pivot=pivot,
                unit="kcal/mol/angstrom",
                sources=[digest(Path(__file__)), digest(Path(radial.__file__))],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    build(**vars(p.parse_args()))
