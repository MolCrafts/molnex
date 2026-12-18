"""Public entry point. Refuse untested host torsions even when all are threefold."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from bond_harmonics import attach, head
from torsion_scan.common import require


def check_host(sites, terms):
    """Identify a supported heavy-atom tree and match the amplitude on every path."""
    if not terms:
        require(sorted(sites["z"]) == [1, 1, 8], "Only water can be a spectator")
        return
    paths = head.paths(sites, terms)
    z = sites["z"]
    heavy = {i: [] for i, n in enumerate(z) if n != 1}
    for i, j in sites["bonds"]:
        if i in heavy and j in heavy:
            heavy[i].append(j)
            heavy[j].append(i)
    # On these seven stars, element and heavy degree uniquely identify the tree.
    kinds = {
        ((6, 1), (6, 1)): "ethane",
        ((6, 1), (8, 1)): "methanol",
        ((6, 1), (6, 1), (8, 2)): "dimethyl ether",
        ((6, 1), (6, 2), (8, 1)): "ethanol",
        ((6, 1), (6, 1), (6, 2)): "propane",
        ((6, 1), (6, 1), (6, 3), (8, 1)): "isopropanol",
        ((6, 1), (6, 1), (6, 1), (6, 4), (8, 1)): "tert-butanol",
    }
    key = tuple(sorted((z[i], len(v)) for i, v in heavy.items()))
    require(key in kinds, "Outside the seven tested heavy-atom graphs")
    name = kinds[key]
    h_c_c_h = 0.12 if name in ("ethane", "propane") else 1.4 / 9
    lookup = {
        (1, 6, 6, 1): h_c_c_h,
        (1, 6, 6, 6): 0.13,
        (1, 6, 6, 8): 0.09,
        (1, 6, 8, 1): 0.123,
        (1, 6, 8, 6): 0.337,
        (1, 8, 6, 6): 0.06,
    }
    for atoms, t in zip(paths.atoms, terms, strict=True):
        e = tuple(z[i] for i in atoms)
        expected = lookup.get(min(e, e[::-1]))
        require(
            expected is not None
            and math.isclose(t[4], expected, rel_tol=0, abs_tol=1e-12)
            and t[5:] == [1, 3],
            f"Incompatible host torsion {e} for {name}. Expected fixed host terms.",
        )


def apply(src, dest, weights):
    _, _, p = attach.baseline(src)
    for name, template in p["templates"].items():
        check_host(template, p["harmonic"][name]["dihedrals"])
    return attach.write(src, dest, weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    print(apply(**vars(p.parse_args())))
