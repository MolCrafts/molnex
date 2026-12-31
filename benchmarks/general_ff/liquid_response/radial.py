"""Conservative finite-range corrections for the archived 60A rigid-water tables.

The unit response uses rigid-centre dilations, not a dilation of the O-H bonds.
Energy in kcal/mol, force in kcal/(mol A), pressure in atm. No barostat or
arbitrary offset is applied to an engine observable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import molpy as mp
import numpy as np

from liquid_check import system as water
from native_tables.periodic import pair
from nonbonded.pair_export import pair_value, sample_curve


@dataclass(frozen=True)
class Switch:
    inner: float
    outer: float

    def __post_init__(self):
        if not 0.45 < self.inner < self.outer <= 12:
            raise ValueError("Invalid radial support")

    def values(self, r):
        span = self.outer - self.inner
        t = np.clip((np.asarray(r) - self.inner) / span, 0.0, 1.0)
        # C2 boundary conditions keep the existing spline endpoint derivatives.
        return (1 - t) ** 3 * (1 + 3 * t + 6 * t**2), 30 * t**2 * (1 - t) ** 2 / span

    def response(self, xyz, box):
        if not (
            np.isfinite(xyz).all() and xyz.shape == (water.N, 3, 3) and box > 2 * self.outer
        ):
            raise ValueError("Expected an intact cubic box with unique nearest images")
        oxy = xyz[:, 0]
        center = water.center(xyz)[:, 0]
        neighbors = mp.core.NeighborList(self.outer)
        neighbors.build(np.ascontiguousarray(oxy), mp.Box.cube(box))
        pairs = neighbors.neighbors()
        i, j = pairs.query_point_indices(), pairs.point_indices()
        d = -pairs.disp()
        image = (oxy[i] - oxy[j]) - d
        r = np.sqrt(pairs.dist_sq())
        if (r < 0.45).any():
            raise ValueError("Overlapping oxygen sites")
        e, f = self.values(r)
        pair = d * (f / r)[:, None]
        force = np.zeros_like(xyz)
        np.add.at(force[:, 0], i, pair)
        np.add.at(force[:, 0], j, -pair)
        w = np.sum(pair * (center[i] - center[j] - image))
        return e.sum(), water.NKTV2P * w / (3 * box**3), force

    def table(self, folder, strength):
        if not np.isfinite(strength) or abs(strength) > 0.15:
            raise ValueError("Unvalidated O-O correction")
        tables = mp.io.lammps.LammpsPairTables.read(folder / "system.table")
        if tables.names[:2] != ["R1_1", "R1_2"]:
            raise ValueError("Unexpected water table layout")
        config = json.loads((folder / "parameters.json").read_bytes())
        template = config["templates"]["water"]
        oxygen = (template, 0)
        aa = pair(oxygen, oxygen)
        electric = config["electric"]
        original = sample_curve("R1_1", aa, aa, electric)
        if str(original).encode() != tables.section("R1_1"):
            raise ValueError("O-O formula does not reproduce source knots")

        def corrected(r, a, b, k, **kw):
            u, f = pair_value(r, a, b, k, **kw)
            du, df = self.values(r)
            return u + strength * du, f + strength * df

        # Regenerate the whole analytic curve, including both columns and the
        # endpoint slope. Force extrema generally move off the old mesh.
        if strength:
            tables.replace(
                sample_curve("R1_1", aa, aa, electric, evaluate=corrected, refine_first=True)
            )
        result = bytearray()
        tables.write(result)
        return result.decode()


# A smooth, weak correction outside the first O-O peak.
TAIL = Switch(3.15, 8.50)
