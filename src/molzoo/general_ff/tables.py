"""Map tied internal coefficients to explicit, one-based classical table rows."""

from __future__ import annotations

import molpy as mp
import numpy as np

from . import physics, vdw
from .validation import require

SCHEMA = "molnex.classical.1"


def header(profile, source: str) -> dict:
    convention = physics.PROFILES[profile]
    return dict(
        schema=SCHEMA,
        profile=profile,
        units=["kcal/mol", "angstrom", "e", "degree"],
        scale14=[convention.lj14, convention.coul14],
        mix_sigma=convention.mix,
        mix_epsilon="geometric",
        templates={},
        source=source,
    )


def _rows(group, coefficients):
    # Convert all rows of one family together, avoiding one small array per path.
    indices = (group.index + 1).tolist()
    values = coefficients[group.owner].tolist()
    return [[ids, value] for ids, value in zip(indices, values, strict=True)]


def _terms(g, coeff, profile):
    bond, angle, torsion, plane = physics.split(g, coeff, profile)
    length, depth = physics.equilibrium(g.bond, bond, profile.morse)
    theta, k = physics.equilibrium(g.angle, angle, False)
    require(
        np.all((length > 0) & (length < 4)) and np.all((theta > 0) & (theta <= np.pi + 1e-10)),
        "Invalid equilibrium",
    )
    b = (depth, g.bond.seed[:, 2], length) if profile.morse else (depth, length)
    return dict(
        bond=_rows(g.bond, np.column_stack(b)),
        angle=_rows(g.angle, np.column_stack((k, np.rad2deg(theta)))),
        proper=_rows(g.proper, torsion),
        improper=_rows(g.improper, plane / 3),
    )


class Template:
    """Compute MolPy atom properties once, even for several parameter conventions."""

    def __init__(self, smiles, g, support):
        self.smiles = smiles
        self.labels = [vdw.NAMES[k] for k in g.types]
        self.unfitted = sorted({k for k in self.labels if not support[k]})
        frame = mp.Frame({"atoms": {"atomic_number": g.z}})
        mp.Element.fill_masses(frame)
        self.mass = frame["atoms"]["mass"]
        self.radii = mp.Atomistic.from_frame(frame).covalent_radii()

    def row(self, g, coeff, profile, proof) -> dict:
        """Every row owns its lists. Mutating one result cannot affect another."""
        return dict(
            smiles=self.smiles,
            z=g.z.tolist(),
            charge_e=g.charge.tolist(),
            covalent_A=self.radii.tolist(),
            mass=self.mass.tolist(),
            lj_type=self.labels.copy(),
            sigma_A=g.sigma.tolist(),
            epsilon_kcal=g.well.tolist(),
            uncalibrated_lj=self.unfitted.copy(),
            one_four=int(g.onefour.sum()),
            projection=proof,
            **_terms(g, coeff, profile),
        )
