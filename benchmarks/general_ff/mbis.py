"""THEMol storage adapter shared by training, evaluation and label audits.

The HDF5 interface supplies the original arrays. MolPy owns coordinates,
electronic signs, shell packing and multipoles. All rows stay in map order.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

CHARGE_LIMIT = 0.05
MOMENT_LIMIT = 1e-6


def valence_shell(z, q, populations, inverse_widths, *, step=None):
    """Check an exported site table before reducing its inner shells in MolPy."""
    nuclear = np.asarray(z, dtype=float)
    shells = mp.ff.charge.SlaterShells(
        np.asarray(populations, dtype=float), np.asarray(inverse_widths, dtype=float)
    )
    _, discrepancy = shells.charge_balance(nuclear, np.asarray(q, dtype=float))
    if discrepancy > 1e-10:
        raise ValueError("Shell populations disagree with site charges")
    core, outer = shells.valence(nuclear, step=step)
    return shells, core, outer


class ChargeMismatch(ValueError):
    """A well-formed MBIS density disagrees with the formal molecular charge."""

    def __init__(self, charge, formal):
        self.charge = charge
        self.formal = formal
        super().__init__(f"MBIS charge {charge} differs from formal charge {formal}")


class MbisRecord:
    """One checked, explicitly mapped THEMol geometry and its density labels."""

    def __init__(self, group, smiles, numbers, formal):
        if group["mapped_isomeric_smiles"].asstr()[()] != smiles:
            raise ValueError("Mapped SMILES differ between HDF5 and index")
        n = len(numbers)

        def column(dataset):
            if dataset.shape != (n, 1):
                raise ValueError(f"Expected one scalar per atom, found {dataset.shape}")
            return dataset[:, 0]

        elements = column(group["atomic_numbers"])
        if not np.array_equal(elements, numbers):
            raise ValueError("Unexpected MBIS element or atom order")
        self.z = elements.astype(np.int64)
        self.x, _ = mp.op.center_points(group["coords"][:].astype(float, copy=False))
        info = group["mbis_info"]
        self.q = column(info["atomic_charge"]).astype(float, copy=False)
        self.volume = column(info["atomic_volumes"])
        self.rows = group["parameters"][:]
        self.shells = mp.ff.charge.SlaterShells.from_rows(n, self.rows, slots=5)
        moments = mp.ff.charge.AtomicMultipoles(
            info["atomic_dipole"][:], info["atomic_quadrupole"][:], electron_density=True
        )
        self.mu = moments.dipoles
        self.theta = moments.quadrupoles
        if self.x.shape != (n, 3) or self.mu.shape != self.x.shape:
            raise ValueError("Inconsistent coordinate or multipole rows")
        if not np.isfinite(self.volume).all():
            raise ValueError("Non-finite MBIS volume")
        total, population = self.shells.charge_balance(self.z.astype(float), self.q)
        trace, asymmetry = moments.quadrupole_residuals()
        self.errors = (abs(total - formal), population, trace, asymmetry)
        if not np.isfinite(self.errors).all() or max(self.errors[1:]) > MOMENT_LIMIT:
            raise ValueError(f"Invalid shell population or multipoles {self.errors}")
        if self.errors[0] > CHARGE_LIMIT:
            raise ChargeMismatch(total, formal)

    def labels(self):
        """The site tensors common to the point-charge and density experiments."""
        return dict(
            z=self.z,
            x=self.x,
            q=self.q,
            mu=self.mu,
            theta=self.theta,
            pop=self.shells.populations,
            width=self.shells.inverse_widths,
            shell_count=self.shells.counts,
        )

    def reference(self):
        """JSON form with the physical signs and the original variable-length shells."""
        return dict(
            q=self.q.tolist(),
            mu=self.mu.tolist(),
            theta=self.theta.tolist(),
            shells=self.rows.tolist(),
        )
