"""Independent gas-phase response for the two XH2 component fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import molpy as mp
import numpy as np
import pyscf
from pyscf import dft, gto, lib

GEOMETRY = "b3738d25ca01b25210e47980f2d8dc1a6f8c28af500dd3312c0613a519e74179"
COULOMB = 332.0637132991921


def calc(row):
    x, z, p = map(lambda k: np.array(row[k]), ("x", "z", "probe"))
    bohr = lib.param.BOHR
    mol = gto.M(
        atom=[(int(v), tuple(r)) for v, r in zip(z, x, strict=True)],
        unit="Angstrom",
        verbose=0,
        basis="def2-tzvpd",
        charge=0,
        spin=0,
        max_memory=4000,
    )
    pos = mol.intor_symmetric("int1e_r", comp=3)
    nuclear = z @ mol.atom_coords()

    def solve(field, dm=None):
        model = dft.RKS(mol, xc="pbe0").density_fit()
        model.grids.level = 4
        model.conv_tol = 1e-12
        model.conv_tol_grad = 5e-8
        model.max_cycle = 100
        h = model.get_hcore() + np.einsum("x,xij->ij", field, pos)
        model.get_hcore = lambda *_: h
        model.kernel(dm0=dm)
        if not model.converged:
            raise ValueError("SCF not converged")
        dip = model.dip_moment(unit="AU", verbose=0, origin=(0.0, 0.0, 0.0))
        energy = model.e_tot - field @ nuclear
        return float(energy), dip, model.make_rdm1()

    energy, dipole, dm = solve(np.zeros(3))
    phi = mp.ff.charge.EspGrid(p, x).potential(z.astype(float))
    for j in range(0, len(p), 64):
        integrals = mol.intor("int1e_grids", grids=p[j : j + 64] / bohr)
        phi[j : j + 64] -= np.einsum("pij,ij->p", integrals, dm) / bohr
    data = dict(
        energy=energy, dipole_eA=(dipole * bohr).tolist(), potential=(phi * COULOMB).tolist()
    )
    if z[0] != 8:
        return data
    outputs = []
    for step in (1e-3, 5e-4):
        fields = []
        columns = []
        moments = []
        for axis in np.eye(3):
            negative = solve(-step * axis, dm)
            positive = solve(step * axis, dm)
            moments.append((negative[0] - positive[0]) / (2 * step))
            columns.append((positive[1] - negative[1]) / (2 * step) * bohr**3)
            fields.append([dict(energy=e, dipole=d.tolist()) for e, d, _ in (negative, positive)])
        alpha = np.column_stack(columns)
        rec = dict(
            step=step,
            alpha_A3=alpha.tolist(),
            isotropic_A3=float(np.trace(alpha) / 3),
            reciprocity_A3=float(abs(alpha - alpha.T).max()),
            energy_derivative_error_au=float(abs(moments - dipole).max()),
            samples=fields,
        )
        print(
            step,
            rec["isotropic_A3"],
            rec["reciprocity_A3"],
            rec["energy_derivative_error_au"],
            flush=True,
        )
        outputs.append(rec)
    delta = float(abs(np.array(outputs[0]["alpha_A3"]) - alpha).max())
    if (
        delta > 5e-4
        or rec["reciprocity_A3"] > 1e-4
        or rec["energy_derivative_error_au"] > 1e-4
        or np.linalg.eigvalsh(alpha).min() <= 0
    ):
        raise ValueError(f"Check finite field convergence {delta}")
    return dict(**data, fields=outputs, step_variation_A3=delta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    lib.num_threads(args.threads)
    path = args.folder / "geometry.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != GEOMETRY:
        raise ValueError("Wrong diagnostic geometry")
    result = dict(geometry=GEOMETRY, version=pyscf.__version__, bohr=lib.param.BOHR)
    for name, item in json.loads(path.read_text()).items():
        result[name] = calc(item)
        print(name, result[name]["dipole_eA"], flush=True)
    (args.folder / "pbe0.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
