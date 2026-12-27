"""Single-point, full-counterpoise dimer energies for the missing LJ environments."""

from __future__ import annotations

import time
from pathlib import Path

import dftd3
import molpy as mp
import numpy as np
import pyscf
from dftd3.interface import DispersionModel, RationalDampingParam
from pyscf import df, dft, gto, lib
from pyscf.data import nist

from field_response.common import digest, require

SPEC = "8d8433202e30e61ab2e7fad8fb5acc44725be8f50dea8577dfcbf5fb04a27dc5"
KCAL = 627.5094740631
AUX = "def2-universal-jkfit"
TOL = 1.0e-10


def identity(basis, level):
    require(
        pyscf.__version__ == "2.15.1"
        and dftd3.__version__ == "1.2.1"
        and lib.num_threads() == 1,
        "Unexpected reference engine",
    )
    (so,) = Path(dftd3.__file__).parent.glob("_libdftd3*.so")
    return dict(
        program=digest(__file__),
        protocol=SPEC,
        dftd3=dftd3.__version__,
        dispersion=digest(so),
        pyscf=pyscf.__version__,
        numpy=np.__version__,
        threads=1,
        method="PBE0",
        damping="D3(BJ)",
        atm=False,
        basis=basis,
        aux=AUX,
        level=level,
        tolerance=TOL,
        bohr=nist.BOHR,
        kcal=KCAL,
    )


def delta(z, x):
    model = DispersionModel(
        np.ascontiguousarray(z, dtype=np.int32), np.ascontiguousarray(x / nist.BOHR)
    )
    value = model.get_dispersion(RationalDampingParam(method="pbe0", atm=False), grad=False)
    require(np.isfinite(value["energy"]), "Nonfinite dispersion")
    return float(value["energy"])


def molecule(x, z, active, basis):
    frame = mp.Frame({"atoms": {"atomic_number": np.asarray(z)}})
    mp.Element.fill_symbols(frame)
    labels = [
        ("" if on else "ghost-") + symbol
        for symbol, on in zip(frame["atoms"]["element"], active, strict=True)
    ]
    mol = gto.M(
        atom=list(zip(labels, x.tolist(), strict=True)),
        unit="Angstrom",
        spin=0,
        charge=0,
        basis=basis,
        cart=False,
        max_memory=1950,
        verbose=0,
    )
    np.testing.assert_allclose(mol.atom_coords() * nist.BOHR, x, rtol=0, atol=1e-10)
    require(
        mol.nelectron == int(z[active].sum())
        and mol.nelectron % 2 == 0
        and np.array_equal(mol.atom_charges(), z * active),
        "Invalid electron count",
    )
    return mol


def compute(row, basis="def2-tzvpd", level=2, *, share=True, progress=False):
    start = time.perf_counter()
    require(lib.num_threads() == 1 and level in (2, 3, 4), "Expected single-thread grid")
    x = np.array(row["xyz"], dtype=float)
    z = np.array(row["z"], dtype=int)
    m = row["n"]
    require(
        2 <= m <= len(z) - 2 and x.shape == (len(z), 3) and np.isfinite(x).all(), "Bad dimer"
    )
    x, _ = mp.op.center_points(x)
    left = np.arange(len(x)) < m
    records = {}
    grid = fit = ao0 = fit0 = None
    for name, active in (("ab", np.ones(len(x), bool)), ("a", left), ("b", ~left)):
        mol = molecule(x, z, active, basis)
        aux = df.addons.make_auxmol(mol, AUX)
        ao = mol.intor_symmetric("int1e_ovlp")
        ov = aux.intor_symmetric("int1e_ovlp")
        if grid is None:
            ao0, fit0 = ao, ov
            grid = dft.gen_grid.Grids(mol)
            grid.level = level
            grid.build(with_non0tab=True)
            weights = grid.weights.copy()
            pts = grid.coords.copy()
        require(
            ao.shape == ao0.shape and ov.shape == fit0.shape, "Inconsistent counterpoise basis"
        )
        deviation = max(abs(ao - ao0).max(), abs(ov - fit0).max())
        require(deviation < 1e-10, "Mismatch in counterpoise integrals")
        mf = dft.RKS(mol, xc="PBE0").density_fit(auxbasis=AUX)
        mf.grids = grid
        mf.small_rho_cutoff = 0.0
        mf.conv_tol = TOL
        mf.conv_tol_grad = 3e-7
        mf.chkfile = None
        mf.max_cycle = 90
        # Three-center integrals are the same for the two ghost calculations.
        # Check both overlap matrices before sharing the fitted Coulomb operator.
        if fit is not None and share:
            mf.with_df = fit
        energy = float(mf.kernel())
        if not mf.converged:
            dm = mf.make_rdm1()
            mf.level_shift = 0.15
            energy = float(mf.kernel(dm0=dm))
            require(mf.converged, "Unconverged shifted initial state")
            dm = mf.make_rdm1()
            mf.level_shift = 0.0
            energy = float(mf.kernel(dm0=dm))
            retry = True
        else:
            retry = False
        require(
            mf.converged and np.isfinite(energy) and mf.with_df.auxmol.nao == aux.nao,
            "Counterpoise failed",
        )
        if share and fit is None:
            fit = mf.with_df
        np.testing.assert_array_equal(mf.grids.coords, pts)
        np.testing.assert_array_equal(mf.grids.weights, weights)
        err = abs(float(np.einsum("ij,ji", mf.make_rdm1(), ao)) - mol.nelectron)
        require(err < 1e-7, "Trace of density")
        records[name] = dict(
            energy=energy,
            dispersion=delta(z[active], x[active]),
            cycles=int(mf.cycles),
            retry=retry,
            electrons=mol.nelectron,
            number_error=err,
            overlap=float(deviation),
            converged=bool(mf.converged),
        )
        if progress:
            print(
                name,
                mol.nao,
                aux.nao,
                len(weights),
                mf.cycles,
                round(time.perf_counter() - start, 2),
                flush=True,
            )

    def difference(k):
        return KCAL * (records["ab"][k] - records["a"][k] - records["b"][k])

    scf = difference("energy")
    correction = difference("dispersion")
    return dict(
        parts=records,
        base=scf,
        d3=correction,
        total=scf + correction,
        grid=len(weights),
        nao=mol.nao,
        naux=aux.nao,
        shared=share,
        seconds=time.perf_counter() - start,
    )
