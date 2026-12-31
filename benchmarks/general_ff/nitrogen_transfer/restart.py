"""Continue a conventional RKS control from its own validated density after interruption."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from field_response import common as c
from nitrogen_transfer import control


def solve(root, view, checkpoint, token, dest, threads):
    import pyscf
    from pyscf import dft, gto, lib, scf
    from pyscf.data.nist import BOHR

    _, _, cases = control.inputs(root)
    row = cases[view]
    c.require(c.digest(checkpoint) == token and 1 <= threads <= 4, "Checkpoint changed")
    lib.num_threads(threads)
    start = time.monotonic()
    x = np.asarray(row["x"])
    z = np.asarray(row["z"])
    mol = gto.M(
        atom=list(zip(row["z"], x, strict=True)),
        basis="def2-tzvpd",
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
        max_memory=4800,
    )
    saved, cache = scf.chkfile.load_scf(str(checkpoint))
    c.require(
        saved.basis == mol.basis
        and saved.charge == mol.charge
        and saved.spin == mol.spin
        and saved.nao == mol.nao
        and saved.nelectron == mol.nelectron
        and np.array_equal(saved.atom_charges(), z)
        and np.isfinite(cache["e_tot"]),
        "Wrong basis or charge",
    )
    np.testing.assert_allclose(saved.atom_coords(), mol.atom_coords(), rtol=0, atol=1e-12)
    mf = dft.RKS(mol, xc="pbe0")
    overlap = mf.get_ovlp()
    coeff = cache["mo_coeff"]
    np.testing.assert_allclose(coeff.T @ overlap @ coeff, np.eye(mol.nao), rtol=0, atol=1e-8)
    guess = mf.make_rdm1(coeff, cache["mo_occ"])
    np.testing.assert_allclose(np.einsum("ij,ji->", guess, overlap), z.sum(), atol=1e-7, rtol=0)
    c.require(
        not dest.exists() and pyscf.__version__ == "2.15.1", "Target exists or unexpected solver"
    )
    print("Verified", view, "nao", mol.nao, "initial E", cache["e_tot"], flush=True)
    mf.verbose = 4
    mf.chkfile = str(dest)
    mf.grids.level = 5
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.direct_scf_tol = 1e-14
    mf.max_cycle = 100
    mf.kernel(dm0=guess)
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    c.require(mf.converged and np.isfinite(mf.e_tot), "SCF failed")
    dm = mf.make_rdm1()
    e = abs(float(np.einsum("ij,ji->", dm, overlap)) - int(z.sum()))
    c.require(e < 1.0e-7, "Wrong electron count")
    moment = np.asarray(mf.dip_moment(unit="AU", verbose=0, origin=(0.0, 0.0, 0.0))) * BOHR
    direct = x.T @ z - np.einsum("aij,ji->a", mol.intor("int1e_r", comp=3), dm) * BOHR
    np.testing.assert_allclose(moment, direct, rtol=0, atol=1e-9)
    result = dict(
        uid=row["uid"],
        program=c.digest(__file__),
        source=control.SOURCE,
        plan=control.DESIGN,
        worker=control.SOLVER,
        checkpoint=token,
        threads=threads,
        energy=float(mf.e_tot),
        dipole=moment.tolist(),
        electron_error=e,
        version=pyscf.__version__,
        seconds=time.monotonic() - start,
    )
    print("Finished", view, c.save(root / "strict" / (view + ".json"), result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("view", choices=["original", "inverted"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("token")
    p.add_argument("dest", type=Path)
    p.add_argument("--threads", type=int, default=4)
    solve(**vars(p.parse_args()))
