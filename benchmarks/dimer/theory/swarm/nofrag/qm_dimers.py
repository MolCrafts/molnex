"""Intermolecular charge transfer of the 256 cached dimers, RHF/6-31G* (spherical d).
Net charge of monomer A in the dimer by Mulliken, Loewdin and Hirshfeld partitions, for the SCF density,
the Heitler-London (frozen, orthogonalised) density and the plain superposition D_A + D_B.
Run: python -IB qm_dimers.py <part> <nparts>   -> ct/<name>.npz
"""
import sys, glob, os
from pathlib import Path
sys.path.insert(0, "/mdata/lijichen/molcrafts/molnex/benchmarks/dimer/theory/swarm/dimerdecomp")
import numpy as np
from pyscf import dft, scf
from common import build, rhf, CACHE
import scipy.linalg as sl
HERE = Path(__file__).resolve().parent
OUT = HERE / "ct"; OUT.mkdir(exist_ok=True)

def one(f):
    d = np.load(f)
    z, x, nA = d["z"], d["x"], int(d["nA"])
    mol = build(z, x)
    mf = rhf(mol)
    S = mol.intor("int1e_ovlp")
    D = mf.make_rdm1()
    a = d["moA"].shape[0]; nao = mol.nao
    noA, noB = int(z[:nA].sum()) // 2, int(z[nA:].sum()) // 2
    C = np.zeros((nao, noA + noB)); C[:a, :noA] = d["moA"][:, :noA]; C[a:, noA:] = d["moB"][:, :noB]
    DHL = 2 * C @ np.linalg.inv(C.T @ S @ C) @ C.T
    DS = np.zeros((nao, nao)); DS[:a, :noA and a] = 0
    DS = 2 * np.block([[d["moA"][:, :noA] @ d["moA"][:, :noA].T, np.zeros((a, nao - a))],
                       [np.zeros((nao - a, a)), d["moB"][:, :noB] @ d["moB"][:, :noB].T]])
    ZA = float(z[:nA].sum())
    aosl = mol.aoslice_by_atom()[:, 2:]
    Sh = sl.sqrtm(S).real
    grid = dft.gen_grid.Grids(mol); grid.level = 3; grid.build()
    ao = dft.numint.eval_ao(mol, grid.coords)
    free = scf.hf.init_guess_by_atom(mol)
    pro = np.stack([np.einsum("gi,ij,gj->g", ao[:, p:q], free[p:q, p:q], ao[:, p:q]) for p, q in aosl])
    w = pro / pro.sum(0).clip(1e-300)
    out = dict(conv=mf.converged, E=mf.e_tot)
    for tag, P in (("scf", D), ("hl", DHL), ("sup", DS)):
        pop = np.einsum("ij,ji->i", P, S)
        qm = np.array([z[i] - pop[p:q].sum() for i, (p, q) in enumerate(aosl)])
        popl = np.diag(Sh @ P @ Sh)
        ql = np.array([z[i] - popl[p:q].sum() for i, (p, q) in enumerate(aosl)])
        rho = np.einsum("gi,ij,gj->g", ao, P, ao)
        qh = z - (w * rho * grid.weights).sum(1)
        out.update({f"mul_{tag}": qm, f"low_{tag}": ql, f"hir_{tag}": qh})
    return out

if __name__ == "__main__":
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    files = sorted(glob.glob(str(CACHE / "s[15]_*.npz")))[part::nparts]
    for f in files:
        o = OUT / os.path.basename(f)
        if o.exists(): continue
        np.savez(o, **one(f))
    print("done", part, len(files))
