"""Exact atom-pair partition of the density overlap (no fitted model): Hirshfeld atoms of each frozen monomer,
S_ij = int w_i rho_A w_j rho_B on a dimer grid (valence densities; free-atom RHF promolecule weights, per monomer).
Reference geometry only. Output cache/hirsh.npz : name -> (nA, nB) matrix. Used to test the partition conventions
without any fitting error."""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dimerdecomp"))
from pyscf import dft, scf
from common import build
from common2 import records, DD, CACHE


def one(r):
    d = np.load(DD / "cache" / r["name"])
    z, x, nA = d["z"], d["x"], int(d["nA"])
    mAB = build(z, x)
    g = dft.gen_grid.Grids(mAB); g.level = 3; g.build()
    parts = []
    for zz, xx, mo in ((z[:nA], x[:nA], d["moA"]), (z[nA:], x[nA:], d["moB"])):
        mol = build(zz, xx)
        nocc = mol.nelectron // 2; nc = int((zz > 1).sum())
        ao = dft.numint.eval_ao(mol, g.coords)
        rho = 2 * ((ao @ mo[:, nc:nocc]) ** 2).sum(1)
        free = scf.hf.init_guess_by_atom(mol)
        pro = np.stack([np.einsum("gi,ij,gj->g", ao[:, a:b], free[a:b, a:b], ao[:, a:b]) for a, b in mol.aoslice_by_atom()[:, 2:]])
        parts.append(pro / pro.sum(0).clip(1e-300) * rho)
    return np.einsum("ig,jg,g->ij", parts[0], parts[1], g.weights)


if __name__ == "__main__":
    recs = records()
    with Pool(16) as p:
        res = p.map(one, recs, chunksize=4)
    np.savez(CACHE / "hirsh.npz", **{r["name"][:-4]: s for r, s in zip(recs, res)})
    print("done")
