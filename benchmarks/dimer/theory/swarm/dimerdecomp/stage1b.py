"""Stage 1b (lite): frozen-density pieces only (no dimer SCF; E_int is taken from the benchmark label, which
stage 1 reproduces to <1e-3 kcal/mol) for extra TRAIN frames, used only for the pairwise atom-atom fit of the
exchange-repulsion (section 3b-iii). Cached to cache/L{system}_train_{row}.npz.

Run: python -IB stage1b.py <system> <part> <nparts> <n_train>
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from pyscf import dft
from common import *
from stage1 import vnuc_of, energy


def one(system, split, row):
    z, x, lab = load(system, split, row)
    nA = NA[system]
    n = len(z)
    mAB = build(z, x)
    mA, mB = build(z[:nA], x[:nA]), build(z[nA:], x[nA:])
    fA, fB = rhf(mA), rhf(mB)
    nao, a = mAB.nao, mA.nao
    S = mAB.intor("int1e_ovlp"); T = mAB.intor("int1e_kin")
    VA, VB = vnuc_of(mAB, range(nA)), vnuc_of(mAB, range(nA, n))
    h = T + VA + VB
    DA = np.zeros((nao, nao)); DA[:a, :a] = fA.make_rdm1()
    DB = np.zeros((nao, nao)); DB[a:, a:] = fB.make_rdm1()
    CA = np.zeros((nao, mA.nelectron // 2)); CA[:a] = fA.mo_coeff[:, : mA.nelectron // 2]
    CB = np.zeros((nao, mB.nelectron // 2)); CB[a:] = fB.mo_coeff[:, : mB.nelectron // 2]
    C = np.hstack([CA, CB])
    So = C.T @ S @ C
    DHL = 2 * C @ np.linalg.inv(So) @ C.T
    from pyscf import scf
    vj, vk = scf.hf.get_jk(mAB, [DA, DB, DHL], hermi=1)
    RA, RB = mA.atom_coords(), mB.atom_coords()
    Enn = float((mA.atom_charges()[:, None] * mB.atom_charges()[None] / np.linalg.norm(RA[:, None] - RB[None], axis=-1)).sum())
    Eelst = Enn + float(np.einsum("ij,ji", DA, VB) + np.einsum("ij,ji", DB, VA) + np.einsum("ij,ji", DA, vj[1]))
    EHL = energy(h, DHL, vj[2], vk[2]) + mAB.energy_nuc()
    g = dft.gen_grid.Grids(mAB); g.level = 2; g.build()
    ao = dft.numint.eval_ao(mAB, g.coords)
    rA = np.einsum("gi,ij,gj->g", ao, DA, ao); rB = np.einsum("gi,ij,gj->g", ao, DB, ao)
    nA_o = CA.shape[1]
    return dict(EA=fA.e_tot, EB=fB.e_tot, Eelst=Eelst, EHL=EHL, Srho=float((rA * rB * g.weights).sum()), Sab=So[:nA_o, nA_o:],
                epsA=fA.mo_energy, epsB=fB.mo_energy, z=z, x=x, nA=nA, EI_label_eV=lab["EI"], strong=lab["strong"], rho=lab["rho"])


def main():
    system, part, nparts, ntr = (int(v) for v in sys.argv[1:5])
    items = [it for it in sample(system, n_train=ntr) if it[0] == "train"][part::nparts]
    t0 = time.time()
    for split, row in items:
        f = CACHE / f"L{system}_{split}_{row}.npz"
        if f.exists():
            continue
        r = one(system, split, row)
        tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, **r); tmp.rename(f)
        if time.time() - t0 > 480:
            break
    print("done", system, part, time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
