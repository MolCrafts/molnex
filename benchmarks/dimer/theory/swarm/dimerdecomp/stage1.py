"""Stage 1: exact RHF/6-31G* pieces per dimer, cached to cache/s{system}_{split}_{row}.npz.

E_int (uncorrected and counterpoise), frozen-density electrostatics, Heitler-London energy and its split,
infinite-order and second-order induction of each monomer in the frozen potential of the other (no exchange,
monomer basis), density overlap, orbital overlaps. Monomer MOs are stored for the model stages.

Run: python -IB stage1.py <system> <part> <nparts> [n_train_extra]
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from pyscf import dft
from common import *


def vnuc_of(mol, atoms):
    v = 0.0
    for i in atoms:
        with mol.with_rinv_at_nucleus(i):
            v = v - mol.atom_charge(i) * mol.intor("int1e_rinv")
    return v


def energy(h, dm, vj, vk):
    return float(np.einsum("ij,ji", h, dm) + 0.5 * np.einsum("ij,ji", vj - 0.5 * vk, dm))


def one(system, split, row):
    z, x, lab = load(system, split, row)
    nA = NA[system]
    n = len(z)
    isA = np.arange(n) < nA
    mAB = build(z, x)
    mA, mB = build(z[:nA], x[:nA]), build(z[nA:], x[nA:])
    fAB, fA, fB = rhf(mAB), rhf(mA), rhf(mB)
    out = dict(conv=np.array([fAB.converged, fA.converged, fB.converged]), EAB=fAB.e_tot, EA=fA.e_tot, EB=fB.e_tot)
    # counterpoise
    gA, gB = rhf(build(z, x, ghost=~isA)), rhf(build(z, x, ghost=isA))
    out.update(EA_cp=gA.e_tot, EB_cp=gB.e_tot)
    nao, a = mAB.nao, mA.nao
    S = mAB.intor("int1e_ovlp")
    T = mAB.intor("int1e_kin")
    VA, VB = vnuc_of(mAB, range(nA)), vnuc_of(mAB, range(nA, n))
    h = T + VA + VB
    DA = np.zeros((nao, nao)); DA[:a, :a] = fA.make_rdm1()
    DB = np.zeros((nao, nao)); DB[a:, a:] = fB.make_rdm1()
    CA = np.zeros((nao, mA.nelectron // 2)); CA[:a] = fA.mo_coeff[:, : mA.nelectron // 2]
    CB = np.zeros((nao, mB.nelectron // 2)); CB[a:] = fB.mo_coeff[:, : mB.nelectron // 2]
    C = np.hstack([CA, CB])
    So = C.T @ S @ C
    Soi = np.linalg.inv(So)
    DHL = 2 * C @ Soi @ C.T
    dD = DHL - DA - DB
    vj, vk = fAB.get_jk(mAB, [DA, DB, dD], hermi=1)
    RA, RB = mA.atom_coords(), mB.atom_coords()
    ZA, ZB = mA.atom_charges(), mB.atom_charges()
    Enn = float((ZA[:, None] * ZB[None] / np.linalg.norm(RA[:, None] - RB[None], axis=-1)).sum())
    e_nucel = float(np.einsum("ij,ji", DA, VB) + np.einsum("ij,ji", DB, VA))
    e_J = float(np.einsum("ij,ji", DA, vj[1]))
    Eelst = Enn + e_nucel + e_J
    EX = float(-0.5 * np.einsum("ij,ji", DA, vk[1]))  # pure exchange integral between frozen densities
    F0 = h + vj[0] + vj[1] - 0.5 * (vk[0] + vk[1])  # Fock operator of the superposed density DA+DB
    T1 = float(np.einsum("ij,ji", dD, F0))
    T2 = float(0.5 * np.einsum("ij,ji", dD, vj[2] - 0.5 * vk[2]))
    EHL = energy(h, DHL, vj.sum(0), vk.sum(0)) + mAB.energy_nuc()
    out.update(Eelst=Eelst, Enn=Enn, Enucel=e_nucel, EJ=e_J, EX=EX, T1=T1, T2=T2, EHL=EHL)
    # pieces of T1: kinetic, and split of the one-electron-model term
    out["T1_kin"] = float(np.einsum("ij,ji", dD, T))
    # orbital-overlap quantities in the monomer occupied MO basis
    nA_o = CA.shape[1]
    Sab = So[:nA_o, nA_o:]
    Fmo = C.T @ F0 @ C
    out.update(Sab=Sab, Fmo=Fmo, So=So, epsA=fA.mo_energy, epsB=fB.mo_energy)
    # monomer Fock matrices in own occupied space (diag = eps) vs F0 on-site blocks -> on-site shift
    # density overlap on a dimer grid
    g = dft.gen_grid.Grids(mAB); g.level = 3; g.build()
    ao = dft.numint.eval_ao(mAB, g.coords)
    rA = np.einsum("gi,ij,gj->g", ao, DA, ao); rB = np.einsum("gi,ij,gj->g", ao, DB, ao)
    out["Srho"] = float((rA * rB * g.weights).sum())
    out["Srho_dHL"] = float((np.abs(np.einsum("gi,ij,gj->g", ao, dD, ao)) * g.weights).sum())
    # induction of each monomer in the frozen field of the other (own basis, no exchange)
    vembA = (VB + vj[1])[:a, :a]
    vembB = (VA + vj[0])[a:, a:]
    lam = 0.02
    for tag, mol, mf, vemb in (("A", mA, fA, vembA), ("B", mB, fB, vembB)):
        h0 = mf.get_hcore()
        d0 = mf.make_rdm1()
        e1 = float(np.einsum("ij,ji", d0, vemb))
        ep = rhf(mol, dm0=d0, hcore=h0 + lam * vemb).e_tot
        em = rhf(mol, dm0=d0, hcore=h0 - lam * vemb).e_tot
        ef = rhf(mol, dm0=d0, hcore=h0 + vemb)
        out[f"ind2_{tag}"] = (ep + em - 2 * mf.e_tot) / (2 * lam**2)
        out[f"indinf_{tag}"] = ef.e_tot - mf.e_tot - e1
        out[f"indinf_conv_{tag}"] = ef.converged
        out[f"e1_{tag}"] = e1
    out.update(moA=fA.mo_coeff, moB=fB.mo_coeff, z=z, x=x, nA=nA, EI_label_eV=lab["EI"], strong=lab["strong"], rho=lab["rho"])
    return out


def main():
    system, part, nparts = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    ntr = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    items = sample(system, n_train=ntr)[part::nparts]
    t0 = time.time()
    for split, row in items:
        f = CACHE / f"s{system}_{split}_{row}.npz"
        if f.exists():
            continue
        r = one(system, split, row)
        tmp = f.with_suffix('.tmp.npz')
        np.savez(tmp, **r)
        tmp.rename(f)
        eint = (r["EAB"] - r["EA"] - r["EB"])
        print(f"{system} {split} {row} Eint {eint*KCAL:9.3f} label {r['EI_label_eV']*KCAL/EV:9.3f} elst {r['Eelst']*KCAL:9.3f} "
              f"exch {(r['EHL']-r['EA']-r['EB']-r['Eelst'])*KCAL:9.3f} t {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > 480:
            break


if __name__ == "__main__":
    main()
