"""QM reference stage (RHF/6-31G*, frozen monomer densities, no dimer SCF).

Per dimer, at the reference geometry and at 12 rigid displacements of monomer B (+-h along x,y,z; +-theta about
x,y,z through the centre of mass of B):
  E_exch = E_HL - E_A - E_B - E_elst   (Heitler-London, as ../dimerdecomp/stage1.py)
  E_elst, E_X (exchange integral), T1, T2
  S_rho  = int rho_A rho_B           analytically (4-centre overlap integrals), all-electron and valence-only
  S2     = sum_ab <a|b>^2            all occupied and valence-only
At the reference geometry also the range-separated exchange integrals
  X_LR(w) = 1/2 Tr D_A K^{erf(w r)/r}[D_B]      (w -> 0: (2w/sqrt(pi)) * 2 S2 ;  w -> inf: -E_X)
so that X_SR(w) = -E_X - X_LR(w)  (w -> inf: (pi/(2 w^2)) S_rho... see report).
Output: cache/q_<name>.npz.   Run: python -IB stageq.py <part> <nparts>
"""
import sys, time, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dimerdecomp"))
from pyscf import scf
from common import build, rhf, NA

DD = HERE.parent / "dimerdecomp"
CACHE = HERE / "cache"
H_T, H_R = 0.01, 0.005  # bohr, rad
BOHR = 0.529177210903
OMEGAS = np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.7, 1.0, 1.5, 2.5, 4.0, 8.0])
MASS = {1: 1.008, 6: 12.011, 8: 15.999}


def rotmat(axis, th):
    k = np.zeros(3); k[axis] = 1.0
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def displacements():
    """list of (tag, translation[bohr], rotation matrix) applied to B about its centre of mass."""
    out = [("ref", np.zeros(3), np.eye(3))]
    for k in range(3):
        for sgn in (1, -1):
            t = np.zeros(3); t[k] = sgn * H_T
            out.append((f"t{k}{'+' if sgn > 0 else '-'}", t, np.eye(3)))
    for k in range(3):
        for sgn in (1, -1):
            out.append((f"r{k}{'+' if sgn > 0 else '-'}", np.zeros(3), rotmat(k, sgn * H_R)))
    return out


def move_B(z, x, nA, t, Rm):
    """x in Angstrom; returns displaced copy."""
    xB = x[nA:] / BOHR
    m = np.array([MASS[int(a)] for a in z[nA:]])
    com = (m[:, None] * xB).sum(0) / m.sum()
    y = x.copy()
    y[nA:] = ((xB - com) @ Rm.T + com + t) * BOHR
    return y


def vnuc_of(mol, atoms):
    v = 0.0
    for i in atoms:
        with mol.with_rinv_at_nucleus(i):
            v = v - mol.atom_charge(i) * mol.intor("int1e_rinv")
    return v


def pieces(z, x, nA, fA, dmB0=None, scan=False):
    n = len(z)
    mAB = build(z, x)
    mA, mB = build(z[:nA], x[:nA]), build(z[nA:], x[nA:])
    fB = rhf(mB, dm0=dmB0)
    nao, a = mAB.nao, mA.nao
    S = mAB.intor("int1e_ovlp")
    T = mAB.intor("int1e_kin")
    VA, VB = vnuc_of(mAB, range(nA)), vnuc_of(mAB, range(nA, n))
    h = T + VA + VB
    oA, oB = mA.nelectron // 2, mB.nelectron // 2
    DA = np.zeros((nao, nao)); DA[:a, :a] = fA.make_rdm1()
    DB = np.zeros((nao, nao)); DB[a:, a:] = fB.make_rdm1()
    CA = np.zeros((nao, oA)); CA[:a] = fA.mo_coeff[:, :oA]
    CB = np.zeros((nao, oB)); CB[a:] = fB.mo_coeff[:, :oB]
    C = np.hstack([CA, CB])
    So = C.T @ S @ C
    DHL = 2 * C @ np.linalg.inv(So) @ C.T
    dD = DHL - DA - DB
    vj, vk = scf.hf.get_jk(mAB, np.array([DA, DB, dD]), hermi=1)
    RA, RB = mA.atom_coords(), mB.atom_coords()
    ZA, ZB = mA.atom_charges(), mB.atom_charges()
    Enn = float((ZA[:, None] * ZB[None] / np.linalg.norm(RA[:, None] - RB[None], axis=-1)).sum())
    Eelst = Enn + float(np.einsum("ij,ji", DA, VB) + np.einsum("ij,ji", DB, VA)) + float(np.einsum("ij,ji", DA, vj[1]))
    EX = float(-0.5 * np.einsum("ij,ji", DA, vk[1]))
    F0 = h + vj[0] + vj[1] - 0.5 * (vk[0] + vk[1])
    T1 = float(np.einsum("ij,ji", dD, F0))
    T2 = float(0.5 * np.einsum("ij,ji", dD, vj[2] - 0.5 * vk[2]))
    vjs, vks = vj.sum(0), vk.sum(0)
    EHL = float(np.einsum("ij,ji", h, DHL) + 0.5 * np.einsum("ij,ji", vjs - 0.5 * vks, DHL)) + mAB.energy_nuc()
    Eexch = EHL - fA.e_tot - fB.e_tot - Eelst
    # analytic density overlap: (mu nu | lam sig) 4-centre overlap, A-A | B-B block
    nsA = mA.nbas
    I4 = mAB.intor("int4c1e", shls_slice=(0, nsA, 0, nsA, nsA, mAB.nbas, nsA, mAB.nbas))
    dA, dB = fA.make_rdm1(), fB.make_rdm1()
    ncA = int((mA.atom_charges() > 1).sum()); ncB = int((mB.atom_charges() > 1).sum())  # 1s cores of C, O
    dAv = 2 * fA.mo_coeff[:, ncA:oA] @ fA.mo_coeff[:, ncA:oA].T
    dBv = 2 * fB.mo_coeff[:, ncB:oB] @ fB.mo_coeff[:, ncB:oB].T
    Srho = float(np.einsum("ij,ijkl,kl", dA, I4, dB))
    Srho_v = float(np.einsum("ij,ijkl,kl", dAv, I4, dBv))
    Sab = So[:oA, oA:]
    out = dict(Eexch=Eexch, Eelst=Eelst, EX=EX, T1=T1, T2=T2, Srho=Srho, Srho_v=Srho_v,
               S2=float((Sab**2).sum()), S2_v=float((Sab[ncA:, ncB:] ** 2).sum()))
    if scan:
        xs = []
        for w in OMEGAS:
            k = scf.hf.get_jk(mAB, DB, hermi=1, with_j=False, omega=float(w))[1]
            xs.append(0.5 * float(np.einsum("ij,ji", DA, k)))
        out["X_LR"] = np.array(xs)
    return out, fB


def one(name):
    d = np.load(DD / "cache" / name)
    z, x, nA = d["z"], d["x"], int(d["nA"])
    fA = rhf(build(z[:nA], x[:nA]))
    res = {}
    dm = None
    for tag, t, Rm in displacements():
        r, fB = pieces(z, move_B(z, x, nA, t, Rm), nA, fA, dmB0=dm if tag[0] != "r" else None, scan=(tag == "ref"))
        if tag == "ref":
            dm = fB.make_rdm1()
        for k, v in r.items():
            res[f"{tag}_{k}"] = v
    res["ref_check"] = np.array([res["ref_Eexch"] - (float(d["EHL"]) - float(d["EA"]) - float(d["EB"]) - float(d["Eelst"])), res["ref_Srho"] - float(d["Srho"])])
    return res


def main():
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    names = [r["name"] for r in json.load(open(DD / "records.json"))][part::nparts]
    t0 = time.time()
    for nm in names:
        f = CACHE / f"q_{nm}"
        if f.exists():
            continue
        r = one(nm)
        tmp = CACHE / f"q_{nm[:-4]}.tmp.npz"
        np.savez(tmp, **r)
        tmp.rename(f)
        print(nm, f"Eexch {r['ref_Eexch']*627.5095:9.3f} chk {r['ref_check'][0]:.1e} dSrho {r['ref_check'][1]/r['ref_Srho']:.1e} t {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > 440:
            break


if __name__ == "__main__":
    main()
