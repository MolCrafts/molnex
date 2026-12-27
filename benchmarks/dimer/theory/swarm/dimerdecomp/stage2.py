"""Stage 2: monomer-only model ingredients per cached dimer -> cache/m_{same name}.npz.

Hirshfeld multipoles of both monomers, point-multipole electrostatic energy for l<=0..6, second-order
induction from distributed (charge-flow + dipole) and molecular polarizabilities, with the inducing potential
taken (a) from the exact frozen density of the partner and (b) from its point multipoles (l<=2).

Run: python -IB stage2.py <part> <nparts>
"""
import sys, time, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import *
from monomer import *

FD = 0.01


def site_fields(potential, R):
    """(V, dV/dx, dV/dy, dV/dz) of a potential function at each row of R, by central differences."""
    pts = [R] + [R + s * FD * np.eye(3)[a] for a in range(3) for s in (1, -1)]
    v = potential(np.concatenate(pts)).reshape(7, len(R))
    return np.stack([v[0], (v[1] - v[2]) / (2 * FD), (v[3] - v[4]) / (2 * FD), (v[5] - v[6]) / (2 * FD)], 1)


def one(d):
    z, x, nA = d["z"], d["x"], int(d["nA"])
    mA, mB = build(z[:nA], x[:nA]), build(z[nA:], x[nA:])
    out = {}
    mp = {}
    for tag, mol in (("A", mA), ("B", mB)):
        mp[tag] = analyse(mol, d["mo" + tag], d["eps" + tag])
        for k, v in mp[tag].items():
            out[f"{k}_{tag}"] = v
    out["Emult"] = np.array([mult_energy(mp["A"], mp["B"], L) for L in range(LMAX + 1)])
    for tag, oth, mol, molo in (("A", "B", mA, mB), ("B", "A", mB, mA)):
        nocc = molo.nelectron // 2
        Do = 2 * d["mo" + oth][:, :nocc] @ d["mo" + oth][:, :nocc].T
        n = mol.natm
        Rm = mp[tag]["R"]
        cen = (mp[tag]["Z"][:, None] * Rm).sum(0, keepdims=True) / mp[tag]["Z"].sum()
        srcs = {"ex": lambda p: exact_potential(molo, Do, p), "m2": lambda p: mult_potential(mp[oth], p, 2),
                "m0": lambda p: mult_potential(mp[oth], p, 0)}
        al = mp[tag]["alpha"]
        for s, pot in srcs.items():
            v = site_fields(pot, Rm)
            out[f"ind_dist_{s}_{tag}"] = -0.5 * v.ravel() @ al @ v.ravel()
            # dipole-only local part (no charge flow between atoms)
            al4 = al.reshape(n, 4, n, 4)
            g = v[:, 1:]
            out[f"ind_dip_{s}_{tag}"] = -0.5 * np.einsum("ia,iajb,jb", g, al4[:, 1:, :, 1:], g)
            gc = site_fields(pot, cen)[0, 1:]
            out[f"ind_mol_{s}_{tag}"] = -0.5 * gc @ mp[tag]["alpha_mol"] @ gc
    return out


def main():
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    files = sorted(glob.glob(str(CACHE / "s[15]_*.npz")))[part::nparts]
    t0 = time.time()
    for f in files:
        g = Path(f).with_name("m_" + Path(f).name)
        if g.exists():
            continue
        d = np.load(f)
        r = one(d)
        tmp = g.with_suffix(".tmp.npz"); np.savez(tmp, **r); tmp.rename(g)
        print(Path(f).name, "Eelst %.3f" % (d["Eelst"] * KCAL), "mult", (r["Emult"] * KCAL).round(3),
              "ind2 exact %.3f dist %.3f mol %.3f" % ((d["ind2_A"] + d["ind2_B"]) * KCAL, (r["ind_dist_ex_A"] + r["ind_dist_ex_B"]) * KCAL,
                                                       (r["ind_mol_ex_A"] + r["ind_mol_ex_B"]) * KCAL), "t %.0f" % (time.time() - t0), flush=True)
        if time.time() - t0 > 480:
            break


if __name__ == "__main__":
    main()
