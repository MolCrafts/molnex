"""Step (v), compact orbital model. Each monomer's valence occupied orbitals are Boys-localized; every localized
orbital (LMO) is replaced by one compact function at its centroid P,
    phi_fit(r) = [ n - m.grad + 1/2 q:grad grad ] g_zeta(|r - P|)        (g_zeta ~ a 1s Slater orbital),
fitted to the LMO on the monomer grid (weight 1/rho_val on the band of fitdens.py; zeta by least squares).
Atom-centred variants (at_s, at_sp): the LMO is expanded on every atom that carries more than 0.12 of its Mulliken
population (one centre for lone pairs, two for bonds), one exponent per centre.
Then  <phi_a|phi_b> = L_a L_b O(R; zeta_a, zeta_b)  with the same kernel O as the density model, and
    S2_model = sum_{a in A, b in B} <phi_a|phi_b>^2     (invariant to the localization for exact orbitals).
Levels: s (n, zeta), sp, spd at the centroid; at_s, at_sp on atoms.  Output cache/o_<name>.npz: S2 model at the 13 rigid displacements, fit errors.
Run: python -IB orbfit.py <part> <nparts>
"""
import sys, time, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dimerdecomp")); sys.path.insert(0, str(HERE))
from pyscf import dft, lo
from common import build
import kern as K
from fitdens import E5, LO, HI, RCORE, NPTS, B0, unpack, design
from stageq import displacements
from evalmodels import moved, atom_sum

DD = HERE.parent / "dimerdecomp"
CACHE = HERE / "cache"
LEVELS = {"s": (0,), "sp": (0, 1), "spd": (0, 1, 2), "at_s": (0,), "at_sp": (0, 1)}
MASS = {1: 1.008, 6: 12.011, 8: 15.999}


def lmos(z, x, mo):
    mol = build(z, x)
    nocc = mol.nelectron // 2; nc = int((z > 1).sum())
    loc = lo.Boys(mol, mo[:, nc:nocc]); loc.verbose = 0
    C = loc.kernel()
    C = loc.kernel(C @ np.linalg.qr(np.random.default_rng(1).normal(size=(C.shape[1],) * 2) * 0.05 + np.eye(C.shape[1]))[0])  # perturb + relocalize
    g = dft.gen_grid.Grids(mol); g.level = 2; g.build()
    ao = dft.numint.eval_ao(mol, g.coords)
    phi = ao @ C
    cen = np.einsum("xij,ia,ja->ax", mol.intor("int1e_r"), C, C)
    SC = mol.intor("int1e_ovlp") @ C
    pop = np.array([(C[a0:a1] * SC[a0:a1]).sum(0) for a0, a1 in mol.aoslice_by_atom()[:, 2:]])  # (atom, lmo) Mulliken
    return mol.atom_coords(), g.coords, g.weights, phi, cen, pop


def fit_monomer(z, x, mo):
    R, pts, w, phi, cen, pop = lmos(z, x, mo)
    rho = 2 * (phi**2).sum(1)
    dh = np.linalg.norm(pts[:, None] - R[z > 1][None], axis=-1).min(1)
    idx = np.flatnonzero((rho > LO) & (rho < HI) & (dh > RCORE) & (w > 0))
    if len(idx) > NPTS:
        idx = np.sort(np.random.default_rng(0).choice(idx, NPTS, replace=False))
    p, sw = pts[idx], np.sqrt(w[idx] / rho[idx])
    out = {}
    for lev, ls in LEVELS.items():
        comps, coefs, err, ncen = [], [], 0.0, 0
        for a in range(phi.shape[1]):
            y = sw * phi[idx, a]
            if lev.startswith("at"):
                at = np.flatnonzero(pop[:, a] > 0.12)
                if len(at) == 0: at = np.array([pop[:, a].argmax()])
                centres = R[at]; starts = [np.log([B0[int(z[i])] / 2 for i in at]), np.log([B0[int(z[i])] / 3 for i in at])]
            else:
                centres = cen[a][None]; starts = [np.log([0.8]), np.log([1.4]), np.log([2.2])]

            def solve(lz):
                c1 = [(a, P, np.exp(t), ls) for P, t in zip(centres, lz)]
                A = design(c1, p) * sw[:, None]
                sc = np.linalg.norm(A, axis=0)
                c = np.linalg.solve((A / sc).T @ (A / sc) + 1e-9 * np.eye(A.shape[1]), (A / sc).T @ y) / sc
                return c1, c, A @ c - y

            best = min((least_squares(lambda t: solve(t)[2], s0, bounds=(np.log(0.35), np.log(6.0)), x_scale=0.3, max_nfev=30) for s0 in starts), key=lambda r: r.cost)
            c1, c, res = solve(best.x)
            comps += c1; coefs.append(c); err += (res**2).sum(); ncen += len(c1)
        m = unpack(comps, np.concatenate(coefs))
        for k, v in m.items():
            out[f"{lev}_{k}"] = v
        out[f"{lev}_err"] = float(np.sqrt(err / (sw[:, None] ** 2 * phi[idx] ** 2).sum()))  # sqrt( sum_a int (dphi_a)^2/rho / sum_a int phi_a^2/rho )
        out[f"{lev}_ncen"] = ncen
    return out


def s2(A, B):
    M = K.overlap(A, B)
    nA, nB = A["atom"].max() + 1, B["atom"].max() + 1
    return float((atom_sum(M, A["atom"], B["atom"], nA, nB) ** 2).sum())


def one(nm):
    d = np.load(DD / "cache" / nm)
    z, x, nA = d["z"], d["x"], int(d["nA"])
    fA, fB = fit_monomer(z[:nA], x[:nA], d["moA"]), fit_monomer(z[nA:], x[nA:], d["moB"])
    xb = x / 0.529177210903
    m = np.array([MASS[int(a)] for a in z[nA:]]); com = (m[:, None] * xb[nA:]).sum(0) / m.sum()
    res = {}
    for lev in LEVELS:
        A = {k: fA[f"{lev}_{k}"] for k in ("pos", "b", "N", "mu", "Q", "atom")}; B = {k: fB[f"{lev}_{k}"] for k in ("pos", "b", "N", "mu", "Q", "atom")}
        res[f"{lev}_S2"] = np.array([s2(A, moved(B, com, t, Rm)) for _, t, Rm in displacements()])
        res[f"{lev}_err"] = np.array([fA[f"{lev}_err"], fB[f"{lev}_err"]])
        res[f"{lev}_zeta"] = np.concatenate([A["b"], B["b"]])
        res[f"{lev}_ncen"] = np.array([fA[f"{lev}_ncen"], fB[f"{lev}_ncen"]])
    return res


def main():
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    names = [r["name"] for r in json.load(open(DD / "records.json"))][part::nparts]
    t0 = time.time()
    for nm in names:
        f = CACHE / f"o_{nm}"
        if f.exists():
            continue
        r = one(nm)
        tmp = CACHE / f"o_{nm[:-4]}.tmp.npz"
        np.savez(tmp, **r); tmp.rename(f)
        print(nm, " ".join(f"{l}:{r[l+'_err'].round(3)} S2 {r[l+'_S2'][0]:.3e}" for l in LEVELS), f"t {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > 440:
            break


if __name__ == "__main__":
    main()
