"""Fit compact atomic Slater models to the RHF/6-31G* valence density of each monomer (its geometry in the dimer).

Objective (monomer only): sum_g w_g (rho_fit/rho - 1)^2 over grid points with 3e-5 < rho_val < 0.2 e/bohr^3 and
further than 0.8 bohr from C and O nuclei: uniform relative error over the density range that a partner molecule
samples. Linear coefficients (N, mu, Q) by least squares at every step (variable projection); exponents and
off-centre positions by trust-region least squares. Variant 'q' (models in QMODELS): the same with sum N = number of valence electrons.
Points: a fixed random subset of NPTS grid points in the band; at most NFEV trust-region steps.

Models (parameters per atom):
  iso1   one s cloud (N, b)                                         2
  iso2   two s clouds                                               4
  sp     s + dipolar cloud, one exponent                            5
  spd    s + dipolar + quadrupolar (traceless), one exponent       10
  spd3   s, p, d with separate exponents                           12
  iso2spd  spd + a second s cloud                                  12
  oc1    s at the nucleus + one floating s cloud (N, b, position)   7
  oc2    s at the nucleus + two floating s clouds                  12
Output: cache/f_<name>.npz.   Run: python -IB fitdens.py <part> <nparts>
"""
import sys, time, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dimerdecomp")); sys.path.insert(0, str(HERE))
from pyscf import dft
from common import build
import kern as K

DD = HERE.parent / "dimerdecomp"
CACHE = HERE / "cache"
B0 = {1: 2.8, 6: 1.9, 8: 2.6}
E5 = np.array([[[0, 1, 0], [1, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 0]], [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
               [[1, 0, 0], [0, -1, 0], [0, 0, 0]], [[-1, 0, 0], [0, -1, 0], [0, 0, 2]]], float)
MODELS = ["iso1", "iso2", "sp", "spd", "spd3", "iso2spd", "oc1", "oc2"]
QMODELS = ["iso1", "sp", "spd", "iso2spd", "oc1"]  # also fitted with the charge constraint (variant q)
BANDS = [(1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1)]
LO, HI, RCORE = 3e-5, 0.2, 0.8
NPTS, NFEV = 5000, 20


def monomer_density(z, x, mo, level=2):
    mol = build(z, x)
    nocc = mol.nelectron // 2
    nc = int((z > 1).sum())
    g = dft.gen_grid.Grids(mol); g.level = level; g.build()
    ao = dft.numint.eval_ao(mol, g.coords)
    psi = ao @ mo[:, nc:nocc]
    return mol.atom_coords(), g.coords, g.weights, 2 * (psi**2).sum(1)


def layout(model, z, R, th):
    """nonlinear vector -> list of components (atom, pos, b, lset) ; lset subset of (0,1,2)."""
    n = len(z)
    c = []
    if model in ("iso1", "sp", "spd"):
        ls = {"iso1": (0,), "sp": (0, 1), "spd": (0, 1, 2)}[model]
        for i in range(n):
            c.append((i, R[i], np.exp(th[i]), ls))
    elif model == "iso2":
        for i in range(n):
            c.append((i, R[i], np.exp(th[2 * i]), (0,))); c.append((i, R[i], np.exp(th[2 * i + 1]), (0,)))
    elif model == "spd3":
        for i in range(n):
            for l in range(3):
                c.append((i, R[i], np.exp(th[3 * i + l]), (l,)))
    elif model == "iso2spd":
        for i in range(n):
            c.append((i, R[i], np.exp(th[2 * i]), (0, 1, 2))); c.append((i, R[i], np.exp(th[2 * i + 1]), (0,)))
    elif model in ("oc1", "oc2"):
        k = 1 if model == "oc1" else 2
        m = 1 + 4 * k
        for i in range(n):
            t = th[m * i: m * (i + 1)]
            c.append((i, R[i], np.exp(t[0]), (0,)))
            for q in range(k):
                c.append((i, R[i] + t[2 + 4 * q: 5 + 4 * q], np.exp(t[1 + 4 * q]), (0,)))
    return c


def theta0(model, z, R, hint=None):
    n = len(z)
    lb0 = np.log([B0[int(a)] for a in z])
    lo_b, hi_b = np.log(0.9), np.log(9.0)
    if model in ("iso1", "sp", "spd"):
        th = lb0.copy(); lo = np.full(n, lo_b); hi = np.full(n, hi_b)
    elif model in ("iso2", "iso2spd"):
        th = np.stack([lb0 + np.log(0.85), lb0 + np.log(1.7)], 1).ravel(); lo = np.full(2 * n, lo_b); hi = np.full(2 * n, hi_b)
    elif model == "spd3":
        th = np.repeat(lb0, 3); lo = np.full(3 * n, lo_b); hi = np.full(3 * n, hi_b)
    else:
        k = 1 if model == "oc1" else 2
        m = 1 + 4 * k
        th = np.zeros(m * n); lo = np.zeros(m * n); hi = np.zeros(m * n)
        for i in range(n):
            d = hint[i] if hint is not None else np.zeros(3)
            nd = np.linalg.norm(d)
            u = d / nd if nd > 1e-8 else np.array([0, 0, 1.0])
            # perpendicular direction: away from the other atoms' mean in the plane normal to u
            v = np.cross(u, R[i] - R.mean(0) + np.array([0.31, 0.17, 0.05])); v /= np.linalg.norm(v)
            th[m * i] = lb0[i]; lo[m * i] = lo_b; hi[m * i] = hi_b
            for q in range(k):
                off = 0.5 * u if k == 1 else 0.4 * u + (0.4 if q == 0 else -0.4) * v
                th[m * i + 1 + 4 * q] = lb0[i]; lo[m * i + 1 + 4 * q] = lo_b; hi[m * i + 1 + 4 * q] = hi_b
                th[m * i + 2 + 4 * q: m * i + 5 + 4 * q] = off
                lo[m * i + 2 + 4 * q: m * i + 5 + 4 * q] = -1.6; hi[m * i + 2 + 4 * q: m * i + 5 + 4 * q] = 1.6
    return th, lo, hi


def design(comps, pts):
    cols = []
    for (_, P, b, ls) in comps:
        s, p, d = K.basis(P, b, pts)
        if 0 in ls: cols.append(s[:, None])
        if 1 in ls: cols.append(p)
        if 2 in ls: cols.append(2 * np.einsum("gkl,mkl->gm", d, E5))  # Q = sum_m c_m E_m ; d already holds 1/2
    return np.hstack(cols)


def unpack(comps, coef):
    n = len(comps)
    out = dict(pos=np.array([c[1] for c in comps]), b=np.array([c[2] for c in comps]), atom=np.array([c[0] for c in comps]),
               N=np.zeros(n), mu=np.zeros((n, 3)), Q=np.zeros((n, 3, 3)))
    k = 0
    for i, (_, _, _, ls) in enumerate(comps):
        if 0 in ls: out["N"][i] = coef[k]; k += 1
        if 1 in ls: out["mu"][i] = coef[k:k + 3]; k += 3
        if 2 in ls: out["Q"][i] = 2 * np.einsum("m,mkl->kl", coef[k:k + 5], E5); k += 5
    return out


def scol(comps):
    v = []
    for (_, _, _, ls) in comps:
        if 0 in ls: v.append(1.0)
        if 1 in ls: v += [0.0] * 3
        if 2 in ls: v += [0.0] * 5
    return np.array(v)


def fit(model, z, R, pts, sw, rho, nval=None, hint=None, th_init=None):
    th, lo, hi = theta0(model, z, R, hint)
    if th_init is not None:
        th = np.clip(th_init, lo + 1e-6, hi - 1e-6)
    y = sw * 1.0  # target rho_fit/rho = 1, weighted

    def solve(t):
        comps = layout(model, z, R, t)
        A = design(comps, pts) * (sw / rho)[:, None]
        if nval is not None:
            A = np.vstack([A, 1e3 * np.sqrt((sw**2).sum()) * scol(comps) / nval]); yy = np.append(y, 1e3 * np.sqrt((sw**2).sum()))
        else:
            yy = y
        sc = np.linalg.norm(A, axis=0)
        An = A / sc
        M = An.T @ An
        c = np.linalg.solve(M + 1e-9 * np.eye(len(M)), An.T @ yy)  # ridge 1e-9 on unit-norm columns
        return comps, c / sc, An @ c - yy

    r = least_squares(lambda t: solve(t)[2], th, bounds=(lo, hi), x_scale=0.3, max_nfev=NFEV, xtol=1e-4, ftol=1e-7)
    comps, c, res = solve(r.x)
    return unpack(comps, c), r.x, float(np.sqrt((res[: len(y)] ** 2).sum() / (sw**2).sum()))


def fit_monomer(z, x, mo):
    R, pts, w, rho = monomer_density(z, x, mo)
    heavy = R[z > 1]
    dh = np.linalg.norm(pts[:, None] - heavy[None], axis=-1).min(1)
    sel = (rho > LO) & (rho < HI) & (dh > RCORE) & (w > 0)
    idx = np.flatnonzero(sel)
    if len(idx) > NPTS:
        idx = np.sort(np.random.default_rng(0).choice(idx, NPTS, replace=False))
    p, ww, rr = pts[idx], w[idx], rho[idx]
    sw = np.sqrt(ww)
    nval = float(sum({1: 1, 6: 4, 8: 6}[int(a)] for a in z))
    out = {}
    for var, nv in (("", None), ("q", nval)):
        hint = None; keep = {}
        for model in (MODELS if nv is None else QMODELS):
            th_init = None
            if model == "spd" and "sp" in keep: th_init = keep["sp"]
            if model == "oc2":  # start from the converged oc1 solution plus a mirrored second cloud
                t1 = keep["oc1"].reshape(len(z), 5)
                th_init = np.concatenate([t1, t1[:, 1:2], -t1[:, 2:5]], 1).ravel()
            c, th, rel = fit(model, z, R, p, sw, rr, nv, hint, th_init)
            keep[model] = th
            if model == "sp":
                hint = c["mu"].copy()
            rf = K.density(c, p)
            bands = [float(np.sqrt((ww[m] * (rf[m] / rr[m] - 1) ** 2).sum() / ww[m].sum())) for m in [(rr > a) & (rr < b) for a, b in BANDS]]
            key = f"{model}{var}"
            for k, v in c.items():
                out[f"{key}_{k}"] = v
            out[f"{key}_stat"] = np.array([rel] + bands + [c["N"].sum(), (rf < 0).mean()])
    out["nval"] = nval
    return out


def main():
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    names = [r["name"] for r in json.load(open(DD / "records.json"))][part::nparts]
    t0 = time.time()
    for nm in names:
        f = CACHE / f"f_{nm}"
        if f.exists():
            continue
        d = np.load(DD / "cache" / nm)
        z, x, nA = d["z"], d["x"], int(d["nA"])
        res = {}
        for tag, zz, xx, mo in (("A", z[:nA], x[:nA], d["moA"]), ("B", z[nA:], x[nA:], d["moB"])):
            for k, v in fit_monomer(zz, xx, mo).items():
                res[f"{tag}_{k}"] = v
        tmp = CACHE / f"f_{nm[:-4]}.tmp.npz"
        np.savez(tmp, **res); tmp.rename(f)
        print(nm, " ".join(f"{m}:{res['A_'+m+'_stat'][0]:.3f}/{res['B_'+m+'_stat'][0]:.3f}" for m in MODELS), f"t {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > 400:
            break


if __name__ == "__main__":
    main()
