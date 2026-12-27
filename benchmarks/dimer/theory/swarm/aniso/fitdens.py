"""Fit compact atomic Slater models to the RHF/6-31G* valence density of each monomer (its geometry in the dimer).
Version 2 (version 1, fitted on the tail band only and unconstrained inside, is kept in v1/ -- see report).

Objective (monomer only):  sum_g w_g W_g (rho_fit/rho - 1)^2,  W = 1 on the "band" (3e-5 < rho_val < 0.2 e/bohr^3,
further than 0.8 bohr from C and O: the density a partner molecule samples) and W = EPS = 0.03 on the rest
(rho > 1e-6): relative error everywhere, but the region that is not sampled only acts as a weak regulariser so
that the fit cannot go wild there. Points: NB grid points drawn uniformly from the band and NX points drawn from
the rest with probability proportional to their quadrature weight (importance sampling, reweighted).
Linear coefficients (N, mu, Q) by least squares at every step (variable projection); exponents and off-centre
positions by trust-region least squares (at most NFEV steps).
Constrained variant (key suffix q): sum N = number of valence electrons, and (all models except iso1, iso2) the
dipole of the fitted valence density equals the exact one. Unconstrained variant: no suffix.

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
FREE = list(MODELS)  # all models are also fitted without constraints
BANDS = [(1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1)]
LO, HI, RCORE = 3e-5, 0.2, 0.8
NB, NX, NFEV = 3200, 1600, 20
RHOC, LOW, EPS = 0.1, 1e-6, 0.03
NPTS = NB


def monomer_density(z, x, mo, level=2):
    mol = build(z, x)
    nocc = mol.nelectron // 2
    nc = int((z > 1).sum())
    g = dft.gen_grid.Grids(mol); g.level = level; g.build()
    ao = dft.numint.eval_ao(mol, g.coords)
    psi = ao @ mo[:, nc:nocc]
    return mol.atom_coords(), g.coords, g.weights, 2 * (psi**2).sum(1)


def Wfun(rho):
    return 1 / rho**2


def sample(rho, w, dh):
    """indices and effective quadrature weights of the fit points; first the band points, then the rest."""
    rng = np.random.default_rng(0)
    band = (rho > LO) & (rho < HI) & (dh > RCORE) & (w > 0)
    rest = (rho > LOW) & (w > 0) & ~band
    ib = np.flatnonzero(band)
    wb = w[ib]
    if len(ib) > NB:
        ib = np.sort(rng.choice(ib, NB, replace=False)); wb = w[ib] * band.sum() / NB
    ir = np.flatnonzero(rest)
    c = w[ir]
    p = c / c.sum()
    pick = rng.choice(len(ir), NX, replace=True, p=p)
    return np.concatenate([ib, ir[pick]]), np.concatenate([wb, EPS * w[ir[pick]] / (NX * p[pick])]), len(ib)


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


def cons(comps, dip):
    """rows: total electrons, and (if dip) the three components of the electron dipole sum_c N_c P_c + mu_c."""
    rows = []
    for (_, Pc, _, ls) in comps:
        if 0 in ls: rows.append(np.concatenate([[1.0], Pc]))
        if 1 in ls: rows += [np.concatenate([[0.0], e]) for e in np.eye(3)]
        if 2 in ls: rows += [np.zeros(4)] * 5
    C = np.array(rows).T
    return C if dip else C[:1]


def fit(model, z, R, pts, sw, rho, target=None, hint=None, th_init=None):
    """sw: sqrt(effective weight * W(rho)); target: None or (nval, Dx, Dy, Dz)."""
    th, lo, hi = theta0(model, z, R, hint)
    if th_init is not None:
        th = np.clip(th_init, lo + 1e-6, hi - 1e-6)
    y = sw * rho
    dip = model not in ("iso1", "iso2")
    big = 1e3 * np.sqrt((y**2).sum())

    def solve(t):
        comps = layout(model, z, R, t)
        A = design(comps, pts) * sw[:, None]
        if target is not None:
            C = cons(comps, dip)
            A = np.vstack([A, big * C / target[0]]); yy = np.append(y, big * target[: len(C)] / target[0])
        else:
            yy = y
        sc = np.linalg.norm(A, axis=0)
        An = A / sc
        M = An.T @ An
        c = np.linalg.solve(M + 1e-9 * np.eye(len(M)), An.T @ yy)  # ridge 1e-9 on unit-norm columns
        return comps, c / sc, An @ c - yy

    r = least_squares(lambda t: solve(t)[2], th, bounds=(lo, hi), x_scale=0.3, max_nfev=NFEV, xtol=1e-4, ftol=1e-7)
    comps, c, res = solve(r.x)
    return unpack(comps, c), r.x, float(np.sqrt((res[: len(y)] ** 2).sum() / (y**2).sum()))


def fit_monomer(z, x, mo):
    R, pts, w, rho = monomer_density(z, x, mo)
    heavy = R[z > 1]
    dh = np.linalg.norm(pts[:, None] - heavy[None], axis=-1).min(1)
    idx, weff, nb = sample(rho, w, dh)
    p, rr = pts[idx], rho[idx]
    sw = np.sqrt(weff * Wfun(rr))
    nval = float(sum({1: 1, 6: 4, 8: 6}[int(a)] for a in z))
    target = np.concatenate([[nval], (w * rho) @ pts])
    out = {}
    for var, tg, models in (("q", target, MODELS), ("", None, MODELS)):
        hint = None; keep = {}
        for model in models:
            th_init = None
            if model == "spd" and "sp" in keep: th_init = keep["sp"]
            if model == "oc2":  # start from the converged oc1 solution plus a mirrored second cloud
                t1 = keep["oc1"].reshape(len(z), 5)
                th_init = np.concatenate([t1, t1[:, 1:2], -t1[:, 2:5]], 1).ravel()
            c, th, rel = fit(model, z, R, p, sw, rr, tg, hint, th_init)
            keep[model] = th
            if model == "sp":
                hint = c["mu"].copy()
            rf = K.density(c, p)
            pb, wb, rb, fb = p[:nb], weff[:nb], rr[:nb], rf[:nb]
            bands = [float(np.sqrt((wb[m] * (fb[m] / rb[m] - 1) ** 2).sum() / wb[m].sum())) for m in [(rb > a) & (rb < b) for a, b in BANDS]]
            allband = float(np.sqrt((wb * (fb / rb - 1) ** 2).sum() / wb.sum()))
            inner = np.arange(len(rr)) >= nb
            inner &= rr > RHOC
            rin = float(np.sqrt((weff[inner] * (rf[inner] - rr[inner]) ** 2).sum() / (weff[inner] * rr[inner] ** 2).sum()))
            dipfit = (c["N"][:, None] * c["pos"] + c["mu"]).sum(0)
            key = f"{model}{var}"
            for k, v in c.items():
                out[f"{key}_{k}"] = v
            # stat: objective rel, band errors (3), electrons, negative fraction, whole-band rel err, inner (rho>RHOC) L2 rel err, dipole error (e bohr)
            out[f"{key}_stat"] = np.array([allband] + bands + [c["N"].sum(), (rf < 0).mean(), rel, rin, np.linalg.norm(dipfit - target[1:])])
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
        print(nm, " ".join(f"{m}:{res['A_'+m+'q_stat'][0]:.3f}/{res['B_'+m+'q_stat'][0]:.3f}" for m in MODELS), f"t {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > 400:
            break


if __name__ == "__main__":
    main()
