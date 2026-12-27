"""Penetration shapes fitted to MONOMER near-field potentials only.

Model atom = Hirshfeld point multipoles (l<=Lm) + N_i * (delta(r) - g_i(r)), g_i a unit spherical shape whose
width depends only on the chemical role: Slater g = a^3 exp(-a r)/8pi, or the compact 'Sonine bump'
g = c (1 - r^2/R^2)^3 of swarm/seam. The second term has no multipole moments (electrostatically invisible
outside its support), so the far field is untouched.

Step 1 (dataset): independent monomer conformers from the TRAIN split (not the analysed dimers): exact RHF
potential and Hirshfeld multipole potential on near-field points.
Step 2 (fit): widths (and optionally N) per role by least squares on the potential residual.

Run: python -IB shapes.py data ; python -IB shapes.py fit
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import least_squares
from common import *

ZVAL = {1: 1.0, 6: 4.0, 8: 6.0}
ROLES = ["C(H2CO)", "O(H2CO)", "H(H2CO)", "C(MeOH)", "O(MeOH)", "H(methyl)", "H(hydroxyl)"]
BUMP_N = 3


# ---------- unit shapes: chi(r) = 1/r - u(r) (potential of delta - g), W(s) = int_0^s t u(t) dt ----------
def slater_chi(r, a):
    return np.exp(-a * r) * (1 / r + a / 2)


def slater_g(r, a):
    return a**3 * np.exp(-a * r) / (8 * np.pi)


def slater_W(s, a):
    return s + np.exp(-a * s) * (1.5 / a + s / 2) - 1.5 / a


_BP = np.array([315, 0, -420, 0, 378, 0, -180, 0, 35]) / 128.0  # bump N=3 potential inside, in x=r/R, times R


def bump_u(r, R):
    x = np.minimum(r / R, 1.0)
    return np.where(r < R, np.polynomial.polynomial.polyval(x, _BP) / R, 1 / np.maximum(r, 1e-300))


def bump_chi(r, R):
    return 1 / r - bump_u(r, R)


def bump_g(r, R):
    c = 315.0 / (64 * np.pi * R**3)  # (2N+3)!!/(2^(N+2) N! pi R^3), N=3
    return np.where(r < R, c * (1 - (r / R) ** 2) ** 3, 0.0)


_BW = np.polynomial.polynomial.polyint(np.concatenate([[0.0], _BP]))  # int x*u


def bump_W(s, R):
    x = np.minimum(s / R, 1.0)
    return R * np.polynomial.polynomial.polyval(x, _BW) + np.maximum(s - R, 0.0)


KIND = {"slater": (slater_chi, slater_g, slater_W), "bump": (bump_chi, bump_g, bump_W)}
_GL = np.polynomial.legendre.leggauss(60)


def overlap_coulomb(kind, pi, pj, R):
    """S_ij(R): Coulomb energy of two unit shapes at distance R (scalar R), by quadrature."""
    chi, g, W = KIND[kind]
    rmax = pi if kind == "bump" else 45.0 / pi
    brk = sorted({0.0, rmax} | {b for b in (R, abs(R - pj), R + pj) if 0 < b < rmax} if kind == "bump" else {0.0, min(R, rmax), rmax})
    tot = 0.0
    for a, b in zip(brk[:-1], brk[1:]):
        if b - a < 1e-14:
            continue
        r = 0.5 * (b - a) * _GL[0] + 0.5 * (a + b)
        tot += (0.5 * (b - a) * _GL[1] * r * g(r, pi) * (W(R + r, pj) - W(np.abs(R - r), pj))).sum()
    return 2 * np.pi / R * tot


def pair_pen(kind, pi, pj, R):
    """X_ij(R) = energy of (delta-g_i) with (delta-g_j)."""
    chi = KIND[kind][0]
    return 1 / R - (1 / R - chi(R, pi)) - (1 / R - chi(R, pj)) + overlap_coulomb(kind, pi, pj, R)


def chi_d(kind, p, r, h=1e-4):
    chi = KIND[kind][0]
    f0, fp, fm = chi(r, p), chi(r + h, p), chi(r - h, p)
    return f0, (fp - fm) / (2 * h), (fp + fm - 2 * f0) / h**2


def pen_energy(kind, params, A, B, quad=True):
    """Penetration energy of the model for one dimer. A, B: dicts with R, q, mu, theta, N (arrays), par (per atom)."""
    e = 0.0
    for i in range(len(A["R"])):
        for j in range(len(B["R"])):
            v = B["R"][j] - A["R"][i]
            R = np.linalg.norm(v); n = v / R
            for X, Y, s, pX in ((A, B, 1.0, A["par"][i]), (B, A, -1.0, B["par"][j])):
                ix, iy = (i, j) if s > 0 else (j, i)
                f, f1, f2 = chi_d(kind, pX, R)
                nn = s * n  # from the shape centre to the multipole site
                t = Y["q"][iy] * f + f1 * (Y["mu"][iy] @ nn)
                if quad:
                    t += (f2 - f1 / R) * (nn @ Y["theta"][iy] @ nn) / 3
                e += X["N"][ix] * t
            e += A["N"][i] * B["N"][j] * pair_pen(kind, A["par"][i], B["par"][j], R)
    return e


# ---------- dataset ----------
def dataset():
    from monomer import analyse, exact_potential, mult_potential
    rng = np.random.default_rng(7)
    recs = []
    for system in (1, 5):
        d = np.load(ROOT / f"train-{system}.npz")
        nA = NA[system]
        for k in np.arange(len(d["x"]))[101::409][:10]:
            for lo, hi in ((0, nA), (nA, len(d["z"]))):
                z, x = d["z"][lo:hi], d["x"][k, lo:hi]
                mol = build(z, x)
                mf = rhf(mol)
                mp = analyse(mol, mf.mo_coeff, mf.mo_energy, polar=False)
                R = mp["R"]
                lo_b, hi_b = R.min(0) - 3.2 / BOHR, R.max(0) + 3.2 / BOHR
                p = lo_b + rng.random((60000, 3)) * (hi_b - lo_b)
                dist = np.linalg.norm(p[:, None] - R[None], axis=-1) * BOHR
                cut = np.where(z == 1, 0.8, 1.1)
                keep = (dist >= cut[None]).all(1) & (dist.min(1) <= 3.0)
                p = p[keep][:2500]
                ex = exact_potential(mol, mf.make_rdm1(), p)
                recs.append(dict(system=system, row=int(k), strong=bool(d["strong"][k]), z=z, R=R, q=mp["q"], pts=p, ex=ex,
                                 m2=mult_potential(mp, p, 2), m4=mult_potential(mp, p, 4), m0=mult_potential(mp, p, 0)))
                print(system, int(k), lo, len(p), flush=True)
    np.save(HERE / "shapes_data.npy", np.array(recs, dtype=object), allow_pickle=True)


def model_chi(kind, rec, par_role, N_role=None):
    roles = ROLE[len(rec["z"])]
    out = np.zeros(len(rec["pts"]))
    for i, role in enumerate(roles):
        r = np.linalg.norm(rec["pts"] - rec["R"][i], axis=-1)
        N = ZVAL[int(rec["z"][i])] - rec["q"][i] if N_role is None else N_role[role]
        out += N * KIND[kind][0](r, par_role[role])
    return out


def fit():
    recs = list(np.load(HERE / "shapes_data.npy", allow_pickle=True))
    tr, te = recs[0::2], recs[1::2]
    res = {"note": "units: bohr (Slater exponent a in 1/bohr, bump radius R in bohr); potentials in kcal/mol per e"}
    for Lm in (2, 4):
        tgt = lambda r: r["ex"] - r[f"m{Lm}"]
        for kind, x0, fitN in (("slater", 2.0, False), ("slater", 2.0, True), ("bump", 4.0, False)):
            def unpack(x):
                par = {ro: abs(x[k]) for k, ro in enumerate(ROLES)}
                Nr = {ro: abs(x[7 + k]) for k, ro in enumerate(ROLES)} if fitN else None
                return par, Nr
            def resid(x, rs=tr):
                par, Nr = unpack(x)
                return np.concatenate([model_chi(kind, r, par, Nr) - tgt(r) for r in rs])
            start = [x0] * 7 + ([1.0, 1.0, 0.5, 1.0, 1.0, 0.5, 0.5] if fitN else [])
            sol = least_squares(resid, start)
            par, Nr = unpack(sol.x)
            def stats(rs):
                out = {}
                dm = np.concatenate([np.linalg.norm(r["pts"][:, None] - r["R"][None], axis=-1).min(1) * BOHR for r in rs])
                t = np.concatenate([tgt(r) for r in rs]) * KCAL
                e = resid(sol.x, rs) * KCAL
                for a, b in ((0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.5), (2.5, 3.0)):
                    m = (dm >= a) & (dm < b)
                    out[f"{a}-{b}"] = [round(float(np.sqrt((t[m] ** 2).mean())), 3), round(float(np.sqrt((e[m] ** 2).mean())), 3), int(m.sum())]
                return out
            name = f"{kind}{'_N' if fitN else ''}_L{Lm}"
            res[name] = dict(kind=kind, Lm=Lm, par={k: round(v, 4) for k, v in par.items()}, N=None if Nr is None else {k: round(v, 4) for k, v in Nr.items()},
                             rms_before_after_train=stats(tr), rms_before_after_test=stats(te))
            print(name, res[name]["par"], res[name]["N"])
            print("   test: shell A -> [rms chi before, after, n]", res[name]["rms_before_after_test"], flush=True)
    (HERE / "shapes.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"data": dataset, "fit": fit}[sys.argv[1]]()
