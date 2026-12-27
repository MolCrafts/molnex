"""Test 1: polarizability vs chain length. Linear response of the gated-hop functional (= overlap-gated bond
capacities) + Slater induced dipoles, against RHF/6-31G* finite field. Fit on short chains, predict long ones.
Also global charge equilibration (QEq) with the same Coulomb matrix."""
import sys, glob, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
from kernels import T
from ogh import coulomb_matrix
BOHR = 0.529177210903
BEXP = {"H": 2.941, "C": 1.921}
RCUT = float(os.environ.get("RCUT", 5.5))  # bohr: every pair inside gets a flow variable, capacity ~ overlap

def load(kind):
    out = {}
    for f in glob.glob(f"chains/{kind}_*_6-31gs.npz"):
        d = np.load(f); n = int(f.split("_")[1]); out[n] = (list(d["sym"]), d["xyz"] / BOHR, d["alpha"])
    return dict(sorted(out.items()))

def setup(sym, X):
    b = np.array([BEXP[s] for s in sym]); N = len(X); edges = []
    for i in range(N):
        for j in range(i + 1, N):
            R = np.linalg.norm(X[i] - X[j])
            if R < RCUT: edges.append((i, j, T(R, b[i], b[j])[3], "".join(sorted(sym[i] + sym[j]))))
    return b, edges

OREF = {"CC": T(1.53 / BOHR, 1.921, 1.921)[3], "CH": T(1.09 / BOHR, 1.921, 2.941)[3], "HH": T(1.78 / BOHR, 2.941, 2.941)[3]}

def alpha(sym, X, par, mode="gh", gamma=0.5):
    cCC, cCH, aC, aH, kc = par
    b, edges = setup(sym, X); N = len(X); c = kc * b
    K = coulomb_matrix(X, b, c)
    ne = len(edges); M = np.zeros((4 * N, ne + 3 * N)); a = np.zeros(ne + 3 * N)
    for e, (i, j, O, ty) in enumerate(edges):
        M[i, e] = -1; M[j, e] = 1
        cref = {"CC": cCC, "CH": cCH, "HH": cCH}[ty]
        a[e] = 1e7 if mode == "qeq" else cref * (O / OREF[ty]) ** (2 * gamma)
    M[N:, ne:] = np.eye(3 * N)
    a[ne:] = np.repeat([aC if s == "C" else aH for s in sym], 3)
    keep = a > 1e-12
    H = np.diag(1 / a[keep]) + M[:, keep].T @ K @ M[:, keep]
    P = np.zeros((4 * N, 3)); P[:N] = -X; P[N:] = np.tile(np.eye(3), (N, 1))
    B = M[:, keep].T @ P
    return B.T @ np.linalg.solve(H, B)

def fit(data, ntrain, p0, mode="gh"):
    def res(lp):
        par = np.exp(lp); r = []
        for n in ntrain:
            s, X, al = data[n]; r += list(np.diag(alpha(s, X, par, mode)) / np.diag(al) - 1)
        return np.array(r)
    return np.exp(least_squares(res, np.log(p0), x_scale=1.0).x)

def table(data, par, mode="gh", flow_only=False):
    rows = []
    for n, (s, X, al) in data.items():
        p = par.copy()
        if flow_only: p[2] = p[3] = 0
        rows.append((n, *np.diag(al), *np.diag(alpha(s, X, p, mode))))
    return np.array(rows)

def expo(n, a, lo): 
    m = n >= lo; return np.polyfit(np.log(n[m]), np.log(a[m]), 1)[0]

if __name__ == "__main__":
    for kind, ntrain in (("alk", [1, 2, 3, 4]), ("pol", [2, 4, 6])):
        data = load(kind)
        par = fit(data, ntrain, [1.0, 1.0, 4.0, 1.0, 0.8])
        print(f"\n=== {kind}: fitted on n = {ntrain}: c_CC {par[0]:.3f} c_CH {par[1]:.3f} e^2/Ha (at bond overlap), alpha_C {par[2]:.3f} alpha_H {par[3]:.3f} bohr^3 (bare), dipole-cloud factor {par[4]:.3f}")
        tg = table(data, par); tf = table(data, par, flow_only=True)
        pq = fit(data, ntrain, [1.0, 1.0, 4.0, 1.0, 0.8], mode="qeq"); tq = table(data, pq, mode="qeq")
        print("n | RHF xx yy zz | GH+dip xx yy zz | err_xx % | GH flow only xx | QEq+dip xx (refit)")
        for a, f, q in zip(tg, tf, tq):
            tag = "fit " if int(a[0]) in ntrain else "pred"
            print(f"{int(a[0]):2d} {tag} | {a[1]:8.2f} {a[2]:7.2f} {a[3]:7.2f} | {a[4]:8.2f} {a[5]:7.2f} {a[6]:7.2f} | {100*(a[4]/a[1]-1):+6.1f} | {f[4]:8.2f} | {q[4]:9.2f}")
        n = tg[:, 0]; lo = 6
        print(f"log-log exponent of alpha_xx for n >= {lo}: RHF {expo(n, tg[:,1], lo):.2f}, GH+dip {expo(n, tg[:,4], lo):.2f}, QEq {expo(n, tq[:,4], lo):.2f}")
        print(f"increment per added carbon at the long end (last two): RHF {(tg[-1,1]-tg[-2,1])/(n[-1]-n[-2]):.2f}, GH {(tg[-1,4]-tg[-2,4])/(n[-1]-n[-2]):.2f}, QEq {(tq[-1,4]-tq[-2,4])/(n[-1]-n[-2]):.2f}")
        if kind == "alk": palk = par
        else:
            ta = table(data, palk)
            print("polyenes with the ALKANE parameters, alpha_xx:", " ".join(f"{int(a[0])}:{a[4]:.1f}({100*(a[4]/a[1]-1):+.0f}%)" for a in ta))
    # model-only extension to long chains: scaling
    from qm_chains import geom
    print("\nmodel-only scaling, alkane parameters: n, GH alpha_xx, per carbon, QEq alpha_xx")
    prev = None
    for n in (8, 16, 24, 32, 48):
        s, X = geom("alk", n); X = X / BOHR
        g = alpha(s, X, palk)[0, 0]; q = alpha(s, X, pq if False else palk, mode="qeq")[0, 0]
        print(n, round(g, 2), round(g / n, 3), round(q, 1))
