"""Solver test. (a) dimers, gated-hop parameters of t3_m1ec: plain pair-cost iteration s <- M x(g + K s), k steps;
certified bracket G(s_k) <= E* <= F(x_k).  (b) chains (linear response = quadratic problem): diagonally
preconditioned conjugate gradient, iterations to reach a given error in the longitudinal polarizability."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import t3_dimers as t3, t1_chains as t1
from ogh import coulomb_matrix
from data import load, KCAL, BOHR
from qm_chains import geom

if __name__ == "__main__":
    th = np.array(json.load(open(os.environ.get("TH", "t3_m1ec.json")))["theta"]); t3.NT = 3
    D = load(); gaps, errs, ntr = [], [], []
    for d in D:
        P = t3.prep(d, False); pr = t3.problem(P, th, False); Fs = pr.solve()[2]; ntr.append((pr.trace + [0.0] * 8)[:8])
        fp = np.array(pr.fixed_point(6)); gaps.append((fp[:, 0] - fp[:, 1]) * KCAL); errs.append((fp[:, 0] - Fs) * KCAL)
    gaps, errs = np.array(gaps), np.array(errs)
    print("(a) 256 dimers, plain iteration from s = 0 (k = number of Coulomb matrix-vector products)")
    print("k | certified gap F-G: median, 95 %, max (kcal/mol) | true error F_k - E*: median, max")
    for k in range(7):
        print(f"{k} | {np.median(gaps[:,k]):.2e} {np.percentile(gaps[:,k],95):.2e} {gaps[:,k].max():.2e} | {np.median(errs[:,k]):.2e} {errs[:,k].max():.2e}")
    print("all gaps >= 0:", bool((gaps > -1e-10).all()), " all F_k >= E*:", bool((errs > -1e-10).all()))
    ntr = np.array(ntr) * KCAL
    print("Newton on the dual (one linear solve of size N_atoms per step; with CG: pair-cost products), gap before step k:")
    for k in range(8): print(f"{k} | median {np.median(ntr[:,k]):.2e} 95 % {np.percentile(ntr[:,k],95):.2e} max {ntr[:,k].max():.2e}")
    print("\n(b) alkane chains, linear-response problem, Jacobi-preconditioned CG; parameters from t1_chains.out (alkane fit)")
    par = np.array([float(v) for v in os.environ.get("PALK", "0.937 4.038 8.548 1e-9 0.424").split()])
    print("n carbons | variables | CG iterations to 1 % / 0.1 % / 1e-6 in alpha_xx")
    for n in (4, 8, 16, 32, 48):
        sym, X = geom("alk", n); X = X / BOHR
        b, edges = t1.setup(sym, X); N = len(X); K = coulomb_matrix(X, b, par[4] * b)
        ne = len(edges); M = np.zeros((4 * N, ne + 3 * N)); a = np.zeros(ne + 3 * N)
        for e, (i, j, O, ty) in enumerate(edges):
            M[i, e] = -1; M[j, e] = 1; a[e] = {"CC": par[0], "CH": par[1], "HH": par[1]}[ty] * O / t1.OREF[ty]
        M[N:, ne:] = np.eye(3 * N); a[ne:] = np.repeat([par[2] if s == "C" else par[3] for s in sym], 3)
        keep = a > 1e-8; M = M[:, keep]; a = a[keep]
        H = np.diag(1 / a) + M.T @ K @ M; Pv = np.zeros(4 * N); Pv[:N] = -X[:, 0]; Pv[N::3] = 1; bvec = M.T @ Pv
        ex = bvec @ np.linalg.solve(H, bvec); dg = np.diag(H)
        x = np.zeros_like(bvec); r = bvec.copy(); z = r / dg; p = z.copy(); hit = {}
        for it in range(1, 400):
            Hp = H @ p; al = (r @ z) / (p @ Hp); x += al * p; rn = r - al * Hp; zn = rn / dg
            p = zn + (rn @ zn) / (r @ z) * p; r, z = rn, zn
            err = abs(bvec @ x / ex - 1)
            for tol in (1e-2, 1e-3, 1e-6):
                if err < tol and tol not in hit: hit[tol] = it
            if len(hit) == 3: break
        print(f"{n} | {len(a)} | {hit.get(1e-2)} / {hit.get(1e-3)} / {hit.get(1e-6)}   cond(D^-1/2 H D^-1/2) = {np.linalg.cond(H / np.sqrt(np.outer(dg, dg))):.1f}")
