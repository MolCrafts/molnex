"""Test 3: the 256 RHF/6-31G* dimers. Relaxation energy (counterpoise-corrected E_pol+ct) and intermolecular
charge transfer (Mulliken, SCF; zero by construction for the frozen Heitler-London density) from the gated-hop
functional with a handful of global parameters. Fit on half, test on the other half.
Run: python -IB t3_dimers.py <variant: m1e | m1ec | m2e | m2ec>
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
from kernels import T
from ogh import coulomb_matrix, static_gradient, Problem
from data import load, split, KCAL
EL = {1: 0, 6: 1, 8: 2}
RINTER = 10.0; RBOND = 3.1
A0 = np.array([1.0, 4.0, 3.0])  # relative on-site dipole polarisabilities H, C, O (one global scale fitted)

RID = {"C(H2CO)": 0, "O(H2CO)": 1, "H(H2CO)": 2, "C(MeOH)": 3, "O(MeOH)": 4, "H(methyl)": 5, "H(hydroxyl)": 6}
NT = 3

def prep(d, dip):
    X, b, nA = d["X"], d["b"], d["nA"]; N = len(X)
    src = [list(range(nA, N)) if i < nA else list(range(nA)) for i in range(N)]
    c = b if dip else None
    K = coulomb_matrix(X, b, c); g = static_gradient(X, b, c, d["Z"], d["N0"], src)
    el = np.array([EL[int(z)] for z in d["z"]]); ty = el if NT == 3 else np.array([RID[r] for r in d["roles"]])
    he, qe = [], []
    for i in range(N):
        for j in range(N):
            if i == j: continue
            R = np.linalg.norm(X[i] - X[j]); inter = (i < nA) != (j < nA)
            if inter and R < RINTER: he.append((i, j, T(R, b[i], b[j])[3]))
            if (not inter) and i < j and R < RBOND and dip: qe.append((i, j, T(R, b[i], b[j])[3]))
    ny = K.shape[0]; nx = len(he) + (len(qe) + 3 * N if dip else 0)
    M = np.zeros((ny, nx))
    for e, (i, j, O) in enumerate(he): M[i, e] = -1; M[j, e] = 1
    if dip:
        for e, (i, j, O) in enumerate(qe): M[i, len(he) + e] = -1; M[j, len(he) + e] = 1
        M[N:, len(he) + len(qe):] = np.eye(3 * N)
    kind = np.array([0] * len(he) + [1] * (nx - len(he)))
    return dict(K=K, g=g, M=M, kind=kind, O=np.array([h[2] for h in he]), zi=ty[[h[0] for h in he]], zj=ty[[h[1] for h in he]],
                Oq=np.array([q[2] for q in qe]), el=el, nA=nA, N=N, nh=len(he))

DFLOOR = float(os.environ.get("DFLOOR", 0.02))
TAG = os.environ.get("TAG", "")
def sp(x): return np.logaddexp(0, 8 * x) / 8 + DFLOOR

def problem(P, th, dip):
    K_, gam, I, A = np.exp(th[0]), th[1], th[2:2 + NT], np.concatenate([[0.0], th[2 + NT:1 + 2 * NT]])
    nx = P["M"].shape[1]; a1 = np.zeros(nx); a2 = np.zeros(nx)
    a1[:P["nh"]] = sp(I[P["zi"]] - A[P["zj"]]); a2[:P["nh"]] = K_ * P["O"] ** gam
    if dip:
        nq = len(P["Oq"])
        a1[P["nh"]:P["nh"] + nq] = np.exp(th[-2]) * P["Oq"] / 5e-3
        a1[P["nh"] + nq:] = np.repeat(np.exp(th[-1]) * A0[P["el"]], 3)
    return Problem(P["K"], P["g"], P["M"], P["kind"], a1, a2)

def predict(P, th, dip):
    pr = problem(P, th, dip); x, y, F, gap = pr.solve()
    return F * KCAL, -y[:P["nA"]].sum(), gap * KCAL, pr, x

def main(variant):
    global NT
    NT = 7 if "r" in variant else 3
    dip = variant.startswith("m2"); wq = 1.0 if variant.endswith("c") else 0.0
    D = load(); tr, te = split(D); PP = [prep(d, dip) for d in D]
    rel = np.array([d["rel"] for d in D]); ct = np.array([d["ct_mul"] for d in D]); cth = np.array([d["ct_hir"] for d in D])
    dm = np.array([d["dmin"] for d in D])
    def run(th, idx):
        o = np.array([predict(PP[i], th, dip)[:3] for i in idx]); return o[:, 0], o[:, 1], o[:, 2]
    def res(th):
        e, q, _ = run(th, tr)
        return np.concatenate([(e - rel[tr]) / np.sqrt(np.abs(rel[tr]) + 1), wq * (q - ct[tr]) / 0.02])
    th0 = np.array([0.0, 0.5] + [0.5] * NT + [0.0] * (NT - 1) + ([0.0, 0.0] if dip else []))
    lo = np.array([-5, 0.2] + [-3] * (2 * NT - 1) + ([-8, -8] if dip else [])); hi = np.array([5, 1.5] + [3] * (2 * NT - 1) + ([3, 3] if dip else []))
    best = None
    for start in range(int(os.environ.get("NSTART", 3))):
        rng = np.random.default_rng(start); t0 = th0 + (0.3 * rng.standard_normal(len(th0)) if start else 0)
        sol = least_squares(res, np.clip(t0, lo + 1e-3, hi - 1e-3), bounds=(lo, hi), diff_step=1e-4, max_nfev=60)
        print(f"start {start}: cost {sol.cost:.3f} theta {np.round(sol.x, 3)}", flush=True)
        if best is None or sol.cost < best.cost: best = sol
    th = best.x
    e, q, gap = run(th, range(len(D)))
    I = th[2:2 + NT]; A = np.concatenate([[0.0], th[2 + NT:1 + 2 * NT]])
    print(f"\ngap floor {DFLOOR} Ha; variant {variant}: K = {np.exp(th[0]):.4f} Ha, gamma = {th[1]:.3f} (t = K O^gamma); Delta[donor,acceptor] (Ha), rows donor, cols acceptor; order H,C,O or the 7 roles of RID:")
    print(np.round(sp(I[:, None] - A[None]), 3))
    if dip: print(f"intramolecular bond capacity {np.exp(th[-2]):.4f} e^2/Ha at O = 5e-3; dipole scale {np.exp(th[-1]):.4f} (alpha = scale x [1,4,3] bohr^3)")
    print("max duality gap (kcal/mol):", gap.max())
    out = {"variant": variant, "theta": th.tolist()}
    ind = np.array([d["ind"] for d in D]); S = np.array([d["Srho"] for d in D])
    # baseline B1: K * Srho^a fitted on train with the same weights
    def rb(p): return (-np.exp(p[0]) * S[tr] ** p[1] * KCAL - rel[tr]) / np.sqrt(np.abs(rel[tr]) + 1)
    pb = least_squares(rb, [0.0, 0.7]).x; eb = -np.exp(pb[0]) * S ** pb[1] * KCAL
    print(f"baseline power law: E = -{np.exp(pb[0]):.3f} Ha * Srho^{pb[1]:.3f}")
    bins = [0, 1.3, 1.5, 1.7, 2.0, 2.5, 99]
    for name, idx in (("train", tr), ("test", te)):
        idx = np.array(idx)
        print(f"\n[{name}] d_min bin | n | mean rel_cp | mean: induction baseline, power law, model | rms residual: none, induction, power law, model | CT rms Mulliken | CT rms error model | r")
        for lo_, hi_ in list(zip(bins[:-1], bins[1:])) + [(0, 99)]:
            s = idx[(dm[idx] >= lo_) & (dm[idx] < hi_)]
            rm = lambda v: np.sqrt(np.mean(v ** 2))
            r = np.corrcoef(q[s], ct[s])[0, 1] if len(s) > 2 else np.nan
            print(f"{lo_}-{hi_} | {len(s)} | {rel[s].mean():7.2f} | {ind[s].mean():6.2f} {eb[s].mean():7.2f} {e[s].mean():7.2f} | {rm(rel[s]):6.2f} {rm(ind[s]-rel[s]):6.2f} {rm(eb[s]-rel[s]):6.2f} {rm(e[s]-rel[s]):6.2f} | {rm(ct[s]):.4f} | {rm(q[s]-ct[s]):.4f} | {r:+.2f}")
        s = idx; r2 = lambda m: 1 - np.sum((m[s] - rel[s]) ** 2) / np.sum((rel[s] - rel[s].mean()) ** 2)
        sl = np.polyfit(ct[s], q[s], 1)[0]; big = s[np.abs(ct[s]) > 0.01]
        out[name] = dict(R2_model=r2(e), R2_power=r2(eb), R2_ind=r2(ind), ct_r_mul=float(np.corrcoef(q[s], ct[s])[0, 1]), ct_r_hir=float(np.corrcoef(q[s], cth[s])[0, 1]),
                         ct_slope=float(sl), ct_sign=float(np.mean(np.sign(q[big]) == np.sign(ct[big]))), n_big=int(len(big)),
                         ct_rms=float(np.sqrt(np.mean(ct[s]**2))), ct_rms_err=float(np.sqrt(np.mean((q[s]-ct[s])**2))),
                         frac_sum=float(e[s].sum() / rel[s].sum()), frac_sum_ind=float(ind[s].sum() / rel[s].sum()),
                         med_abs_err=float(np.median(np.abs(e[s] - rel[s]))), med_abs_err_power=float(np.median(np.abs(eb[s] - rel[s]))), med_abs_err_ind=float(np.median(np.abs(ind[s] - rel[s]))))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name].items()})
    np.savez(f"t3_{variant}{TAG}.npz", theta=th, e=e, q=q, rel=rel, ct=ct, cth=cth, dm=dm, tr=np.array(tr), te=np.array(te), eb=eb, ind=ind)
    json.dump(out, open(f"t3_{variant}{TAG}.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1])
