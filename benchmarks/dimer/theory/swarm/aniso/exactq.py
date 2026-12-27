"""Step (i) and (v): which exact monomer-derived two-body quantity tracks E_exch best?
All of them are the same bilinear form  X[w] = 1/2 int int gamma_A(r,r') gamma_B(r',r) w(|r-r'|) dr dr'
(gamma: spin-summed one-particle density matrices of the frozen monomers):
   w = delta(r-r')  ->  S_rho/2           (density overlap)
   w = 1/r          ->  -E_X              (exchange integral)
   w = 1            ->  2 S2              (sum of squared occupied-occupied orbital overlaps)
   w = erf(wr)/r    ->  X_LR(w),  erfc(wr)/r -> X_SR(w) = -E_X - X_LR(w)
"""
import numpy as np
from common2 import *
from stageq import OMEGAS

Q = load_q()
E = np.array([e["Eexch"][0] for e in Q]); nat = np.array([e["nat"] for e in Q])
sysm = np.array([e["sys"] for e in Q])
ok = E > 0.05 / KCAL
out = []
P = lambda *a: (print(*a), out.append(" ".join(str(x) for x in a)))
P(f"n = {len(Q)}, with E_exch > 0.05 kcal/mol: {ok.sum()}; max |E_exch - dimerdecomp| = {max(abs(e['Eexch'][0]*KCAL - r['exch']) for e, r in zip(Q, records())):.1e} kcal/mol")
P(f"max rel |S_rho analytic - grid| = {max(abs(e['Srho'][0]/r['Srho']-1) for e, r in zip(Q, records()) if r['Srho']>1e-7):.1e}")


def forces(vals, K, a):
    """model E = K X^a -> gradients (radial, transverse(3), torque(3)) per dimer from finite differences."""
    g = []
    for e, v in zip(Q, vals):
        Em = K * np.maximum(v, 1e-300) ** a
        gt, gr = fd(Em)
        r, t = split_force(e, gt)
        g.append(np.concatenate([[r], t, gr]))
    return np.array(g)


Gref = forces([e["Eexch"] for e in Q], 1.0, 1.0)


def line(label, vals):
    v0 = np.array([v[0] for v in vals])
    K, a = powerfit(v0, E)
    sf, r, med = score(K * v0**a, E, nat)
    tr = []
    for s in (1, 5):
        Ks, as_ = powerfit(v0[sysm == s], E[sysm == s])
        tr.append(score(Ks * v0[sysm != s] ** as_, E[sysm != s], nat[sysm != s])[0])
    G = forces(vals, K, a)
    fr = rms(G[:, 0] - Gref[:, 0]) / rms(Gref[:, 0]); ft = rms(G[:, 1:4] - Gref[:, 1:4]) / rms(Gref[:, 1:4]); fq = rms(G[:, 4:] - Gref[:, 4:]) / rms(Gref[:, 4:])
    P(f"| {label} | {K:.4g} | {a:.3f} | {sf:.3f} | {max(tr):.3f} | {r:.1f} | {100*med:.1f} | {100*fr:.1f} | {100*ft:.1f} | {100*fq:.1f} |")
    return sf


P("\n| quantity X | K (Eh) | alpha | scatter factor | cross-system | rms meV/atom | median abs rel err % | radial force err % | transverse force err % | torque err % |")
P("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
line("S_rho, all electrons (w = delta)", [e["Srho"] for e in Q])
line("S_rho, valence", [e["Srho_v"] for e in Q])
line("-E_X (w = 1/r)", [-e["EX"] for e in Q])
line("S2, all occupied (w = 1)", [e["S2"] for e in Q])
line("S2, valence", [e["S2_v"] for e in Q])
line("T1 = 2 Tr[(S^-1 - 1) F0]", [e["T1"] for e in Q])
line("T1 + E_X", [e["T1"] + e["EX"] for e in Q])
P("\nRange-separated scan at the reference geometry (energies only): scatter factor of K X^alpha")
P("| omega (1/bohr) | X_LR: alpha | X_LR: scatter | X_SR: alpha | X_SR: scatter |")
P("|---:|---:|---:|---:|---:|")
for i, w in enumerate(OMEGAS):
    lr = np.array([e["X_LR"][i] for e in Q]); sr = np.array([-e["EX"][0] - e["X_LR"][i] for e in Q])
    Kl, al = powerfit(lr, E); Ks, as_ = powerfit(sr, E)
    P(f"| {w:.2f} | {al:.3f} | {score(Kl*lr**al, E, nat)[0]:.3f} | {as_:.3f} | {score(Ks*sr**as_, E, nat)[0]:.3f} |")
P(f"\ncheck w->0: X_LR(0.05)/((4w/sqrt(pi)) S2) median = {np.median([e['X_LR'][0]/(4*0.05/np.sqrt(np.pi)*e['S2'][0]) for e in Q]):.4f}")
P(f"check w->inf: X_SR(8)/((pi/(2 w^2)) S_rho) median = {np.median([(-e['EX'][0]-e['X_LR'][-1])/(np.pi/(2*64)*e['Srho'][0]) for e in Q if e['Srho'][0]>1e-6]):.4f}")
X = np.array([[np.log(e["Srho_v"][0]), np.log(e["S2_v"][0]), 1.0] for e in Q])[ok]
c, *_ = np.linalg.lstsq(X, np.log(E[ok]), rcond=None)
P(f"\ntwo-variable ln E = a ln S_rho,v + b ln S2,v + c: a = {c[0]:.3f}, b = {c[1]:.3f}, scatter factor {np.exp(rms(X@c-np.log(E[ok]))):.3f}")
P(f"reference rigid-body gradient sizes (rms): radial {rms(Gref[:,0])*KCAL/BOHR:.1f}, transverse {rms(Gref[:,1:4])*KCAL/BOHR:.1f} kcal/mol/A per component, torque {rms(Gref[:,4:])*KCAL:.1f} kcal/mol/rad")
open(HERE / "exactq.out", "w").write("\n".join(out) + "\n")
