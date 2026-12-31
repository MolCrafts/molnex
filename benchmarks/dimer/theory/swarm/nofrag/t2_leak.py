"""Test 2: charge leakage between separating molecules. Rigid translation of monomer B away from A.
RHF/6-31G* Mulliken charge of A, gated-hop (parameters of t3_m1ec), and global charge equilibration (QEq) with the
same Slater Coulomb matrix and a molecular electronegativity difference taken from RHF frontier orbitals."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/mdata/lijichen/molcrafts/molnex/benchmarks/dimer/theory/swarm/dimerdecomp")
import numpy as np
import t3_dimers as t3
from ogh import Problem
from data import load, split, BOHR, KCAL, DD
from common import build, rhf

def qeq(P, dmu):
    """global equalisation: stiffless flows along a path through all atoms; A shifted by dmu."""
    N = P["N"]; M = np.zeros((N, N - 1))
    for e in range(N - 1): M[e, e] = -1; M[e + 1, e] = 1
    g = P["g"][:N].copy(); g[:P["nA"]] += dmu
    pr = Problem(P["K"][:N, :N], g, M, np.ones(N - 1, int), np.full(N - 1, 1e7), np.zeros(N - 1))
    x, y, F, gap = pr.solve(); return -y[:P["nA"]].sum()

if __name__ == "__main__":
    th = np.array(json.load(open(os.environ.get("TH", "t3_m1ec.json")))["theta"]); t3.NT = 3
    D = load(); tr, te = split(D)
    for sysid in (1, 5):
        c = [i for i in te if D[i]["sys"] == sysid and 1.75 < D[i]["dmin"] < 2.05]
        i = max(c, key=lambda k: abs(D[k]["ct_mul"])); d = dict(D[i]); nA = d["nA"]
        ch = np.load(DD + "cache/" + d["name"])
        chi = lambda eps, no: -(eps[no - 1] + eps[no]) / 2
        dmu = chi(ch["epsA"], int(d["z"][:nA].sum()) // 2) - chi(ch["epsB"], int(d["z"][nA:].sum()) // 2)
        X0 = d["X"].copy(); ax = X0[nA:].mean(0) - X0[:nA].mean(0); ax /= np.linalg.norm(ax)
        print(f"\n{d['name']} (system {sysid}), d_min {d['dmin']:.2f} A; Koopmans electronegativity difference A-B = {dmu*27.2114:.2f} eV")
        print("shift (A) | RHF Mulliken q_A | gated-hop q_A | gross transfer sum p | GH with levels of A shifted by -2 eV | QEq q_A | E_GH (kcal/mol)")
        for s in (0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 15.0):
            X = X0.copy(); X[nA:] += s / BOHR * ax; d["X"] = X
            mol = build(d["z"], X * BOHR); mf = rhf(mol); S = mol.intor("int1e_ovlp"); pop = np.einsum("ij,ji->i", mf.make_rdm1(), S)
            qA = d["z"][:nA].sum() - pop[: mol.aoslice_by_atom()[nA - 1, 3]].sum()
            P = t3.prep(d, False); e, q, gap, pr, x = t3.predict(P, th, False)
            P2 = dict(P); P2["g"] = P["g"].copy(); P2["g"][:nA] += -2 / 27.2114
            q2 = t3.predict(P2, th, False)[1]
            print(f"{s:5.2f} | {qA:+.2e} | {q:+.2e} | {x.sum():.2e} | {q2:+.2e} | {qeq(P, dmu):+.3f} | {e:.2e}", flush=True)
