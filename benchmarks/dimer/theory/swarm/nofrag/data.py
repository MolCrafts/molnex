"""Dimer dataset for the model tests: geometry, roles, monomer Hirshfeld populations, targets."""
import json, sys
import numpy as np
DD = "/mdata/lijichen/molcrafts/molnex/benchmarks/dimer/theory/swarm/dimerdecomp/"
HERE = "/mdata/lijichen/molcrafts/molnex/benchmarks/dimer/theory/swarm/nofrag/"
BOHR = 0.529177210903; KCAL = 627.5094740631
ROLE = {4: ["C(H2CO)", "O(H2CO)", "H(H2CO)", "H(H2CO)"], 6: ["C(MeOH)", "O(MeOH)", "H(methyl)", "H(methyl)", "H(methyl)", "H(hydroxyl)"]}
VAL = {1: 1.0, 6: 4.0, 8: 6.0}

def load():
    recs = json.load(open(DD + "records.json")); bexp = json.load(open(DD + "shapes.json"))["slater_L2"]["par"]
    out = []
    for r in recs:
        c = np.load(DD + "cache/" + r["name"]); m = np.load(DD + "cache/m_" + r["name"]); q = np.load(HERE + "ct/" + r["name"])
        z = c["z"]; nA = int(c["nA"]); X = c["x"] / BOHR
        roles = ROLE[nA] + ROLE[len(z) - nA]
        Zv = np.array([VAL[int(a)] for a in z]); qH = np.concatenate([m["q_A"], m["q_B"]])
        d = dict(name=r["name"], sys=r["sys"], split=r["split"], dmin=r["dmin"], z=z, nA=nA, X=X, roles=roles,
                 b=np.array([bexp[k] for k in roles]), Z=Zv, N0=Zv - qH,
                 rel=r["rel_cp"], rel_raw=r["rel"], ind=r["ind_dist_m2"], ind_ex=r["ind_dist_ex"], Srho=r["Srho"], exch=r["exch"],
                 ct_mul=float(q["mul_scf"][:nA].sum()), ct_low=float(q["low_scf"][:nA].sum()),
                 ct_hir=float(q["hir_scf"][:nA].sum() - q["hir_hl"][:nA].sum()), ct_hir_raw=float(q["hir_scf"][:nA].sum()),
                 ct_mul_hl=float(q["mul_hl"][:nA].sum()), dq_mul=q["mul_scf"], conv=bool(q["conv"]))
        out.append(d)
    return out

def split(data):
    """deterministic halves: alternate after sorting by (sys, dmin) so both halves cover all distances."""
    idx = sorted(range(len(data)), key=lambda i: (data[i]["sys"], data[i]["dmin"]))
    return idx[0::2], idx[1::2]

if __name__ == "__main__":
    D = load(); print(len(D), all(d["conv"] for d in D))
    dm = np.array([d["dmin"] for d in D]); bins = [0, 1.3, 1.5, 1.7, 2.0, 2.5, 99]
    print("bin n | rel_cp | ind_m2 | CT(A) Mulliken mean, rms | Loewdin rms | Hirshfeld SCF-HL mean, rms | Hirsh raw rms | Mull HL rms")
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = [d for d in D if lo <= d["dmin"] < hi]; f = lambda k: np.array([d[k] for d in s])
        print(f"{lo}-{hi} {len(s)} | {f('rel').mean():7.2f} | {f('ind').mean():6.2f} | {f('ct_mul').mean():+.4f} {np.sqrt((f('ct_mul')**2).mean()):.4f} | {np.sqrt((f('ct_low')**2).mean()):.4f} | {f('ct_hir').mean():+.4f} {np.sqrt((f('ct_hir')**2).mean()):.4f} | {np.sqrt((f('ct_hir_raw')**2).mean()):.4f} | {np.sqrt((f('ct_mul_hl')**2).mean()):.4f}")
    a = lambda k: np.array([d[k] for d in D])
    print("corr mul-hir", np.corrcoef(a("ct_mul"), a("ct_hir"))[0, 1], "mul-low", np.corrcoef(a("ct_mul"), a("ct_low"))[0, 1], "mul - hirraw", np.corrcoef(a("ct_mul"), a("ct_hir_raw"))[0, 1])
    for s_ in (1, 5):
        s = [d for d in D if d["sys"] == s_]; print("sys", s_, "mean ct_mul", np.mean([d["ct_mul"] for d in s]), "rms", np.sqrt(np.mean([d["ct_mul"]**2 for d in s])), "mean hir", np.mean([d["ct_hir"] for d in s]))
