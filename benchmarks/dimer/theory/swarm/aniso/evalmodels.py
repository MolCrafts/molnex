"""Evaluate every fitted atomic model on every dimer: atom-pair overlap matrices S_ij at the reference geometry and
the 12 rigid displacements of B (same displacements as stageq.py), for exponent scalings lambda in LAMS, and the
electrostatic energy of the charge-constrained models. Output: cache/models.npz (one file).
"""
import sys, json
from multiprocessing import Pool
import numpy as np
from common2 import *
import kern as K
from stageq import displacements
from fitdens import MODELS, FREE

LAMS = np.array([1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85])
ALL = [m + "q" for m in MODELS] + FREE
ZV = {1: 1.0, 6: 4.0, 8: 6.0}


def get(f, tag, key):
    return {k: f[f"{tag}_{key}_{k}"] for k in ("pos", "b", "N", "mu", "Q", "atom")}


def moved(c, com, t, Rm):
    return dict(c, pos=(c["pos"] - com) @ Rm.T + com + t, mu=c["mu"] @ Rm.T, Q=np.einsum("ak,nkl,bl->nab", Rm, c["Q"], Rm))


def atom_sum(M, ia, ib, nA, nB):
    out = np.zeros((nA, nB))
    np.add.at(out, (ia[:, None], ib[None, :]), M)
    return out


def one(r):
    f = np.load(CACHE / f"f_{r['name']}")
    d = np.load(DD / "cache" / r["name"])
    z, x, nA = d["z"], d["x"] / BOHR, int(d["nA"])
    nB = len(z) - nA
    m = np.array([MASS[int(a)] for a in z[nA:]])
    com = (m[:, None] * x[nA:]).sum(0) / m.sum()
    disp = displacements()
    out = {}
    for key in ALL:
        A, B0 = get(f, "A", key), get(f, "B", key)
        S = np.zeros((len(LAMS), len(disp), nA, nB))
        for it, (_, t, Rm) in enumerate(disp):
            B = moved(B0, com, t, Rm)
            for il, lam in enumerate(LAMS):
                S[il, it] = atom_sum(K.overlap(dict(A, b=lam * A["b"]), dict(B, b=lam * B["b"])), A["atom"], B["atom"], nA, nB)
        out[key] = S
        if key.endswith("q"):
            ZA = np.array([ZV[int(a)] for a in z[:nA]]); ZB = np.array([ZV[int(a)] for a in z[nA:]])
            out[key + "_elst"] = K.coulomb(A, B0, ZA, x[:nA], ZB, x[nA:])
        out[key + "_stat"] = np.stack([f[f"A_{key}_stat"], f[f"B_{key}_stat"]])
    return out


if __name__ == "__main__":
    recs = records()
    with Pool(16) as p:
        res = p.map(one, recs, chunksize=4)
    sv = {}
    for r, o in zip(recs, res):
        for k, v in o.items():
            sv[f"{r['name'][:-4]}|{k}"] = v
    np.savez(CACHE / "models.npz", **sv)
    print("done", len(res))
