"""Shared loaders and scoring for the analysis scripts."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DD = HERE.parent / "dimerdecomp"
CACHE = HERE / "cache"
KCAL = 627.5094740631
EV = 27.211386245988
BOHR = 0.529177210903
H_T, H_R = 0.01, 0.005
MASS = {1: 1.008, 6: 12.011, 8: 15.999}
TAGS = ["ref"] + [f"t{k}{s}" for k in range(3) for s in "+-"] + [f"r{k}{s}" for k in range(3) for s in "+-"]


def records():
    return json.load(open(DD / "records.json"))


def load_q():
    """list of dicts; each quantity is an array (13,) over TAGS; geometry in bohr."""
    out = []
    for r in records():
        q = np.load(CACHE / f"q_{r['name']}")
        d = np.load(DD / "cache" / r["name"])
        e = dict(name=r["name"], sys=r["sys"], nat=r["nat"], dmin=r["dmin"], z=d["z"], x=d["x"] / BOHR, nA=int(d["nA"]), X_LR=q["ref_X_LR"])
        for k in ("Eexch", "Eelst", "EX", "T1", "T2", "Srho", "Srho_v", "S2", "S2_v"):
            e[k] = np.array([float(q[f"{t}_{k}"]) for t in TAGS])
        out.append(e)
    return out


def com_B(e):
    m = np.array([MASS[int(a)] for a in e["z"][e["nA"]:]])
    return (m[:, None] * e["x"][e["nA"]:]).sum(0) / m.sum()


def com_A(e):
    m = np.array([MASS[int(a)] for a in e["z"][: e["nA"]]])
    return (m[:, None] * e["x"][: e["nA"]]).sum(0) / m.sum()


def fd(v):
    """v (13,) over TAGS -> gradient wrt rigid translation of B (3,) [per bohr] and rotation of B (3,) [per rad]."""
    v = np.asarray(v)
    return (v[1:7:2] - v[2:7:2]) / (2 * H_T), (v[7:13:2] - v[8:13:2]) / (2 * H_R)


def split_force(e, gt):
    """radial (along COM_A->COM_B) component and transverse vector of a translation gradient."""
    u = com_B(e) - com_A(e); u /= np.linalg.norm(u)
    gr = gt @ u
    return gr, gt - gr * u


def powerfit(S, E, mask=None):
    """ln E = alpha ln S + ln K (least squares in log space)."""
    S, E = np.asarray(S), np.asarray(E)
    m = (E > 0.05 / KCAL) & (S > 0) if mask is None else mask
    A = np.polyfit(np.log(S[m]), np.log(E[m]), 1)
    return float(np.exp(A[1])), float(A[0])


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def score(Emod, E, nat):
    """scatter factor (exp rms ln ratio over E_exch > 0.05 kcal/mol), rms meV/atom (all), median |rel err|."""
    Emod, E, nat = map(np.asarray, (Emod, E, nat))
    m = (E > 0.05 / KCAL) & (Emod > 0)
    sf = float(np.exp(rms(np.log(Emod[m] / E[m]))))
    return sf, rms((Emod - E) * EV * 1000 / nat), float(np.median(np.abs(Emod[m] / E[m] - 1)))
