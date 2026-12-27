"""Ladder, partition conventions, size consistency. Reads cache/q_*.npz (reference), cache/models.npz (atomic models),
cache/o_*.npz (compact orbital model). Writes analyse.out (markdown tables) and results.json."""
import json
import numpy as np
from scipy.optimize import least_squares
from common2 import *
from evalmodels import LAMS, ALL
from fitdens import MODELS

Q = load_q()
n = len(Q)
E13 = np.array([e["Eexch"] for e in Q])  # (n,13)
E = E13[:, 0]; nat = np.array([e["nat"] for e in Q]); sysm = np.array([e["sys"] for e in Q]); dmin = np.array([e["dmin"] for e in Q])
ok = E > 0.05 / KCAL
M = np.load(CACHE / "models.npz")
EL = {1: 0, 6: 1, 8: 2}
PT = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])  # element-pair type: HH HC HO CC CO OO
zA = np.zeros((n, 6), int); zB = np.zeros((n, 6), int); mA = np.zeros((n, 6), bool); mB = np.zeros((n, 6), bool)
for i, e in enumerate(Q):
    a = e["nA"]; b = len(e["z"]) - a
    zA[i, :a] = [EL[int(t)] for t in e["z"][:a]]; zB[i, :b] = [EL[int(t)] for t in e["z"][a:]]
    mA[i, :a] = True; mB[i, :b] = True
ptype = PT[zA[:, :, None], zB[:, None, :]]  # (n,6,6)
out = []
res = {}


def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)


def Sij(key, il=0):
    """(n,13,6,6) zero-padded atom-pair overlaps of a model at exponent scaling LAMS[il]."""
    S = np.zeros((n, 13, 6, 6))
    for i, e in enumerate(Q):
        s = M[f"{e['name'][:-4]}|{key}"][il]
        S[i, :, : s.shape[1], : s.shape[2]] = s
    return S


def gradients(E13m):
    g = []
    for e, v in zip(Q, E13m):
        gt, gr = fd(v)
        r, t = split_force(e, gt)
        g.append(np.concatenate([[r], t, gr]))
    return np.array(g)


Gref = gradients(E13)


def evaluate(Em13):
    """scores of a model energy array (n,13)."""
    sf, r, med = score(Em13[:, 0], E, nat)
    G = gradients(Em13)
    far = dmin >= 1.7
    return dict(sf=sf, rms=r, med=med, rms_far=rms(((Em13[:, 0] - E) * EV * 1000 / nat)[far]),
                fr=rms(G[:, 0] - Gref[:, 0]) / rms(Gref[:, 0]), ft=rms(G[:, 1:4] - Gref[:, 1:4]) / rms(Gref[:, 1:4]),
                fq=rms(G[:, 4:] - Gref[:, 4:]) / rms(Gref[:, 4:]), nbad=int((Em13[:, 0] <= 0).sum()))


def spow(x, a):
    return np.sign(x) * np.abs(x) ** a


# ---- functional forms: f(params, S (m,13,6,6), ptype (m,6,6)) -> E (m,13) ----
def f_pos(p, S, pt):      # power of the molecule-pair sum
    return np.exp(p[0]) * spow(S.sum((2, 3)), p[1])


def f_sop(p, S, pt):      # sum of atom-pair powers
    return np.exp(p[0]) * spow(S, p[1]).sum((2, 3))


def f_atom(p, S, pt):     # sum over atoms of the power of the atom's total overlap
    return 0.5 * np.exp(p[0]) * (spow(S.sum(3), p[1]).sum(2) + spow(S.sum(2), p[1]).sum(2))


def f_pn(p, S, pt):       # pair sum, each pair weighted by the local totals: S_ij (s_i s_j)^((alpha-1)/2)
    si = np.abs(S.sum(3))[..., :, None] + 1e-300; sj = np.abs(S.sum(2))[..., None, :] + 1e-300
    return np.exp(p[0]) * (S * (si * sj) ** (0.5 * (p[1] - 1))).sum((2, 3))


def f_lin(p, S, pt):      # linear
    return np.exp(p[0]) * S.sum((2, 3))


def f_pos_el(p, S, pt):   # power of sum with element-pair weights (6 weights + alpha)
    k = np.exp(p[:6])[pt][:, None]
    return spow((k * S).sum((2, 3)), p[6])


def f_sop_el(p, S, pt):
    k = np.exp(p[:6])[pt][:, None]
    return (k * spow(S, p[6])).sum((2, 3))


def f_lin_el(p, S, pt):
    k = np.exp(p[:6])[pt][:, None]
    return (k * S).sum((2, 3))


FORMS = {"pos": (f_pos, 2), "sop": (f_sop, 2), "atom": (f_atom, 2), "pn": (f_pn, 2), "lin": (f_lin, 1),
         "pos_el": (f_pos_el, 7), "sop_el": (f_sop_el, 7), "lin_el": (f_lin_el, 6)}


def fit_form(form, S, sel):
    f, npar = FORMS[form]
    K0, a0 = powerfit(np.abs(S[:, 0].sum((1, 2))) + 1e-300, E, mask=sel & (S[:, 0].sum((1, 2)) > 0))
    if form in ("lin",):
        p0 = [np.log(K0)]
    elif npar == 2:
        p0 = [np.log(K0), a0]
    elif form == "lin_el":
        p0 = [np.log(K0)] * 6
    else:
        p0 = [np.log(K0) / a0] * 6 + [a0] if form == "pos_el" else [np.log(K0)] * 6 + [a0]

    def resid(p):
        Em = f(np.asarray(p), S[sel][:, :1], ptype[sel])[:, 0]
        return np.log(np.maximum(Em, 1e-12)) - np.log(E[sel])

    r = least_squares(resid, p0, x_scale=0.1)
    return r.x


def run_form(form, S, energy_only=False):
    f = FORMS[form][0]
    p = fit_form(form, S, ok)
    ev = evaluate(f(p, S, ptype))
    if energy_only:
        ev.update(fr=np.nan, ft=np.nan, fq=np.nan)
    cs = []
    for s in (1, 5):
        ps = fit_form(form, S, ok & (sysm == s))
        te = sysm != s
        cs.append(score(f(ps, S[te][:, :1], ptype[te])[:, 0], E[te], nat[te])[0])
    ev["cross"] = max(cs); ev["par"] = [float(x) for x in p]
    return ev


def fmt(ev):
    g = lambda v: "-" if np.isnan(v) else f"{100*v:.0f}"
    return f"{ev['sf']:.3f} | {ev['cross']:.3f} | {ev['rms']:.0f} | {ev['rms_far']:.1f} | {g(ev['fr'])} | {g(ev['ft'])} | {g(ev['fq'])}"


HEAD = "scatter | cross-system | rms meV/atom | rms, d_min >= 1.7 A | radial F err % | transverse F err % | torque err %"
SEP = "---:|---:|---:|---:|---:|---:|---:"
NPAR = {"iso1": 2, "iso2": 4, "sp": 5, "spd": 10, "spd3": 12, "iso2spd": 12, "oc1": 7, "oc2": 12}

# ---------------- reference rows from exact monomer quantities ----------------
P(f"n = {n}; fits use the {ok.sum()} dimers with E_exch > 0.05 kcal/mol; rms E_exch = {rms(E*EV*1000/nat):.0f} meV/atom ({rms((E*EV*1000/nat)[dmin>=1.7]):.0f} for d_min >= 1.7 A, n = {(dmin>=1.7).sum()})")
P(f"reference gradient rms: radial {rms(Gref[:,0])*KCAL/BOHR:.0f}, transverse {rms(Gref[:,1:4])*KCAL/BOHR:.0f} kcal/mol/A, torque {rms(Gref[:,4:])*KCAL:.0f} kcal/mol/rad\n")


def exact_row(label, key):
    X = np.array([e[key] for e in Q]) if isinstance(key, str) else key
    S = np.zeros((n, 13, 6, 6)); S[:, :, 0, 0] = X
    ev = run_form("pos", S); res[f"exact|{label}"] = ev
    P(f"| {label} | - | - | - | {ev['par'][1]:.3f} | {fmt(ev)} |")


P("## Ladder (form: E = K (sum_ij S_ij)^alpha, two global parameters fitted in log space)\n")
P(f"| model | parameters/atom | density fit error % (median) | S_model/S_rho,val: median, scatter factor | alpha | {HEAD} |")
P(f"|---|---:|---:|---|---:|{SEP}|")
Sx = np.array([e["Srho_v"][0] for e in Q])
exact_row("(i) exact S_rho, all electrons", "Srho")
exact_row("(i) exact S_rho, valence", "Srho_v")
exact_row("(v) exact S2 (orbital overlap)", "S2")
exact_row("(v) exact -E_X (exchange integral)", -np.array([e["EX"] for e in Q]))
exact_row("(v) exact T1 + E_X", np.array([e["T1"] + e["EX"] for e in Q]))
stat = {}
for key in ALL:
    st = np.array([M[f"{e['name'][:-4]}|{key}_stat"] for e in Q]).reshape(-1, 9)
    stat[key] = st
    S = Sij(key)
    ev = run_form("pos", S); res[f"pos|{key}"] = ev
    base = key[:-1] if key.endswith("q") and key[:-1] in NPAR else key
    tag = {"iso1": "(ii) ", "sp": "(iii) ", "spd": "(iii) ", "spd3": "(iii) ", "oc1": "(iv) ", "oc2": "(iv) "}.get(base, "")
    rat = S[:, 0].sum((1, 2)) / Sx; rat = rat[ok & (rat > 0)]
    res[f"ratio|{key}"] = [float(np.median(rat)), float(np.exp(np.std(np.log(rat))))]
    P(f"| {tag}{key} | {NPAR[base]} | {100*np.median(st[:,0]):.1f} | {np.median(rat):.2f}, {np.exp(np.std(np.log(rat))):.3f} | {ev['par'][1]:.3f} | {fmt(ev)} |" + (f" ({ev['nbad']} dimers with S <= 0)" if ev["nbad"] else ""))

P("\n## Monomer density fit quality (512 monomers): rms relative error of rho_val, median [90th percentile], per density band (e/bohr^3)\n")
P("| model | whole band 3e-5..0.2 | 1e-4..1e-3 | 1e-3..1e-2 | 1e-2..1e-1 | inside (rho > 0.1), L2 relative | fitted electrons / valence electrons (median) | dipole error of the valence cloud, e bohr (median) | fit points with rho_fit < 0 (max fraction) |")
P("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
nval = np.array([[sum({1: 1, 6: 4, 8: 6}[int(a)] for a in e["z"][: e["nA"]]), sum({1: 1, 6: 4, 8: 6}[int(a)] for a in e["z"][e["nA"]:])] for e in Q]).ravel()
for key in ALL:
    st = stat[key]
    q = lambda c: f"{100*np.median(st[:,c]):.1f} [{100*np.percentile(st[:,c],90):.1f}]"
    P(f"| {key} | {q(0)} | {q(1)} | {q(2)} | {q(3)} | {np.median(st[:,7]):.2f} | {np.median(st[:,4]/nval):.3f} | {np.median(st[:,8]):.2f} | {st[:,5].max():.3f} |")

# ---------------- partition conventions ----------------
P("\n## Partition conventions (each fitted in log space on the same dimers)\n")
P(f"| model | form | parameters | alpha | {HEAD} |")
P(f"|---|---|---:|---:|{SEP}|")
LAB = {"pos": "K (sum_ij S_ij)^a  [molecule pair]", "sop": "K sum_ij S_ij^a  [atom pair]", "atom": "K/2 sum_i (sum_j S_ij)^a  [atom]",
       "pn": "K sum_ij S_ij (s_i s_j)^((a-1)/2)", "lin": "K sum_ij S_ij  [a = 1]", "pos_el": "(sum_ij k_zz' S_ij)^a", "sop_el": "sum_ij k_zz' S_ij^a", "lin_el": "sum_ij k_zz' S_ij"}
H = np.load(CACHE / "hirsh.npz")
SH = np.zeros((n, 13, 6, 6))
for i, e in enumerate(Q):
    h = H[e["name"][:-4]]
    SH[i, :, : h.shape[0], : h.shape[1]] = h
P(f"(exact Hirshfeld partition: sum_ij S_ij / S_rho,val - 1: max abs {np.abs(SH[:,0].sum((1,2))/Sx-1)[ok].max():.1e}; energies only, no gradients)")
for key in ("hirshfeld-exact", "iso1", "iso1q", "spd", "spdq", "iso2spdq", "oc2q"):
    S = SH if key == "hirshfeld-exact" else Sij(key)
    for form in FORMS:
        ev = run_form(form, S, energy_only=(key == "hirshfeld-exact")); res[f"{form}|{key}"] = ev
        a = ev["par"][-1] if form not in ("lin", "lin_el") else 1.0
        P(f"| {key} | {LAB[form]} | {FORMS[form][1]} | {a:.3f} | {fmt(ev)} |")

# ---------------- exponent-scaled linear form ----------------
P("\n## Linear form with softened clouds: E = K sum_ij S_ij(lambda b)  (all exponents multiplied by lambda; strictly pair-additive)\n")
P(f"| model | lambda | {HEAD} |")
P(f"|---|---:|{SEP}|")
for key in ALL:
    best = None
    for il, lam in enumerate(LAMS):
        S = Sij(key, il)
        ev = run_form("lin", S)
        res[f"lin|{key}|{lam}"] = ev
        if best is None or ev["sf"] < best[1]["sf"]:
            best = (lam, ev)
    P(f"| {key} | {best[0]:.2f} | {fmt(best[1])} |")
    S = Sij(key, list(LAMS).index(best[0]))
    ev = run_form("lin_el", S); res[f"lin_el|{key}|best"] = ev
    P(f"| {key}, element-pair K | {best[0]:.2f} | {fmt(ev)} |")

# ---------------- size consistency ----------------
P("\n## Size consistency: two independent contacts (dimers p and q placed far apart; exact E_exch = E_p + E_q)\n")
rng = np.random.default_rng(0)
idx = np.flatnonzero(ok)
pp, qq = rng.choice(idx, 4000), rng.choice(idx, 4000)
P("| model | form | median (E_model(p+q) - E_model(p) - E_model(q)) / (E_p + E_q) % | 5th..95th percentile % |")
P("|---|---|---:|---|")
for key in ("iso1q", "spdq"):
    S = Sij(key)[:, 0]
    for form, lab in (("pos", "one sum for the whole system / per molecule pair with two contact patches"), ("sop", "sum of atom-pair powers"), ("atom", "atom-centred power")):
        p = np.array(res[f"{form}|{key}"]["par"])
        f = FORMS[form][0]
        Ei = f(p, S[:, None], ptype)[:, 0]
        if form == "pos":
            Epq = np.exp(p[0]) * spow(S[pp].sum((1, 2)) + S[qq].sum((1, 2)), p[1])
        else:
            Epq = Ei[pp] + Ei[qq]
        d = (Epq - Ei[pp] - Ei[qq]) / (E[pp] + E[qq]) * 100
        P(f"| {key} | {lab} | {np.median(d):.2f} | {np.percentile(d,5):.2f} .. {np.percentile(d,95):.2f} |")
a = res["pos|spdq"]["par"][1]
P(f"\nn equal independent contacts inside one power: E_model/E_exact = n^(alpha-1); alpha = {a:.3f}: " + ", ".join(f"n={k}: {k**(a-1):.3f}" for k in (2, 4, 10, 100, 1000)))

# ---------------- electrostatics from the same density ----------------
P("\n## Electrostatics from the same fitted density (charge-constrained variants; point cores Z_val + clouds), error against exact frozen-density E_elst\n")
Eel = np.array([e["Eelst"][0] for e in Q])
recs = records()
bins = [(0, 1.5), (1.5, 1.7), (1.7, 2.0), (2.0, 2.5), (2.5, 9)]
P("| d_min (A) | n | rms E_elst | point multipoles l<=2 (dimerdecomp) | l<=2 + role Slater (dimerdecomp) | " + " | ".join(m + "q" for m in MODELS) + " |")
P("|---|---:|---:|---:|---:|" + "---:|" * len(MODELS))
for lo_, hi_ in bins:
    m = (dmin >= lo_) & (dmin < hi_)
    row = f"| {lo_}-{hi_} | {m.sum()} | {rms(Eel[m])*KCAL:.1f} | {rms(np.array([r['mult2']-r['elst'] for r in recs])[m]):.1f} | {rms(np.array([r['mult2']+r['pen_slater_L2']-r['elst'] for r in recs])[m]):.1f} |"
    for k in MODELS:
        em = np.array([float(M[f"{e['name'][:-4]}|{k}q_elst"]) for e in Q])
        row += f" {rms((em-Eel)[m])*KCAL:.1f} |"
    P(row)
P("(kcal/mol, rms of model - exact)")


# ---------------- candidates by distance bin ----------------
P("\n## Selected forms by closest-contact distance: rms error of E_exch in meV/atom (mean signed error in brackets)\n")
S0 = np.zeros((n, 13, 6, 6)); S0[:, :, 0, 0] = np.array([e["Srho_v"] for e in Q])
cands = [("exact whole-molecule S_rho,val: K S^a", "pos", S0), ("iso1q: K (sum S_ij)^a", "pos", Sij("iso1q")), ("iso1q: sum k_zz' S_ij^a", "sop_el", Sij("iso1q")),
         ("spdq: K (sum S_ij)^a", "pos", Sij("spdq")), ("spdq: K sum S_ij^a", "sop", Sij("spdq")), ("spdq: sum k_zz' S_ij^a", "sop_el", Sij("spdq")),
         ("spdq, lambda = 0.96: K sum S_ij", "lin", Sij("spdq", list(LAMS).index(0.96))), ("spdq, lambda = 0.96: sum k_zz' S_ij", "lin_el", Sij("spdq", list(LAMS).index(0.96)))]
bins = [(0, 1.5), (1.5, 1.7), (1.7, 2.0), (2.0, 2.5), (2.5, 9)]
P("| form | parameters | " + " | ".join(f"{a}-{b} A" for a, b in bins) + " |")
P("|---|---:|" + "---:|" * len(bins))
P("| rms E_exch itself | - | " + " | ".join(f"{rms((E*EV*1000/nat)[(dmin>=a)&(dmin<b)]):.0f}" for a, b in bins) + " |")
for lab, form, S in cands:
    p = fit_form(form, S, ok)
    err = (FORMS[form][0](p, S[:, :1], ptype)[:, 0] - E) * EV * 1000 / nat
    P(f"| {lab} | {FORMS[form][1]} | " + " | ".join(f"{rms(err[(dmin>=a)&(dmin<b)]):.1f} ({np.mean(err[(dmin>=a)&(dmin<b)]):+.1f})" for a, b in bins) + " |")
    if form.endswith("_el"):
        res[f"kel|{lab}"] = [float(x) for x in p]
        P(f"|   (k: HH {np.exp(p[0]):.2f}, HC {np.exp(p[1]):.2f}, HO {np.exp(p[2]):.2f}, CC {np.exp(p[3]):.2f}, CO {np.exp(p[4]):.2f}, OO {np.exp(p[5]):.2f} Eh" + (f", a = {p[6]:.3f}" if len(p) > 6 else "") + ") | | | | | | |")
P(f"\nnumber of atom pairs with S_ij < 0 at the reference geometry (of {int((mA[:,:,None]&mB[:,None,:]).sum())}): " + ", ".join(f"{k}: {int((Sij(k)[:,0] < 0).sum())}" for k in ("iso1q", "spq", "spdq", "spd3q", "iso2spdq", "oc1q", "oc2q")))

P("\nRigid-body gradient errors of the same forms, relative rms in % (radial / transverse / torque), all dimers and d_min >= 1.7 A\n")
P("| form | all | d_min >= 1.7 A |")
P("|---|---|---|")
far = dmin >= 1.7
P(f"| reference rms (kcal/mol/A, kcal/mol/rad) | {rms(Gref[:,0])*KCAL/BOHR:.0f} / {rms(Gref[:,1:4])*KCAL/BOHR:.0f} / {rms(Gref[:,4:])*KCAL:.0f} | {rms(Gref[far,0])*KCAL/BOHR:.0f} / {rms(Gref[far,1:4])*KCAL/BOHR:.0f} / {rms(Gref[far,4:])*KCAL:.0f} |")
S0a = np.zeros((n, 13, 6, 6)); S0a[:, :, 0, 0] = np.array([e["Srho"] for e in Q])
for lab, form, S in [("exact whole-molecule S_rho, all electrons: K S^a", "pos", S0a)] + cands:
    p = fit_form(form, S, ok)
    G = gradients(FORMS[form][0](p, S, ptype))
    row = []
    for m in (np.ones(n, bool), far):
        row.append(" / ".join(f"{100*rms(G[m][:, sl] - Gref[m][:, sl])/rms(Gref[m][:, sl]):.0f}" for sl in (slice(0, 1), slice(1, 4), slice(4, 7))))
    P(f"| {lab} | {row[0]} | {row[1]} |")

# ---------------- compact orbital model ----------------
try:
    P("\n## Compact orbital model: one Slater-type function per Boys LMO at its centroid; S2_model = sum_ab <a|b>^2\n")
    P(f"| level | parameters per LMO | orbital fit error % (median) | S2_model/S2_exact: median, scatter factor | alpha | {HEAD} |")
    P(f"|---|---:|---:|---|---:|{SEP}|")
    S2x = np.array([e["S2_v"][0] for e in Q])
    for lev, npar in (("s", 5), ("sp", 8), ("spd", 13), ("at_s", "2/centre"), ("at_sp", "5/centre")):
        O = [np.load(CACHE / f"o_{e['name']}") for e in Q]
        X = np.array([o[f"{lev}_S2"] for o in O])
        S = np.zeros((n, 13, 6, 6)); S[:, :, 0, 0] = X
        ev = run_form("pos", S); res[f"orb|{lev}"] = ev
        ratio = X[ok, 0] / S2x[ok]
        P(f"| LMO {lev} ({np.mean([o[f'{lev}_ncen'] for o in O]):.1f} centres/monomer) | {npar} | {100*np.median([o[f'{lev}_err'] for o in O]):.1f} | {np.median(ratio):.2f}, {np.exp(np.std(np.log(ratio))):.2f} | {ev['par'][1]:.3f} | {fmt(ev)} |")
except FileNotFoundError as ex:
    P("orbital model cache missing:", ex)

open(HERE / "analyse.out", "w").write("\n".join(out) + "\n")
json.dump(res, open(HERE / "results.json", "w"), indent=1)
