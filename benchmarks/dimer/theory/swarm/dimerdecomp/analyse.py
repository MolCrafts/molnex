"""Stage 3: assemble exact pieces and monomer-only model errors, binned by contact distance -> tables.md, results.json.
Run: python -IB analyse.py
"""
import sys, glob, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import least_squares
from common import *
import shapes as sh

MEV = 43.36410  # meV per kcal/mol
DB = [(0, 1.3), (1.3, 1.5), (1.5, 1.7), (1.7, 2.0), (2.0, 2.5), (2.5, 9)]
RB = [(0, 0.8), (0.8, 0.9), (0.9, 1.0), (1.0, 1.2), (1.2, 1.5), (1.5, 9)]
SHAPES = json.loads((HERE / "shapes.json").read_text())
VARIANTS = [k for k in SHAPES if k != "note"]


def geom(d):
    nA = int(d["nA"]); x = d["x"]
    D = np.linalg.norm(x[:nA, None] - x[None, nA:], axis=-1)
    i, j = np.unravel_index(D.argmin(), D.shape)
    return D, "".join(sorted(SYM[int(d["z"][i])] + SYM[int(d["z"][nA + j])]))


def wh_energy(So, epsA, epsB, nA_o, K):
    eps = np.concatenate([epsA[:nA_o], epsB[: So.shape[0] - nA_o]])
    F = K * 0.5 * (eps[:, None] + eps[None]) * So
    F[:nA_o, :nA_o] = np.diag(eps[:nA_o]); F[nA_o:, nA_o:] = np.diag(eps[nA_o:])
    return 2 * np.trace(np.linalg.solve(So, F)) - 2 * eps.sum()


def record(f):
    d = np.load(f); m = np.load(Path(f).with_name("m_" + Path(f).name))
    name = Path(f).name
    D, pair = geom(d)
    nA = int(d["nA"]); nat = len(d["z"])
    r = dict(name=name, sys=int(name[1]), split=name.split("_")[1], dmin=float(D.min()), pair=pair, rho=float(d["rho"]), strong=bool(d["strong"]), nat=nat)
    k = KCAL
    Eint = float(d["EAB"] - d["EA"] - d["EB"])
    EHLi = float(d["EHL"] - d["EA"] - d["EB"])
    r.update(Eint=Eint * k, bsse=float(d["EA"] + d["EB"] - d["EA_cp"] - d["EB_cp"]) * k, elst=float(d["Eelst"]) * k, exch=(EHLi - float(d["Eelst"])) * k,
             rel=(Eint - EHLi) * k, EX=float(d["EX"]) * k, T1=float(d["T1"]) * k, T2=float(d["T2"]) * k,
             ind2=float(d["ind2_A"] + d["ind2_B"]) * k, indinf=float(d["indinf_A"] + d["indinf_B"]) * k)
    r["rel_cp"] = r["rel"] + r["bsse"]
    # --- electrostatics
    for L in range(7):
        r[f"mult{L}"] = float(m["Emult"][L]) * k
    roles = ROLE[nA] + ROLE[nat - nA]
    for v in VARIANTS:
        s = SHAPES[v]
        side = {}
        for tag, sl in (("A", slice(0, nA)), ("B", slice(nA, nat))):
            ro = roles[sl]
            q = m[f"q_{tag}"]
            N = np.array([sh.ZVAL[int(z)] for z in d["z"][sl]]) - q if s["N"] is None else np.array([s["N"][x] for x in ro])
            side[tag] = dict(R=m[f"R_{tag}"], q=q, mu=m[f"mu_{tag}"], theta=m[f"theta_{tag}"], N=N, par=[s["par"][x] for x in ro])
        r[f"pen_{v}"] = sh.pen_energy(s["kind"], None, side["A"], side["B"]) * k
        if v == "slater_L2":
            r["pen_slater_L2_noquad"] = sh.pen_energy(s["kind"], None, side["A"], side["B"], quad=False) * k
    # --- exchange
    Sab, So, Fmo = d["Sab"], d["So"], d["Fmo"]
    nA_o = Sab.shape[0]
    eA, eB = d["epsA"][:nA_o], d["epsB"][: Sab.shape[1]]
    S2 = float((Sab**2).sum())
    S2en = float(-(Sab**2 * eA[:, None] * eB[None] / (eA[:, None] + eB[None])).sum())
    r.update(Srho=float(d["Srho"]), S2=S2, S2en=S2en, ex_rho=8.6 * float(d["Srho"]) * k, ex_S2=0.92 * S2 * k, ex_S2en=2.70 * S2en * k)
    r["ex_WH175"] = wh_energy(So, d["epsA"], d["epsB"], nA_o, 1.75) * k
    r["ex_WH200"] = wh_energy(So, d["epsA"], d["epsB"], nA_o, 2.0) * k
    num = float((Fmo[:nA_o, nA_o:] * Sab).sum()); den = float((0.5 * (eA[:, None] + eB[None]) * Sab**2).sum())
    r["K_eff"] = num / den if abs(den) > 1e-12 else np.nan
    v_ = slice(1, None) if nA == 4 else slice(2, None)  # valence-only K (drop 1s cores: 2 in H2CO, 2 in MeOH)
    ca = 2
    numv = float((Fmo[:nA_o, nA_o:] * Sab)[ca:, 2:].sum()); denv = float((0.5 * (eA[:, None] + eB[None]) * Sab**2)[ca:, 2:].sum())
    r["K_eff_val"] = numv / denv if abs(denv) > 1e-12 else np.nan
    Soi = np.linalg.inv(So)
    I = np.eye(len(So))
    r["T1_check"] = 2 * np.trace((Soi - I) @ Fmo) * k
    F_eps = Fmo.copy(); F_eps[:nA_o, :nA_o] = np.diag(eA); F_eps[nA_o:, nA_o:] = np.diag(eB)
    r["T1_eps"] = 2 * np.trace((Soi - I) @ F_eps) * k  # on-site blocks = bare monomer orbital energies
    Sg = So - I
    r["T1_2nd"] = 2 * np.trace((-Sg + Sg @ Sg) @ Fmo) * k  # through second order in the overlap
    r["trSinv"] = float(np.trace(Soi) - len(So))
    # --- induction models
    for key in ("dist_ex", "dist_m2", "dip_ex", "dip_m2", "mol_ex", "mol_m2", "dist_m0"):
        r["ind_" + key] = float(m[f"ind_{key}_A"] + m[f"ind_{key}_B"]) * k
    return r


def lite_records():
    out = []
    for f in sorted(glob.glob(str(CACHE / "L[15]_*.npz"))):
        d = np.load(f)
        D, pair = geom(d)
        out.append(dict(sys=int(Path(f).name[1]), D=D, z=d["z"], nA=int(d["nA"]), dmin=float(D.min()), rho=float(d["rho"]),
                        exch=float(d["EHL"] - d["EA"] - d["EB"] - d["Eelst"]) * KCAL, Srho=float(d["Srho"]), S2=float((d["Sab"] ** 2).sum())))
    return out


def pair_features(z, nA, D, typed):
    """list of (type key, distance) for all intermolecular atom pairs."""
    nat = len(z)
    roles = ROLE[nA] + ROLE[nat - nA]
    out = []
    for i in range(nA):
        for j in range(nat - nA):
            if typed == "element":
                key = "".join(sorted(SYM[int(z[i])] + SYM[int(z[nA + j])]))
            else:
                key = "|".join(sorted([roles[i], roles[nA + j]]))
            out.append((key, D[i, j]))
    return out


def pairwise_fit(train, test, typed):
    """E_exch ~ sum_ij A_t exp(-b_t r_ij), fitted on train (relative-error loss), evaluated on test."""
    keys = sorted({k for t in train + test for k, _ in pair_features(t["z"], t["nA"], t["D"], typed)})
    idx = {k: n for n, k in enumerate(keys)}
    def design(recs):
        return [(np.array([idx[k] for k, _ in pf]), np.array([r for _, r in pf])) for pf in (pair_features(t["z"], t["nA"], t["D"], typed) for t in recs)]
    dtr, dte = design(train), design(test)
    ytr = np.array([t["exch"] for t in train]); yte = np.array([t["exch"] for t in test])
    def pred(x, ds):
        lnA, b = x[: len(keys)], x[len(keys):]
        return np.array([np.exp(lnA[i] - b[i] * r).sum() for i, r in ds])
    def res(x):
        return (pred(x, dtr) - ytr) / (np.abs(ytr) + 1.0)
    x0 = np.concatenate([np.full(len(keys), np.log(2e4)), np.full(len(keys), 3.5)])
    sol = least_squares(res, x0, bounds=(np.concatenate([np.full(len(keys), -5.0), np.full(len(keys), 1.0)]), np.concatenate([np.full(len(keys), 25.0), np.full(len(keys), 9.0)])))
    return pred(sol.x, dte), pred(sol.x, dtr), ytr, {k: (float(np.exp(sol.x[i])), float(sol.x[len(keys) + i])) for k, i in idx.items()}


def rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt((v**2).mean())) if len(v) else np.nan


def table(recs, bins, key, cols, title, fmt="%.2f", stat="rms"):
    """cols: list of (header, function(record)->value). stat: 'rms', 'mean' or 'both' (mean/rms)."""
    lines = [f"\n**{title}**\n", "| " + ("d_min (Å)" if key == "dmin" else "ρ") + " | n | " + " | ".join(h for h, _ in cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for a, b in bins + [(0, 99)]:
        sel = [r for r in recs if a <= r[key] < b]
        if not sel:
            continue
        lab = "all" if (a, b) == (0, 99) else (f"<{b}" if a == 0 else (f"≥{a}" if b >= 9 else f"{a}–{b}"))
        cells = []
        for _, fn in cols:
            v = np.array([fn(r) for r in sel], float)
            if stat == "rms":
                cells.append(fmt % rms(v))
            elif stat == "mean":
                cells.append(fmt % v.mean())
            else:
                cells.append((fmt + " / " + fmt) % (v.mean(), rms(v)))
        lines.append(f"| {lab} | {len(sel)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    cache = HERE / "records.json"
    files = sorted(glob.glob(str(CACHE / "s[15]_*.npz")))
    recs = [record(f) for f in files]
    lite = lite_records()
    out = []
    P = out.append
    P(f"# Tables (generated by analyse.py)\n\n{len(recs)} dimers with all pieces ({sum(r['sys']==1 for r in recs)} system 1, {sum(r['sys']==5 for r in recs)} system 5); {len(lite)} extra train dimers with frozen-density pieces only.")
    P("Energies in kcal/mol unless stated. 'mean / rms' = signed mean and root-mean-square over the bin. 1 kcal/mol per dimer = 4.34 (system 1, 10 atoms) or 3.61 (system 5, 12 atoms) meV/atom.")
    # pairwise fits (per system)
    for s in (1, 5):
        tr = [t for t in lite if t["sys"] == s]
        te_r = [r for r in recs if r["sys"] == s]
        te = []
        for r in te_r:
            d = np.load(CACHE / r["name"])
            te.append(dict(z=d["z"], nA=int(d["nA"]), D=geom(d)[0], exch=r["exch"]))
        for typed in ("element", "role"):
            if len(tr) < 50:
                continue
            p, ptr, ytr, par = pairwise_fit(tr, te, typed)
            for r, v in zip(te_r, p):
                r[f"ex_pair_{typed}"] = float(v)
            print(f"pairwise {typed} sys {s}: n_train {len(tr)} params {2*len(par)} train rms {rms(ptr-ytr):.2f} rel {rms((ptr-ytr)/(np.abs(ytr)+1)):.3f}")
    # diagnostic power laws (fitted to dimer energies: NOT monomer-only)
    ok = [r for r in recs if r["exch"] > 0.05]
    for nm, key in (("rho", "Srho"), ("S2", "S2")):
        X = np.log([r[key] for r in ok]); Y = np.log([r["exch"] / KCAL for r in ok])
        A = np.polyfit(X, Y, 1)
        print(f"diagnostic fit ln E_exch = {A[0]:.3f} ln {key} + ln {np.exp(A[1]):.3f} Eh ; rms ln-residual {rms(Y - np.polyval(A, X)):.3f}")
        for r in recs:
            r[f"ex_fit_{nm}"] = float(np.exp(A[1]) * r[key] ** A[0] * KCAL)
        res_fit = dict(alpha=float(A[0]), K=float(np.exp(A[1])), rms_ln=rms(Y - np.polyval(A, X)))
        P(f"\nDiagnostic (fitted to these dimer energies, not monomer-only): E_exch = {res_fit['K']:.3f} Eh × {key}^{res_fit['alpha']:.3f}, rms scatter of ln E = {res_fit['rms_ln']:.3f} (factor {np.exp(res_fit['rms_ln']):.2f}).")
    json.dump(recs, open(cache, "w"), indent=0, default=float)

    per_atom = lambda fn: (lambda r: fn(r) * MEV / r["nat"])
    for key, bins in (("dmin", DB), ("rho", RB)):
        P(f"\n\n## Binned by {'closest intermolecular atom–atom distance d_min' if key=='dmin' else 'benchmark contact ratio ρ'}")
        for s in (1, 5):
            rs = [r for r in recs if r["sys"] == s]
            P(table(rs, bins, key, [("⟨d_min⟩", lambda r: r["dmin"]), ("E_int", lambda r: r["Eint"]), ("E_elst", lambda r: r["elst"]), ("E_exch", lambda r: r["exch"]),
                                    ("E_pol+ct", lambda r: r["rel"]), ("BSSE", lambda r: r["bsse"]), ("E_pol+ct (CP)", lambda r: r["rel_cp"])],
                    f"T1-{key}-{s}. System {s}: exact pieces, mean (kcal/mol)", stat="mean"))
            P(table(rs, bins, key, [("E_int", per_atom(lambda r: r["Eint"])), ("E_elst", per_atom(lambda r: r["elst"])), ("E_exch", per_atom(lambda r: r["exch"])),
                                    ("E_pol+ct", per_atom(lambda r: r["rel"])), ("BSSE", per_atom(lambda r: r["bsse"]))],
                    f"T1b-{key}-{s}. System {s}: exact pieces, rms size (meV/atom)", fmt="%.1f"))
        P(table(recs, bins, key, [(f"l≤{L}", (lambda L: lambda r: r[f"mult{L}"] - r["elst"])(L)) for L in (0, 1, 2, 3, 4, 6)] + [("|E_elst| rms", lambda r: r["elst"])],
                f"T2-{key}. Electrostatics: point-multipole error E_mult(l≤L) − E_elst, both systems, mean / rms (kcal/mol)", stat="both"))
        P(table(recs, bins, key, [("l≤2", lambda r: r["mult2"] - r["elst"]), ("l≤4", lambda r: r["mult4"] - r["elst"])] +
                [(v, (lambda v: lambda r: r[f"mult{SHAPES[v]['Lm']}"] + r[f"pen_{v}"] - r["elst"])(v)) for v in VARIANTS] +
                [("slater_L2, no Θ·χ", lambda r: r["mult2"] + r["pen_slater_L2_noquad"] - r["elst"])],
                f"T3-{key}. Electrostatics with monomer-fitted penetration shapes: error vs exact E_elst, mean / rms (kcal/mol)", stat="both"))
        P(table(recs, bins, key, [("E_exch", lambda r: r["exch"]), ("E_X (exchange integral)", lambda r: r["EX"]), ("T1 = Tr ΔD·F⁰", lambda r: r["T1"]), ("T2 = ½Tr ΔD·G[ΔD]", lambda r: r["T2"]),
                                  ("T1 beyond 2nd order in S", lambda r: r["T1"] - r["T1_2nd"])],
                f"T4-{key}. Heitler–London exchange-repulsion and its exact split, mean (kcal/mol)", stat="mean"))
        cols = [("8.6·S_ρ", lambda r: r["ex_rho"] - r["exch"]), ("0.92·S²", lambda r: r["ex_S2"] - r["exch"]), ("2.70·S²_en", lambda r: r["ex_S2en"] - r["exch"]),
                ("WH K=1.75", lambda r: r["ex_WH175"] - r["exch"]), ("WH K=2", lambda r: r["ex_WH200"] - r["exch"]),
                ("T1 only", lambda r: r["T1"] - r["exch"]), ("T1+E_X", lambda r: r["T1"] + r["EX"] - r["exch"]), ("T1(ε on-site)+E_X", lambda r: r["T1_eps"] + r["EX"] - r["exch"]),
                ("T1(2nd order)+E_X", lambda r: r["T1_2nd"] + r["EX"] - r["exch"])]
        P(table(recs, bins, key, cols, f"T5-{key}. Exchange-repulsion models: error vs exact E_exch, mean / rms (kcal/mol)", stat="both"))
        cols = [("K·S_ρ^α (fit)", lambda r: r["ex_fit_rho"] - r["exch"]), ("K·(S²)^α (fit)", lambda r: r["ex_fit_S2"] - r["exch"])]
        if "ex_pair_element" in recs[0]:
            cols += [("pairwise, element types", lambda r: r["ex_pair_element"] - r["exch"]), ("pairwise, role types", lambda r: r["ex_pair_role"] - r["exch"]),
                     ("pairwise role, relative", lambda r: (r["ex_pair_role"] - r["exch"]) / (abs(r["exch"]) + 1))]
        P(table(recs, bins, key, cols, f"T6-{key}. Forms FITTED to dimer E_exch (diagnostic only): error on the analysed dimers, mean / rms (kcal/mol; last column relative, |E|+1 denominator)", stat="both"))
        cols = [("E_pol+ct", lambda r: r["rel"]), ("E_pol+ct (CP)", lambda r: r["rel_cp"]), ("ind 2nd order, exact partner field, no exchange", lambda r: r["ind2"]),
                ("same, infinite order", lambda r: r["indinf"]), ("distributed α, exact field", lambda r: r["ind_dist_ex"]), ("distributed α, l≤2 field", lambda r: r["ind_dist_m2"]),
                ("atomic dipole α only, l≤2 field", lambda r: r["ind_dip_m2"]), ("molecular α, l≤2 field", lambda r: r["ind_mol_m2"])]
        P(table(recs, bins, key, cols, f"T7-{key}. Relaxation and induction models, mean (kcal/mol)", stat="mean"))
        cols = [("dist α (l≤2 field) − E_pol+ct", lambda r: r["ind_dist_m2"] - r["rel"]), ("dist α (l≤2 field) − E_pol+ct(CP)", lambda r: r["ind_dist_m2"] - r["rel_cp"]),
                ("mol α − E_pol+ct(CP)", lambda r: r["ind_mol_m2"] - r["rel_cp"]), ("zero − E_pol+ct(CP)", lambda r: -r["rel_cp"]), ("zero − E_pol+ct", lambda r: -r["rel"])]
        P(table(recs, bins, key, cols, f"T8-{key}. Induction model error, mean / rms (kcal/mol)", stat="both"))
        best = "slater_L2"
        elm = lambda r: r["mult2"] + r[f"pen_{best}"]
        cols = [("E_int", lambda r: r["Eint"]),
                ("R0: − multipoles l≤2", lambda r: r["Eint"] - r["mult2"]),
                ("R1: − (multipoles + penetration)", lambda r: r["Eint"] - elm(r)),
                ("R2: R1 − 0.92·S²", lambda r: r["Eint"] - elm(r) - r["ex_S2"]),
                ("R3: R2 − induction", lambda r: r["Eint"] - elm(r) - r["ex_S2"] - r["ind_dist_m2"]),
                ("R4: exact elst+exch given, − induction", lambda r: r["rel"] - r["ind_dist_m2"]),
                ("R5: exact elst, 0.92·S², induction", lambda r: r["Eint"] - r["elst"] - r["ex_S2"] - r["ind_dist_m2"]),
                ("R6: as R3 but K·S_ρ^α fitted to dimers", lambda r: r["Eint"] - elm(r) - r["ex_fit_rho"] - r["ind_dist_m2"]),
                ("BSSE alone", lambda r: r["bsse"])]
        P(table(recs, bins, key, cols, f"T9-{key}. Remainder left for a learned short-range term, rms (kcal/mol per dimer)", stat="rms"))
        P(table(recs, bins, key, [(h, per_atom(fn)) for h, fn in cols], f"T9b-{key}. Same, rms in meV/atom (benchmark best model: 4–5 meV/atom)", fmt="%.1f", stat="rms"))
    # dev-only summary (the benchmark's own distribution)
    dev = [r for r in recs if r["split"] == "dev"]
    P("\n\n## Dev-split frames only (original benchmark distance distribution, evenly thinned)")
    P(table(dev, [], "dmin", [(h, per_atom(fn)) for h, fn in cols], "T10. Remainders on dev frames, rms meV/atom", fmt="%.1f", stat="rms"))
    P(table(dev, [], "dmin", cols, "T10b. Remainders on dev frames, rms kcal/mol", stat="rms"))
    med = lambda fn: float(np.median([abs(fn(r)) * MEV / r["nat"] for r in dev]))
    P("\n**T10c. Dev frames: median |remainder|, meV/atom**\n\n| " + " | ".join(h for h, _ in cols) + " |\n|" + "---:|" * len(cols) + "\n| " + " | ".join("%.1f" % med(fn) for _, fn in cols) + " |")
    P(f"\nSample composition: dev {sum(r['split']=='dev' for r in recs)}, stress {sum(r['split']=='stress' for r in recs)}; strong-deformation flag set on {sum(r['strong'] for r in recs)}. Closest-pair types: " + ", ".join(f"{p} {sum(r['pair']==p for r in recs)}" for p in sorted({r['pair'] for r in recs})) + ".")
    # K_eff statistics
    ke = np.array([r["K_eff_val"] for r in recs if r["exch"] > 0.5]); ka = np.array([r["K_eff"] for r in recs if r["exch"] > 0.5])
    P(f"\nEffective Wolfsberg–Helmholz constant K_eff = Σ F⁰_ab S_ab / Σ ½(ε_a+ε_b) S_ab² over dimers with E_exch > 0.5 kcal/mol: all orbitals median {np.median(ka):.2f} (5–95%: {np.percentile(ka,5):.2f}–{np.percentile(ka,95):.2f}); valence only median {np.median(ke):.2f} ({np.percentile(ke,5):.2f}–{np.percentile(ke,95):.2f}).")
    P(f"\nCheck: max |T1 − 2Tr[(S⁻¹−1)F⁰]| = {max(abs(r['T1']-r['T1_check']) for r in recs):.2e} kcal/mol.")
    (HERE / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
