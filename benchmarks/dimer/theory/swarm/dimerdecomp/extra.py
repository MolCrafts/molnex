"""Small extra statistics from records.json (no QM). Run: python -IB extra.py"""
import json
import numpy as np
r = [x for x in json.load(open(__file__.replace("extra.py", "records.json"))) if x["exch"] > 0.5]
g = lambda k: np.array([x[k] for x in r])
ks = 1.75 + (g("exch") - g("ex_WH175")) / (g("ex_WH200") - g("ex_WH175")) * 0.25
p = lambda v: "median %.2f (5-95%%: %.2f to %.2f)" % (np.median(v), np.percentile(v, 5), np.percentile(v, 95))
print(len(r), "dimers with E_exch > 0.5 kcal/mol")
print("K that makes the Wolfsberg-Helmholz one-electron model equal E_exch:", p(ks))
print("T1/E_exch", p(g("T1") / g("exch")))
print("E_X/E_exch", p(g("EX") / g("exch")))
print("T2/E_exch", p(g("T2") / g("exch")))
print("(T1-T1_2nd)/T1", p((g("T1") - g("T1_2nd")) / g("T1")))
for lo, hi in ((0.5, 10), (10, 50), (50, 1000)):
    m = (g("exch") >= lo) & (g("exch") < hi)
    print(f"E_exch in [{lo},{hi}) n={m.sum()}: rel. error 8.6*Srho {np.mean((g('ex_rho')/g('exch')-1)[m]):+.2f} +- {np.std((g('ex_rho')/g('exch'))[m]):.2f};"
          f" 0.92*S2 {np.mean((g('ex_S2')/g('exch')-1)[m]):+.2f} +- {np.std((g('ex_S2')/g('exch'))[m]):.2f}; K*: {np.median(ks[m]):.2f}; beyond-2nd/T1 {np.median(((g('T1')-g('T1_2nd'))/g('T1'))[m]):.3f}")
a = json.load(open(__file__.replace("extra.py", "records.json")))
far = [x for x in a if x["dmin"] >= 2.5]
print("d_min>=2.5: n", len(far), "rms E_pol+ct", np.sqrt(np.mean([x["rel"]**2 for x in far])), "rms BSSE", np.sqrt(np.mean([x["bsse"]**2 for x in far])),
      "rms CP-corrected", np.sqrt(np.mean([x["rel_cp"]**2 for x in far])), "rms ind2", np.sqrt(np.mean([x["ind2"]**2 for x in far])),
      "rms (dist model - ind2)", np.sqrt(np.mean([(x["ind_dist_m2"]-x["ind2"])**2 for x in far])))
mid = [x for x in a if 2.0 <= x["dmin"] < 2.5]
print("2.0-2.5: rms (dist model - ind2)", np.sqrt(np.mean([(x["ind_dist_m2"]-x["ind2"])**2 for x in mid])), "rms ind2", np.sqrt(np.mean([x["ind2"]**2 for x in mid])))
print("max |Eint - label| kcal/mol:", max(abs(x["Eint"] - 0) for x in a) and "see quick.py")
print("\nOne-parameter diagnostic: Wolfsberg-Helmholz with K=1.40 (K chosen on these dimers), error vs E_exch, kcal/mol")
for lo, hi in ((0, 1.3), (1.3, 1.5), (1.5, 1.7), (1.7, 2.0), (2.0, 2.5), (2.5, 9)):
    s = [x for x in a if lo <= x["dmin"] < hi]
    e = np.array([x["ex_WH175"] + (1.40 - 1.75) / 0.25 * (x["ex_WH200"] - x["ex_WH175"]) - x["exch"] for x in s])
    print(f"d_min {lo}-{hi}: n {len(s)} mean {e.mean():+.2f} rms {np.sqrt((e**2).mean()):.2f}  (rms E_exch {np.sqrt(np.mean([x['exch']**2 for x in s])):.1f})")
