import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import *
rows = []
for f in sorted(glob.glob(str(CACHE / "s[15]_*.npz"))):
    d = np.load(f)
    nA = int(d["nA"]); x = d["x"]
    D = np.linalg.norm(x[:nA, None] - x[None, nA:], axis=-1)
    i, j = np.unravel_index(D.argmin(), D.shape)
    pair = "".join(sorted(SYM[int(d["z"][i])] + SYM[int(d["z"][nA + j])]))
    Eint = d["EAB"] - d["EA"] - d["EB"]
    Ecp = d["EAB"] - d["EA_cp"] - d["EB_cp"]
    EHLint = d["EHL"] - d["EA"] - d["EB"]
    rows.append(dict(f=Path(f).name, sys=int(Path(f).name[1]), split=Path(f).name.split("_")[1], dmin=D.min(), pair=pair, rho=float(d["rho"]),
                     conv=d["conv"].all() and bool(d["indinf_conv_A"]) and bool(d["indinf_conv_B"]),
                     lab=float(d["EI_label_eV"]) / EV * KCAL, Eint=Eint * KCAL, bsse=(Ecp - Eint) * KCAL, elst=d["Eelst"] * KCAL,
                     exch=(EHLint - d["Eelst"]) * KCAL, rel=(Eint - EHLint) * KCAL, EX=d["EX"] * KCAL, T1=d["T1"] * KCAL, T2=d["T2"] * KCAL,
                     ind2=(d["ind2_A"] + d["ind2_B"]) * KCAL, indinf=(d["indinf_A"] + d["indinf_B"]) * KCAL, Srho=float(d["Srho"]),
                     S2=float((d["Sab"] ** 2).sum()), strong=bool(d["strong"])))
import json
print(len(rows), "unconverged", [r["f"] for r in rows if not r["conv"]])
print("max |Eint-label|", max(abs(r["Eint"] - r["lab"]) for r in rows))
print("check exch = EX+T1+T2:", max(abs(r["exch"] - r["EX"] - r["T1"] - r["T2"]) for r in rows))
rows.sort(key=lambda r: r["dmin"])
for r in rows[::6]:
    print("%d %-6s %5.2f %s rho %.2f s%d | Eint %8.2f bsse %6.2f elst %8.2f exch %8.2f rel %8.2f | EX %8.2f T1 %8.2f T2 %7.2f | ind2 %8.2f inf %8.2f | Srho %.4f S2 %.4f" % (
        r["sys"], r["split"], r["dmin"], r["pair"], r["rho"], r["strong"], r["Eint"], r["bsse"], r["elst"], r["exch"], r["rel"], r["EX"], r["T1"], r["T2"], r["ind2"], r["indinf"], r["Srho"], r["S2"]))
