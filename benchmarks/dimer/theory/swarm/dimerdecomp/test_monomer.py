import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, glob
from common import *
from monomer import *
f = sorted(glob.glob(str(CACHE / "s5_dev_*.npz")))
ds = [np.load(x) for x in f[:40]]
d = max(ds, key=lambda d: dmin_of(d["x"][None], int(d["nA"]))[0])
z, x, nA = d["z"], d["x"], int(d["nA"])
print("dmin", dmin_of(x[None], nA))
mA, mB = build(z[:nA], x[:nA]), build(z[nA:], x[nA:])
fA = rhf(mA)
print("mo match", abs(abs(fA.mo_coeff) - abs(d["moA"])).max())
A = analyse(mA, d["moA"], d["epsA"]); B = analyse(mB, d["moB"], d["epsB"])
print("charges", A["q"].round(3), A["q"].sum())
# check 1: L=0 energy vs direct Coulomb
RR = np.linalg.norm(A["R"][:, None] - B["R"][None], axis=-1)
print("L0", mult_energy(A, B, 0), (A["q"][:, None] * B["q"][None] / RR).sum())
for L in (0, 1, 2, 3, 4, 5, 6):
    print(L, "Emult kcal", mult_energy(A, B, L) * KCAL, "sym", mult_energy(B, A, L) * KCAL, "exact", float(d["Eelst"]) * KCAL)
# check 2: polarizability vs finite field
from pyscf import scf
print("alpha_mol\n", A["alpha_mol"].round(4))
n = mA.natm
al = A["alpha"].reshape(n, 4, n, 4)
R = A["R"]
# x operator = sum_i [O_ix + X_i O_i0]
tot = np.zeros((3, 3))
for a in range(3):
    for b in range(3):
        tot[a, b] = (al[:, 1 + a, :, 1 + b].sum() + (R[:, a, None] * al[:, 0, :, 1 + b]).sum() + (al[:, 1 + a, :, 0] * R[None, :, b]).sum()
                     + (R[:, a, None] * al[:, 0, :, 0] * R[None, :, b]).sum())
print("from distributed\n", tot.round(4))
h0 = fA.get_hcore(); r = mA.intor("int1e_r"); F = 0.002
e = [rhf(mA, dm0=fA.make_rdm1(), hcore=h0 + s * F * r[0]).e_tot for s in (1, -1)]
print("finite field axx", -(e[0] + e[1] - 2 * fA.e_tot) / F**2, "charge sum rule", abs(al[:, 0].sum(0)).max())
