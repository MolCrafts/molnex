import numpy as np
from lib import *
def pyr2(): H = pyridine(0.5); H[2,2] = -0.5; return H
mols = [("butadiene", chain(4)), ("hexatriene", chain(6)), ("C12 chain", chain(12)), ("C12 dimerised .1", chain(12, .1)), ("naphthalene", naphthalene()), ("azulene", azulene()),
        ("pentalene", pentalene()), ("fulvene", fulvene()), ("styrene", styrene()), ("biphenyl 0", biphenyl(0)), ("pyridine h=0.5", pyridine(0.5)), ("pyridine h=1.5", pyridine(1.5))]
Ts = [0, 1, 2, 3, 4, 6, 8, 12, None]
print("BZ with exact zeta loop factor, error E_BZ - E_exact vs cavity depth T (None = converged)")
print(f"{'system':17s} {'exact':>9s} " + " ".join(f"{'T='+str(T):>8s}" for T in Ts))
for name, H in mols:
    E, mu, gap = exact(H)
    print(f"{name:17s} {E:9.4f} " + " ".join(f"{energy(H, mu=mu, ny=64, T=T)-E:8.4f}" for T in Ts))
