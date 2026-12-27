"""Share-optimised bound with overlapping cluster families on pi systems (mu=0), per spin. bond = bonded pairs; nbh = atom + its neighbours."""
import numpy as np
from lib import *
from t1_pi_sys import systems
print("%-18s %8s %8s %8s %8s %8s" % ("system", "exact", "atom", "star*", "bond*", "nbh*"))
for name, H in systems():
    n = len(H); at = [[i] for i in range(n)]; ex = -0.5 * np.abs(np.linalg.eigvalsh(H)).sum()
    bo = [[i, j] for i in range(n) for j in range(i + 1, n) if H[i, j] != 0] + at
    nb = [sorted({i} | {j for j in range(n) if H[i, j] != 0}) for i in range(n)]
    print("%-18s %8.4f %8.4f %8.4f %8.4f %8.4f" % (name, ex, -0.5 * atom_level(H, at), -0.5 * share_min(H, at)[0], -0.5 * share_min(H, bo)[0], -0.5 * share_min(H, nb)[0]))
