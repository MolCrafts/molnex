import numpy as np
from lib import *
PY=None
rng = np.random.default_rng(0)
print("identity det(z-X) = Z_BP * det(I-R), random weights/onsite, z = 0.3i, 1.1i")
for name, H in [("C6", ring(6)), ("naph", naphthalene()), ("azulene", azulene()), ("fulvene", fulvene()), ("biphenyl30", biphenyl(30))]:
    H = H*rng.uniform(0.5, 1.5, H.shape); H = (H+H.T)/2; H[np.diag_indices(len(H))] = rng.normal(0, .3, len(H))
    b = BZ(H); z = np.array([0.3j, 1.1j, 0.2+0.7j]); g = b.messages(z)
    lhs = np.array([np.linalg.slogdet(zz*np.eye(len(H))-H) for zz in z]); lhs = np.log(lhs[:,0])+lhs[:,1]
    rhs = b.bethe(g, z) + len(H)*np.log(z) + b.zeta_exact(g)
    d = np.exp(lhs-rhs)-1
    print(f"{name:11s} max|ratio-1| = {np.abs(d).max():.2e}")
print("\nquadrature check Tr|X|, ny nodes (exact zeta)")
for name, H in [("C6", ring(6)), ("C4", ring(4)), ("naph", naphthalene())]:
    print(name, trabs_exact(H), [round(trabs(H, ny=n),5) for n in (12, 24, 48, 100, 200, 400)])
