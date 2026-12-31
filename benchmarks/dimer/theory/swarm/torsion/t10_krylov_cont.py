"""Is the Krylov-2 (on M) functional continuous in the twist angle? Toy ethylene, fixed mu=-9.0 (mid-gap) and canonical."""
import numpy as np
from lib import *
for phi in (0.0, 0.01, 0.1, 1.0, 5.0, 15.0, 30.0):
    H, at = ethylene(phi); X = H + 9.0 * np.eye(12); w = np.linalg.eigvalsh(H)
    print("phi=%5.2f levels %.3f %.3f | Tr|X| %.5f  Kry2 %.5f  Kry3 %.5f | per-block Kry2: %s | canonical Kry2 %.5f mu %.4f" % (phi, w[5], w[6], np.abs(np.linalg.eigvalsh(X)).sum(), krylov2(X, at), krylov2(X, at, 3),
          " ".join("%.4f" % krylov2(X, [b]) for b in at), *canonical(H, 6, lambda Y: krylov2(Y, at))))
