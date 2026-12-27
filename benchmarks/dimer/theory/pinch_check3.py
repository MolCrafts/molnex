"""Twisted toy ethylene (two H per C): does the atom-pinched functional, with and without the
block-pair correction, follow the exact tight-binding torsion profile? Linear algebra only."""
import numpy as np
from pinch_check2 import canonical, sk

def ethylene(phi, es=-17.5, ep=-9.0, eh=-13.6, a=-6.5, b=-6.2, cc=(-5.0, 4.7, 5.5, -1.55)):  # Harrison-like, eV
    t = np.radians(120.0); H = np.zeros((12, 12)); H[0, 0] = H[4, 4] = es
    for o in (1, 2, 3, 5, 6, 7): H[o, o] = ep
    B = sk(np.array([0, 0, 1.0]), *cc); H[:4, 4:8] = B; H[4:8, :4] = B.T
    for c, sgn, off in ((0, -1, 0.0), (1, 1, phi)):
        for k in range(2):
            az = np.radians(180 * k + off); e = np.array([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), -sgn * np.cos(t)])
            j = 8 + 2 * c + k; v = np.r_[a, b * e]; H[4 * c:4 * c + 4, j] = v; H[j, 4 * c:4 * c + 4] = v; H[j, j] = eh
    return H, [[0, 1, 2, 3], [4, 5, 6, 7]] + [[i] for i in range(8, 12)]
ref = None
print("phi   exact      atom level  + pair correction   (relative to planar)   gap")
for phi in (0.0, 15, 30, 45, 60, 75, 90):
    H, bl = ethylene(phi); w = np.linalg.eigvalsh(H); ex = w[:6].sum(); e0 = canonical(H, bl, 6, 0)[0]; e2 = canonical(H, bl, 6, 1)[0]
    if ref is None: ref = (ex, e0, e2); print("absolute planar: %.4f %.4f %.4f" % ref)
    print("phi=%4.0f  %+.5f  %+.5f  %+.5f   %.3f" % (phi, ex - ref[0], e0 - ref[1], e2 - ref[2], w[6] - w[5]))
print("merged C=C block (8x8) + 4 H: exact | block level | + pair correction")
ref = None
for phi in (0.0, 30, 60, 90):
    H, _ = ethylene(phi); bl = [list(range(8))] + [[i] for i in range(8, 12)]; ex = np.linalg.eigvalsh(H)[:6].sum()
    e0 = canonical(H, bl, 6, 0)[0]; e2 = canonical(H, bl, 6, 1)[0]
    if ref is None: ref = (ex, e0, e2); print("absolute planar: %.4f %.4f %.4f" % ref)
    print("bond phi=%4.0f  %+.5f  %+.5f  %+.5f" % (phi, ex - ref[0], e0 - ref[1], e2 - ref[2]))
