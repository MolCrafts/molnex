"""Is the bond-resolved energy still a lower bound of exact tight binding?  (It is >= the shared-mu pinch by construction.)"""
import numpy as np
from core import *
rng = np.random.default_rng(3)
viol = 0; worst = -np.inf; gaps = []; tot = 0
for trial in range(200):
    n = int(rng.integers(3, 8)) * 2
    eps = rng.normal(size=n) * rng.choice([0.0, 0.5, 2.0])
    hop = {(k, k + 1): [[-abs(rng.normal(1.5, 0.5)) - 0.2]] for k in range(n - 1)}
    for _ in range(int(rng.integers(0, 3))):           # a few extra bonds: branches and rings
        i, j = sorted(rng.choice(n, 2, replace=False))
        if j - i > 1: hop[(i, j)] = [[-abs(rng.normal(1.0, 0.5)) - 0.1]]
    tb = TB(np.zeros((n, 3)), [[[e]] for e in eps], hop, np.ones(n))
    Ee = Exact(tb).band(tb.zeroV())[0]; Ep = Pinch(tb).band(tb.zeroV())[0]
    f = BondPinch(tb, eta=1e-3); Eb = f.band(tb.zeroV())[0]
    if f.res > 1e-7: continue
    tot += 1; viol += Eb > Ee + 1e-8; worst = max(worst, Eb - Ee); gaps.append(((Ee - Ep) / n, (Ee - Eb) / n))
    assert Eb >= Ep - 1e-7
g = np.array(gaps)
print("random one-orbital graphs (%d cases): bond-resolved > exact in %d cases, worst excess %.3f eV; mean (exact-pinch)/atom %.4f, mean (exact-bond)/atom %.4f" % (tot, viol, worst, g[:, 0].mean(), g[:, 1].mean()))
print("toy sp molecules, E - E_exact (eV):  pinch | bond(share) | bond(own lone channel)")
for name, tb in (("HF", hf()), ("H2O", water()), ("C2H4", ethylene()), ("C3H8", alkane(3))):
    Ee = Exact(tb).band(tb.zeroV())[0]
    print("   %-5s %+.3f | %+.3f | %+.3f" % (name, Pinch(tb).band(tb.zeroV())[0] - Ee, BondPinch(tb).band(tb.zeroV())[0] - Ee, BondPinch(tb, lone="own").band(tb.zeroV())[0] - Ee))
