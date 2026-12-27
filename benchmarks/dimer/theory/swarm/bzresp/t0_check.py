"""Sanity: scalar closure, exactness on trees, analytic PE vs finite differences."""
import numpy as np, time
from lib import *
np.set_printoptions(precision=5, suppress=True, linewidth=200)
# scalar closure vs closed form
y, w = nodes(40); z = 1j * y; a = (z - 0.3)[:, None, None]; S = 2.2
g = closure(a, np.array([[np.sqrt(S)]]))[:, 0, 0]; sq = np.sqrt(a[:, 0, 0] ** 2 - 4 * S); g1 = 2 / (a[:, 0, 0] + sq); g2 = 2 / (a[:, 0, 0] - sq)
print("scalar closure vs closed form:", np.abs(g - np.where(np.abs(g1) < np.abs(g2), g1, g2)).max())
rng = np.random.default_rng(0)
for name, tb in (("HF", core.hf()), ("water", core.water()), ("ethylene", core.ethylene()), ("propane", core.alkane(3)), ("chain8", core.chain(8))):
    ho, lu, mu = exact_info(tb); ex = core.Exact(tb)
    V = [0.3 * (lambda m: m + m.T)(rng.normal(size=(d, d))) for d in tb.dims]
    Eex, Pex = ex.band(V)
    for ny in (48, 96, 160):
        b = MBZ.from_tb(tb, mu, ny=ny); r = b.run(V, None)
        print("%-9s ny=%3d  E_conv-E_exact %.2e  max|P-Pexact| %.2e  sweeps %d" % (name, ny, r["E"] - Eex, max(np.abs(p - q).max() for p, q in zip(r["PG"], Pex)), b.nsweep))
    b = MBZ.from_tb(tb, mu)
    for T in (0, 1, 2):
        t0 = time.time(); r = b.run(V, T); dt = time.time() - t0; err = 0; h = 1e-4
        for i in range(tb.na):
            d = tb.dims[i]
            for p in range(d):
                for q in range(p, d):
                    dV = np.zeros((d, d)); dV[p, q] = dV[q, p] = 1.0
                    Vp = [v + h * dV if k == i else v for k, v in enumerate(V)]; Vm = [v - h * dV if k == i else v for k, v in enumerate(V)]
                    fd = (b.energy(Vp, T) - b.energy(Vm, T)) / (2 * h)
                    an = 2 * np.sum(r["PE"][i] * dV)
                    err = max(err, abs(fd - an))
        print("   T=%d  E-E_exact %+.5f   max|PE - FD| %.1e   max|PG-PE| %.4f   (%.3fs/grad)" % (T, r["E"] - Eex, err, max(np.abs(p - q).max() for p, q in zip(r["PG"], r["PE"])), dt))
