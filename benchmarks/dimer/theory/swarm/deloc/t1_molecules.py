import numpy as np
from lib import *
mols = [("ethylene", chain(2)), ("butadiene", chain(4)), ("hexatriene", chain(6)), ("benzene", ring(6)), ("cyclobutadiene", ring(4)), ("C8 ring", ring(8)),
        ("C4 + C4", two(ring(4), ring(4))), ("C10 ring", ring(10)), ("naphthalene", naphthalene()), ("azulene", azulene()),
        ("pentalene", pentalene()), ("fulvene", fulvene()), ("styrene", styrene()),
        ("biphenyl 0", biphenyl(0)), ("biphenyl 30", biphenyl(30)), ("biphenyl 60", biphenyl(60)), ("biphenyl 90", biphenyl(90)),
        ("pyridine h=0.5", pyridine(0.5)), ("pyridine h=1.5", pyridine(1.5)), ("pyrimidine-like", (lambda H: (H.__setitem__((2,2),-0.5), H)[1])(pyridine(0.5)))]
print("Energies 2*sum(eps_occ), units |beta|, mu = exact mid-gap.  Full BP fixed point.")
print(f"{'system':17s} {'exact':>9s} {'gap':>6s} {'tree':>9s} {'+faces':>9s} {'+allcyc':>9s} {'+zeta':>9s} | T=0: {'tree':>8s} {'+cyc':>8s} {'+zeta':>8s} | T=2: {'+cyc':>8s} {'+zeta':>8s}")
for name, H in mols:
    E, mu, gap = exact(H); b = BZ(H, mu); cyc = b.cycles(); lmin = max(len(c) for c in cyc) if cyc else 0
    faces = [c for c in cyc if len(c) < lmin or len(cyc) <= 2]
    kw = dict(mu=mu, ny=64)
    row = [energy(H, loops=None, **kw), energy(H, loops='cycles', cyc=faces, **kw), energy(H, loops='cycles', cyc=cyc, **kw), energy(H, loops='exact', **kw)]
    r0 = [energy(H, loops=None, T=0, **kw), energy(H, loops='cycles', cyc=cyc, T=0, **kw), energy(H, loops='exact', T=0, **kw)]
    r2 = [energy(H, loops='cycles', cyc=cyc, T=2, **kw), energy(H, loops='exact', T=2, **kw)]
    print(f"{name:17s} {E:9.4f} {gap:6.3f} " + " ".join(f"{v:9.4f}" for v in row) + " |      " + " ".join(f"{v:8.4f}" for v in r0) + " |      " + " ".join(f"{v:8.4f}" for v in r2))
