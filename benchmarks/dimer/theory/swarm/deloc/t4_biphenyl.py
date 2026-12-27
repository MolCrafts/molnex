import numpy as np, lib
from lib import *
print("biphenyl twist E(phi)-E(90), exact vs BZ(zeta) at depth T, closures hom (TERM=1) and alt (TERM=4); last col: cycles-only (2 hexagons) converged")
print(" phi   exact | hom T0     T1     T2     T4     T8 | alt T0     T1     T2     T4     T8 |  conv+zeta conv+2cyc")
for term_dummy in [0]:
    ref = {}
    for phi in (90, 75, 60, 45, 30, 15, 0):
        H = biphenyl(phi); E, mu, gap = exact(H); row = [E]
        for term in (1, 4):
            lib.TERM = term
            for T in (0, 1, 2, 4, 8): row.append(energy(H, mu=mu, ny=48, T=T))
        lib.TERM = 1
        row += [energy(H, mu=mu, ny=48), energy(H, mu=mu, ny=48, loops='cycles')]
        if phi == 90: ref = row
        print(f"{phi:4d} " + " ".join(f"{a-b:7.4f}" for a, b in zip(row, ref)))
    print(" abs@90: " + " ".join(f"{a:7.3f}" for a in ref))
