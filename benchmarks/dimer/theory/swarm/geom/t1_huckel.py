import numpy as np, sys
from lib import *
np.set_printoptions(precision=4, suppress=True, linewidth=150)
def chain(n): return [(i, i+1) for i in range(n-1)]
def ring(n): return [(i, (i+1) % n) for i in range(n)]
naph = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(4,6),(6,7),(7,8),(8,9),(9,5)]
cases = [('H2 / ethylene pi', 2, chain(2)), ('allyl-like 3 (4e? no: 2e)', 3, chain(3)), ('butadiene', 4, chain(4)), ('hexatriene', 6, chain(6)), ('octatetraene', 8, chain(8)),
         ('cyclobutadiene', 4, ring(4)), ('benzene', 6, ring(6)), ('naphthalene', 10, naph),
         ('isobutene-like star(3)', 4, [(0,1),(0,2),(0,3)]),
         ('fulvene', 6, [(0,1),(1,2),(2,3),(3,4),(4,0),(0,5)]), ('styrene', 8, ring(6)+[(0,6),(6,7)])]
print('%-26s %9s %9s %9s %9s | %7s %7s %7s' % ('system (units |beta|)', 'exact', 'FS-mat', 'LM-1', 'LM-2', 'errFS%', 'errL1%', 'errL2%'))
for name, n, ed in cases:
    H = huckel(n, ed); ne = n - (n % 2)
    blocks = [[i] for i in range(n)]
    Ex = exact_N(H, ne)
    if n % 2 == 0:   # half filling: mu=0 by symmetry for bipartite; use canonical anyway
        Efs = fs_N(H, blocks, ne)[0]; E1 = l1_N(H, blocks, ne)[0]
        E2 = frag_N(H, bond_frags(blocks, ed), ne)[0]
    else:
        Efs = fs_N(H, blocks, ne)[0]; E1 = l1_N(H, blocks, ne)[0]; E2 = frag_N(H, bond_frags(blocks, ed), ne)[0]
    print('%-26s %9.4f %9.4f %9.4f %9.4f | %7.2f %7.2f %7.2f' % (name, Ex, Efs, E1, E2, 100*(Efs/Ex-1), 100*(E1/Ex-1), 100*(E2/Ex-1)))
# bond orders butadiene / hexatriene
for n in (4, 6):
    H = huckel(n, chain(n)); E, L, P, _ = l1_solve(H, [[i] for i in range(n)], 0.0)
    Pe = exact_P(H, n)
    print('chain', n, 'LM-1 bond orders (2*rho_ij):', -2*np.array([P[i, i+1] for i in range(n-1)]), ' exact:', 2*np.array([Pe[i, i+1] for i in range(n-1)]), 'lam:', np.array([l[0, 0] for l in L]))
# cross-check: star-fragment ADMM == closed L1 dual (benzene, mu=0)
H = huckel(6, ring(6)); b = [[i] for i in range(6)]
print('benzene L1 closed', l1_solve(H, b, 0.)[0], 'star-fragment ADMM', frag_gc(H, star_frags(b, ring(6)), 0.)[0])
# polar dimer: exact for any polarity
print('polar dimer: delta, exact, LM-1, q_exact, q_LM')
for d in (0, 0.5, 1, 2, 5):
    H = np.array([[-d, -1.], [-1., d]]); E, L, P, _ = l1_solve(H, [[0], [1]], 0.)
    print('  %4.1f %10.6f %10.6f %8.5f %8.5f' % (d, exact_N(H, 2), E, 2*exact_P(H, 2)[0, 0]-1, -2*P[0, 0]))
# random trees with random hoppings / on-site energies / fillings
rng = np.random.default_rng(0); worst = 0; worst2 = 0
for t in range(30):
    n = rng.integers(4, 10); ed = [(i, rng.integers(0, i), -rng.uniform(0.5, 1.5)) for i in range(1, n)]
    H = huckel(n, ed, eps=rng.normal(0, 0.7, n)); mu = rng.normal(0, 0.3)
    E1 = l1_solve(H, [[i] for i in range(n)], mu)[0]; Ex = exact_gc(H, mu)
    worst = max(worst, abs(E1-Ex)/abs(Ex))
    E2 = frag_gc(H, bond_frags([[i] for i in range(n)], [(a, b) for a, b, _ in ed]), mu)[0]; worst2 = max(worst2, abs(E2-Ex)/abs(Ex))
    assert E1 <= Ex+1e-6 and E1 <= E2 + 1e-5 and E2 <= Ex + 1e-5, (E1, E2, Ex)
print('random weighted trees (30): max rel err LM-1 %.3e, LM-2 %.3e ; bound chain E1<=E2<=Eexact held' % (worst, worst2))
