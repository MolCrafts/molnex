"""Orthogonal TB: the atom-pinched nuclear norm is blind to the sign of the neighbour's level.
Tests: filled-filled spurious attraction; signed pinch (bound); star-hub functional; random bound checks."""
import numpy as np
from lib import *
bl2 = [[0], [1]]
print("== two-level [[a,h],[h,b]], grand potential at mu=0 (per spin) ==")
print("  a     b     h   | exact    pinch    signed(t=1) signed(auto)  hub")
for a, b, h in ((-1, -1, .3), (-1, -1, .8), (-2, -.5, .4), (-1, 1, .5), (0, 0, 1), (-.1, -.1, 1), (-1, .3, .6), (1, 1, .4), (-3, -1, 1.5)):
    X = np.array([[a, h], [h, b]], float)
    e = E_exact_orth(X); p = E_pinch(X, bl2); s = E_signed(X, bl2); hb = E_hub(X, bl2)
    print(" %5.1f %5.1f %4.1f | %8.4f %8.4f %8.4f %8.4f %8.4f" % (a, b, h, e, p, s, E_signed(X, bl2, 'auto'), hb))
print("   -> filled-filled: exact = a+b (no interaction); pinch gives attraction ~ -h^2/2|a| - h^2/2|b|")
rng = np.random.default_rng(0)
st = dict(P=1e9, S=1e9, Sbest=1e9, hubP=1e9, hub_lo=1e9, hub_hi=-1e9, hubp_lo=1e9, hubp_hi=-1e9)
gain = []
for it in range(1500):
    n = rng.integers(2, 6); sizes = rng.integers(1, 5, n); bl = blocks_of(sizes); N = sizes.sum()
    X = rng.normal(size=(N, N)) * rng.uniform(.1, 1); X = X + X.T
    X += np.diag(rng.normal(size=N) * rng.uniform(0, 4))
    e = E_exact_orth(X); p = E_pinch(X, bl); hb = E_hub(X, bl); hbp = E_hub(X, bl, leafleaf=True)
    ss = [E_signed(X, bl, t) for t in (rng.uniform(0, 1.5), 1.0, 'auto')]; sa = ss[2]
    st['P'] = min(st['P'], e - p); st['S'] = min(st['S'], e - max(ss)); st['hubP'] = min(st['hubP'], hb - p)
    st['hub_lo'] = min(st['hub_lo'], hb - e); st['hub_hi'] = max(st['hub_hi'], hb - e)
    st['hubp_lo'] = min(st['hubp_lo'], hbp - e); st['hubp_hi'] = max(st['hubp_hi'], hbp - e)
    gain.append((e - p, e - sa, abs(hb - e), abs(E_ppx(X, bl) - e)))
    st['ppx_lo'] = min(st.get('ppx_lo', 9), E_ppx(X, bl) - e); st['ppx_hi'] = max(st.get('ppx_hi', -9), E_ppx(X, bl) - e); st['ppxP'] = min(st.get('ppxP', 9), E_ppx(X, bl) - p)
print("random block matrices (1500): min(exact-pinch)=%.2e  min(exact-signed(any t))=%.2e  min(hub-pinch)=%.2e" % (st['P'], st['S'], st['hubP']))
print("   hub-exact range [%.3f, %.3f] (not a bound if both signs);  hub+leafleaf-exact range [%.3f, %.3f]" % (st['hub_lo'], st['hub_hi'], st['hubp_lo'], st['hubp_hi']))
g = np.array(gain).mean(0); print("   mean |error|: pinch %.4f  signed(auto) %.4f  hub %.4f  ppx %.4f" % tuple(g))
print("   ppx-exact range [%.3f, %.3f]; min(ppx-pinch) = %.2e" % (st['ppx_lo'], st['ppx_hi'], st['ppxP']))
# closed-shell-like random: all on-site strongly negative
for amp in (.03, .15):
    gain = []
    for it in range(500):
        n = rng.integers(2, 6); sizes = rng.integers(1, 5, n); bl = blocks_of(sizes); N = sizes.sum()
        X = rng.normal(size=(N, N)) * amp; X = X + X.T; X -= pinch(X, bl); X -= np.diag(rng.uniform(1, 3, N))
        if np.linalg.eigvalsh(X).max() > 0: continue
        e = E_exact_orth(X); gain.append((e - E_pinch(X, bl), e - E_signed(X, bl), e - E_signed(X, bl, 'auto'), E_hub(X, bl) - e, E_ppx(X, bl) - e))
    g = np.array(gain); print("closed-shell random, hopping amp %.2f (%d): mean err pinch %.4f (spurious attraction); signed t=1 mean %.2e max %.2e; signed auto mean %.2e; hub max %.1e; ppx max %.1e" % (amp, len(g), g[:, 0].mean(), g[:, 1].mean(), g[:, 1].max(), g[:, 2].mean(), np.abs(g[:, 3]).max(), np.abs(g[:, 4]).max()))
# chemistry-like: methane star and pi systems, to see what the fixes cost in the bonding regime
def star(dirs, a, b, eC=0.0, eH=0.0, es=0.0):
    n = len(dirs); H = np.zeros((4 + n, 4 + n)); H[:4, :4] = np.diag([es, eC, eC, eC])
    for j, e in enumerate(dirs):
        v = np.r_[a, b * np.asarray(e)]; H[:4, 4 + j] = v; H[4 + j, :4] = v; H[4 + j, 4 + j] = eH
    return H, [list(range(4))] + [[4 + j] for j in range(n)]
T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
def ring(n, closed=True):
    H = np.zeros((n, n))
    for i in range(n - 1 + closed): H[i, (i + 1) % n] = H[(i + 1) % n, i] = -1
    return H, [[i] for i in range(n)]
print("== bonding regime ==\n system                         exact    pinch    signed(1) signed(auto) hub      ppx      inc2")
for name, (X, bl) in (("methane ideal", star(T, .5, .75 ** .5)), ("methane es=-1,ep=+.33", star(T, .5, .75 ** .5, eC=1 / 3, es=-1)),
                      ("methane polar eC=-.5,eH=.5", star(T, .5, .75 ** .5, eC=-.5, es=-.5, eH=.5)),
                      ("water-like 2H + lone pairs", star(T[:2], .5, .75 ** .5, eC=-1, es=-1, eH=1)),
                      ("butadiene", ring(4, False)), ("hexatriene", ring(6, False)), ("benzene", ring(6))):
    print(" %-28s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f" % (name, E_exact_orth(X), E_pinch(X, bl), E_signed(X, bl), E_signed(X, bl, 'auto'), E_hub(X, bl), E_ppx(X, bl), E_inc(X, bl)))
