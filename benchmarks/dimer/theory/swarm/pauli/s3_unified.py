"""Non-orthogonal (H,S): unified local functionals vs exact generalised-eigenvalue TB."""
import numpy as np
from lib import *
P = dict(He=dict(norb=1, es=-24.6, lam=0.5, **{'as': 3 ** 0.5}),
         H=dict(norb=1, es=-13.6, lam=0.6, **{'as': 1.435}),
         O=dict(norb=4, es=-32.3, ep=-14.8, lam=0.5, **{'as': 1.53, 'ap': 1.32}))
K = 1.75
ORTH = {'Lex': lambda S, bl: lowdin_exact(S), 'L2': lambda S, bl: lowdin_series(S, bl, 2),
        'LP': lambda S, bl: lowdin_pinched(S, bl), 'LPt': lambda S, bl: lowdin_pinched(S, bl, True)}
FUN = {'ppx': E_ppx, 'inc2': E_inc, 'pinch': E_pinch, 'hub': E_hub, 'hub+': lambda X, bl: E_hub(X, bl, True), 'sgn': lambda X, bl: E_signed(X, bl, 'auto')}
COLS = [('pinch', 'Lex'), ('sgn', 'Lex'), ('ppx', 'Lex'), ('inc2', 'Lex'), ('hub', 'Lex'), ('ppx', 'PA'), ('ppx', 'PAt'), ('inc2', 'PAt'), ('hub', 'PAt')]
FRAG = [None]   # list of orbital-index lists: fragments that are Loewdin-orthogonalised exactly first (two-scale test)
def getX(H, S, bl, mu, o):
    Kk = H - mu * S
    if o in ('PA', 'PAt'):
        if FRAG[0] is not None and len(S) == sum(len(f) for f in FRAG[0]):
            Lf = np.zeros_like(S)
            for f in FRAG[0]: Lf[np.ix_(f, f)] = lowdin_exact(S[np.ix_(f, f)])
            Kk = Lf @ Kk @ Lf; S = Lf @ S @ Lf
        return orth_pair_additive(Kk, S, bl, tri=(o == 'PAt'))
    L = ORTH[o](S, bl); X = L @ Kk @ L; return (X + X.T) / 2
def omega(pos, kinds, mu, col):
    H, S, bl = build(np.array(pos, float), kinds, P, K)
    if col == 'exact': return exact_grand(H, S, mu)
    if col == 'fid': return E_fidelity(H, S, bl, mu)
    f, o = col
    return FUN[f](getX(H, S, bl, mu, o), bl)
def gap(pos, kinds, nocc):
    H, S, bl = build(np.array(pos, float), kinds, P, K); w = exact_levels(H, S); return w[nocc - 1], (w[nocc] if nocc < len(w) else w[nocc - 1] + 20.0)
def scan(title, frags, mover, rs, nocc, cols=None):
    """frags: list of (pos, kinds); mover(r) -> list of positions per fragment."""
    cols = ['exact', 'fid'] + (cols or COLS)
    far = mover(50.0); kinds = sum([k for _, k in frags], [])
    ho, lu = gap(np.vstack(far), kinds, nocc); mu = 0.5 * (ho + lu)
    print("\n== %s ==  (mu=%.2f, HOMO %.2f LUMO %.2f; eV per spin)" % (title, mu, ho, lu))
    nf = [sum(P[x]['norb'] for x in k) for _, k in frags]; off = np.cumsum([0] + nf)
    fr = [list(range(off[a], off[a + 1])) for a in range(len(nf))]
    mono = {}
    for c in cols:
        tot = 0.0
        for a, (p, (_, k)) in enumerate(zip(far, frags)):
            FRAG[0] = [list(range(nf[a]))]; tot += omega(p, k, mu, c)
        mono[c] = tot
    FRAG[0] = fr
    print("  monomer-sum abs error vs exact: " + "  ".join("%s %.3f" % ("@".join(c) if isinstance(c, tuple) else c, mono[c] - mono['exact']) for c in cols[1:]))
    print("   r    | " + " ".join("%9s" % ("@".join(c) if isinstance(c, tuple) else c) for c in cols))
    for r in rs:
        g = mover(r); pos = np.vstack(g); ho, lu = gap(pos, kinds, nocc)
        flag = "" if ho < mu < lu else "  (mu outside gap!)"
        FRAG[0] = fr
        print("  %5.2f | " % r + " ".join("%9.4f" % (omega(pos, kinds, mu, c) - mono[c]) for c in cols) + flag)
    FRAG.append(FRAG[0]); FRAG[0] = None
    return mu
A = lambda *x: np.array(x, float)
# (a) fidelity-pinch bound, random
rng = np.random.default_rng(3); worst = 1e9; n = 0
for _ in range(1500):
    na = rng.integers(2, 6); norbs = rng.integers(1, 5, na); bl = blocks_of(norbs); N = sum(norbs)
    B = rng.normal(size=(N, N)) * rng.uniform(.02, .3); S = np.eye(N) + B + B.T - pinch(B + B.T, bl)
    if np.linalg.eigvalsh(S).min() < .05: continue
    H = rng.normal(size=(N, N)); H = H + H.T; n += 1
    worst = min(worst, exact_grand(H, S, 0.0) - E_fidelity(H, S, bl, 0.0))
print("(a) fidelity pinch, %d random (H,S): min(exact - bound) = %.3e  (>=0 means rigorous lower bound holds)" % (n, worst))
# (b) He2
scan("(b) He...He", [(A([0, 0, 0]), ['He']), (A([0, 0, 0]), ['He'])], lambda r: [A([0, 0, 0]), A([r, 0, 0])], (1.2, 1.6, 2.0, 2.6), 2)
# (c) He3 triangle / linear: total interaction and 3-body
def three(title, geo, rs):
    cols = ['exact'] + COLS
    print("\n== (c) %s: non-additive 3-body part (eV per spin) ==" % title)
    print("   r    | " + " ".join("%9s" % ("@".join(c) if isinstance(c, tuple) else c) for c in cols))
    for r in rs:
        pos = np.array(geo(r), float); mu = -10.0; out = []
        for c in cols:
            e3 = omega(pos, ['He'] * 3, mu, c); e1 = omega(pos[:1], ['He'], mu, c)
            e2 = sum(omega(pos[[i, j]], ['He'] * 2, mu, c) - 2 * e1 for i, j in ((0, 1), (0, 2), (1, 2)))
            out.append(e3 - 3 * e1 - e2)
        print("  %5.2f | " % r + " ".join("%9.5f" % x for x in out))
three("He3 equilateral", lambda r: [[0, 0, 0], [r, 0, 0], [r / 2, r * 3 ** .5 / 2, 0]], (1.2, 1.6, 2.0, 2.6))
three("He3 linear", lambda r: [[0, 0, 0], [r, 0, 0], [2 * r, 0, 0]], (1.2, 1.6, 2.0))
# (d) closed shell approaching a bonded pair
h2 = A([0, 0, -.37], [0, 0, .37])
scan("(d1) He -> H2, T-shape (r = He to bond midpoint)", [(h2, ['H', 'H']), (A([0, 0, 0]), ['He'])], lambda r: [h2, A([r, 0, 0])], (1.0, 1.4, 1.8, 2.4), 2)
mu = scan("(d2) He -> H2, collinear (r = He to nearer H)", [(h2, ['H', 'H']), (A([0, 0, 0]), ['He'])], lambda r: [h2, A([0, 0, .37 + r])], (1.0, 1.4, 1.8, 2.4), 2)
print("   Pauli-induced polarisation of H2 (collinear): n(H far) - n(H near), n_i = dOmega/dH_ii")
print("   r    |   exact   hub@Lex   ppx@Lex  pinch@Lex  inc2@PAt")
def pops(pos, kinds, mu, col, idx):
    H, S, bl = build(np.array(pos, float), kinds, P, K); out = []
    for i in idx:
        e = []
        for d in (1e-4, -1e-4):
            H2 = H.copy(); H2[i, i] += d
            if col == 'exact': e.append(exact_grand(H2, S, mu))
            else:
                f, o = col; e.append(FUN[f](getX(H2, S, bl, mu, o), bl))
        out.append((e[0] - e[1]) / 2e-4)
    return out
for r in (1.0, 1.4, 1.8, 2.4, 50.):
    pos = np.vstack([h2, A([0, 0, .37 + r])]); row = []
    FRAG[0] = [[0, 1], [2]]
    for c in ('exact', ('hub', 'Lex'), ('ppx', 'Lex'), ('pinch', 'Lex'), ('inc2', 'PAt')):
        n = pops(pos, ['H', 'H', 'He'], mu, c, [0, 1]); row.append(n[0] - n[1])
    print("  %5.2f | " % r + " ".join("%9.5f" % x for x in row))
# (e) water-dimer-like sp toy
th = np.radians(104.5 / 2); w1 = A([0, 0, 0], [.96 * np.sin(th), 0, .96 * np.cos(th)], [-.96 * np.sin(th), 0, .96 * np.cos(th)])
# donor: O at origin, one OH pointing along +x ; acceptor O at (R,0,0) with H's pointing away (bisector tilted)
def rot_to(v_from, v_to, X):
    a = v_from / np.linalg.norm(v_from); b = v_to / np.linalg.norm(v_to); v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-12: return X.copy()
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3) + vx + vx @ vx / (1 + c)
    return X @ R.T
donor = rot_to(w1[1], A(1, 0, 0), w1)
acc = rot_to(A(0, 0, 1), A(np.cos(np.radians(50)), 0, np.sin(np.radians(50))), w1)
kin = ['O', 'H', 'H']
H, S, bl = build(w1, kin, P, K); print("\nwater toy monomer levels:", np.round(exact_levels(H, S), 2), " S min eig %.3f" % np.linalg.eigvalsh(S).min())
scan("(e1) water dimer toy, H-bond geometry (r = O...O)", [(donor, kin), (acc, kin)], lambda r: [donor, acc + A(r, 0, 0)], (2.2, 2.5, 2.8, 3.2, 3.8), 8)
# lone-pair to lone-pair contact: two waters with O facing O (H's pointing outwards)
wA = rot_to(A(0, 0, 1), A(-1, 0, 0), w1); wB = rot_to(A(0, 0, 1), A(1, 0, 0), w1)
scan("(e2) water dimer toy, O...O lone-pair contact (r = O...O)", [(wA, kin), (wB, kin)], lambda r: [wA, wB + A(r, 0, 0)], (1.8, 2.1, 2.4, 2.8, 3.2), 8)
