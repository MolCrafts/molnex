import numpy as np
ES, EP, EH = -17.5, -9.0, -13.6
CH = dict(ss=-6.5, sp=-6.2); CC = dict(ss=-5.0, sp=4.7, pps=5.5, ppp=-1.55)
def build(species, xyz, bonds, es=ES, ep=EP):
    """orthogonal sp TB, nearest-neighbour (listed bonds) only. returns H, atom_blocks"""
    blocks = []; k = 0
    for s in species:
        m = 1 if s == 'H' else 4; blocks.append(list(range(k, k+m))); k += m
    H = np.zeros((k, k))
    for s, b in zip(species, blocks):
        if s == 'H': H[b[0], b[0]] = EH
        else:
            H[b[0], b[0]] = es
            for a in b[1:]: H[a, a] = ep
    xyz = np.asarray(xyz, float)
    for i, j in bonds:
        if species[i] == 'H': i, j = j, i
        l = xyz[j] - xyz[i]; l /= np.linalg.norm(l); bi, bj = blocks[i], blocks[j]
        if species[j] == 'H':
            B = np.zeros((4, 1)); B[0, 0] = CH['ss']; B[1:, 0] = CH['sp']*l      # <C p_a|H|H s> = sp * l_a(C->H), sp<0
        else:
            B = np.zeros((4, 4)); B[0, 0] = CC['ss']
            B[0, 1:] = CC['sp']*l; B[1:, 0] = -CC['sp']*l                       # <s_i|p_j> = l V, <p_i|s_j> = -l V
            B[1:, 1:] = np.outer(l, l)*(CC['pps']-CC['ppp']) + np.eye(3)*CC['ppp']
        H[np.ix_(bi, bj)] = B; H[np.ix_(bj, bi)] = B.T
    return H, blocks
def ethylene(phi_deg, hch=120.0, rcc=1.34, rch=1.09):
    a = np.radians(hch/2); p = np.radians(phi_deg)
    c1 = np.array([0, 0, 0.]); c2 = np.array([0, 0, rcc])
    def hs(c, sgn, ph):
        out = []
        for s in (1, -1):
            d = np.array([s*np.sin(a)*np.cos(ph), s*np.sin(a)*np.sin(ph), -sgn*np.cos(a)]); out.append(c + rch*d)
        return out
    xyz = [c1, c2] + hs(c1, 1, 0.0) + hs(c2, -1, p)
    return ['C', 'C', 'H', 'H', 'H', 'H'], xyz, [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)]
def xh_n(dirs, r=1.09):
    xyz = [np.zeros(3)] + [r*np.asarray(d)/np.linalg.norm(d) for d in dirs]
    return ['C'] + ['H']*len(dirs), xyz, [(0, i+1) for i in range(len(dirs))]
