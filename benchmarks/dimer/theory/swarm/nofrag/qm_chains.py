"""Reference static polarizabilities of all-trans alkanes and polyenes, RHF finite field (dipole differences).
Run: python -IB qm_chains.py <kind: alk|pol> <n carbons> [basis]   -> chains/<kind>_<n>_<basis>.npz
Ideal geometries (no optimisation): alkane C-C 1.53, CCC 112, C-H 1.09, HCH 107; polyene C=C 1.34, C-C 1.46, CCC 124.
Chain axis is x; zigzag in the xz plane.
"""
import sys
from pathlib import Path
import numpy as np
from pyscf import gto, scf
HERE = Path(__file__).resolve().parent
OUT = HERE / "chains"; OUT.mkdir(exist_ok=True)

def unit(v): return v / np.linalg.norm(v)

def alkane(n):
    h = np.deg2rad(112 / 2); L = 1.53
    C = np.array([[k * L * np.sin(h), 0.0, 0.5 * L * np.cos(h) * (1 if k % 2 else -1)] for k in range(-1, n + 1)])
    sym, xyz = [], []
    hh = np.deg2rad(107 / 2)
    for k in range(1, n + 1):
        c = C[k]; sym.append("C"); xyz.append(c)
        s = np.sign(c[2])
        for sy in (1, -1):
            sym.append("H"); xyz.append(c + 1.09 * np.array([0, sy * np.sin(hh), s * np.cos(hh)]))
        if k == 1: sym.append("H"); xyz.append(c + 1.09 * unit(C[0] - c))
        if k == n: sym.append("H"); xyz.append(c + 1.09 * unit(C[n + 1] - c))
    return sym, np.array(xyz)

def polyene(n):
    h = np.deg2rad(124 / 2)
    C = [np.zeros(3)]
    for k in range(n - 1):
        L = 1.34 if k % 2 == 0 else 1.46
        C.append(C[-1] + L * np.array([np.sin(h), 0, np.cos(h) * (1 if k % 2 == 0 else -1)]))
    C = np.array(C); sym, xyz = [], []
    def rot(v, a):
        c, s = np.cos(a), np.sin(a)
        return np.array([c * v[0] + s * v[2], 0, -s * v[0] + c * v[2]])
    for k in range(n):
        c = C[k]; sym.append("C"); xyz.append(c)
        if 0 < k < n - 1:
            sym.append("H"); xyz.append(c - 1.09 * unit(unit(C[k - 1] - c) + unit(C[k + 1] - c)))
        else:
            u = unit(C[1] - c) if k == 0 else unit(C[n - 2] - c)
            for a in (2 * np.pi / 3, -2 * np.pi / 3):
                sym.append("H"); xyz.append(c + 1.09 * rot(u, a))
    return sym, np.array(xyz)

def geom(kind, n):
    sym, xyz = (alkane if kind == "alk" else polyene)(n)
    return sym, xyz - xyz.mean(0)

if __name__ == "__main__":
    kind, n = sys.argv[1], int(sys.argv[2]); basis = sys.argv[3] if len(sys.argv) > 3 else "6-31g*"
    sym, xyz = geom(kind, n)
    mol = gto.M(atom=list(zip(sym, map(tuple, xyz))), basis=basis, unit="Angstrom", verbose=0)
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) + 10 * np.eye(len(xyz))
    assert d.min() > 0.95, d.min()
    h0 = scf.hf.get_hcore(mol); r = mol.intor("int1e_r")
    def run(F, dm0=None):
        mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.max_cycle = 200
        hc = h0 + np.einsum("x,xij->ij", F, r)
        mf.get_hcore = lambda *a: hc
        mf.kernel(dm0=dm0); assert mf.converged
        dm = mf.make_rdm1()
        mu = np.einsum("xa,a->x", mol.atom_coords().T, mol.atom_charges()) - np.einsum("xij,ji->x", r, dm)
        return mu, dm
    mu0, dm0 = run(np.zeros(3))
    F = 0.002; al = np.zeros((3, 3))
    for a in range(3):
        e = np.zeros(3); e[a] = F
        al[:, a] = (run(e, dm0)[0] - run(-e, dm0)[0]) / (2 * F)
    np.savez(OUT / f"{kind}_{n}_{basis.replace('*','s')}.npz", alpha=al, sym=np.array(sym), xyz=xyz, nbf=mol.nao)
    print(kind, n, mol.nao, np.round(np.diag(al), 3), flush=True)
