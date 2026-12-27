"""Floating spherical Gaussian pair model (closed-shell single determinant of N/2 nonorthogonal
s-Gaussians, P = 2 S^-1). Energy is closed form given pair centres s_k and exponents a_k:
no Hamiltonian diagonalisation, no SCF. Nuclei enter ONLY via bare Coulomb => Hellmann-Feynman exact."""
import numpy as np
from scipy.special import erf
from scipy.optimize import minimize

def F0(x):
    x = np.asarray(x); out = np.ones_like(x)
    m = x.real > 1e-12
    sx = np.sqrt(x[m]); out[m] = 0.5 * np.sqrt(np.pi) / sx * erf(sx)
    out[~m] = 1 - x[~m] / 3
    return out

def dF0(x):   # dF0/dx
    x = np.asarray(x, float); out = np.full_like(x, -1 / 3.)
    m = x > 1e-8
    out[m] = (np.exp(-x[m]) - F0(x[m])) / (2 * x[m])
    return out

def integrals(c, a, Zs, Rs):
    """c (n,3) centres, a (n,) exponents."""
    n = len(a)
    p = a[:, None] + a[None, :]
    mu = a[:, None] * a[None, :] / p
    d2 = ((c[:, None] - c[None]) ** 2).sum(-1)
    S = (2 * np.sqrt(a[:, None] * a[None, :]) / p) ** 1.5 * np.exp(-mu * d2)
    T = S * mu * (3 - 2 * mu * d2)
    P = (a[:, None, None] * c[:, None] + a[None, :, None] * c[None]) / p[..., None]
    V = np.zeros((n, n), dtype=S.dtype)
    for Z, R in zip(Zs, Rs):
        V += -Z * S * 2 * np.sqrt(p / np.pi) * F0(p * ((P - R) ** 2).sum(-1))
    pf = p.reshape(-1); Pf = P.reshape(-1, 3); Sf = S.reshape(-1)
    rho = pf[:, None] * pf[None, :] / (pf[:, None] + pf[None, :])
    D2 = ((Pf[:, None] - Pf[None]) ** 2).sum(-1)
    eri = (Sf[:, None] * Sf[None, :] * 2 * np.sqrt(rho / np.pi) * F0(rho * D2)).reshape(n, n, n, n)
    return S, T, V, eri, P, p

def vnn(Zs, Rs):
    e = 0.
    for i in range(len(Zs)):
        for j in range(i):
            e += Zs[i] * Zs[j] / np.sqrt(((Rs[i] - Rs[j]) ** 2).sum())
    return e

def energy(c, a, Zs, Rs, parts=False):
    S, T, V, eri, P, p = integrals(c, a, Zs, Rs)
    Si = np.linalg.inv(S)
    D = 2 * Si
    eT = np.sum(D * T); eV = np.sum(D * V)
    J = np.einsum('ijkl,ij,kl->', eri, D, D) * 0.5
    K = -0.25 * np.einsum('ilkj,ij,kl->', eri, D, D)
    E = eT + eV + J + K + vnn(Zs, Rs)
    if parts: return E, dict(T=eT, V=eV, J=J, K=K, Vnn=vnn(Zs, Rs), D=D, P=P, p=p, S=S)
    return E

def es_force(c, a, Zs, Rs):
    """Purely electrostatic (Hellmann-Feynman) force on nuclei from the pair density."""
    E, d = energy(c, a, Zs, Rs, parts=True)
    D, P, p, S = d['D'], d['P'], d['p'], d['S']
    F = np.zeros((len(Zs), 3))
    for A, (Z, R) in enumerate(zip(Zs, Rs)):
        diff = P - R                                    # (n,n,3)
        x = p * (diff ** 2).sum(-1)
        # V_A = -Z S 2 sqrt(p/pi) F0(p|P-R|^2);  dV/dR = -Z S 2 sqrt(p/pi) dF0 * p * (-2)(P-R)
        dV = (-Z * S * 2 * np.sqrt(p / np.pi) * dF0(x) * p * (-2))[..., None] * diff
        g = np.einsum('ij,ijx->x', D, dV)
        for B in range(len(Zs)):
            if B != A:
                dd = R - Rs[B]; g += -Z * Zs[B] * dd / np.linalg.norm(dd) ** 3
        F[A] = -g
    return F

def csgrad(f, x, h=1e-30):
    g = np.zeros(len(x))
    for i in range(len(x)):
        xc = x.astype(complex); xc[i] += 1j * h
        g[i] = f(xc).imag / h
    return g

def pack(c, a): return np.concatenate([c.ravel(), np.log(a)])
def unpack(x, n): return x[:3 * n].reshape(n, 3), np.exp(x[3 * n:])

def optimise(c0, a0, Zs, Rs, tol=1e-9, maxiter=3000):
    n = len(a0)
    Zs = np.asarray(Zs, float); Rs = np.asarray(Rs, float)
    f = lambda x: energy(*unpack(x, n), Zs, Rs)
    r = minimize(lambda x: f(x).real, pack(np.asarray(c0, float), np.asarray(a0, float)), jac=lambda x: csgrad(f, x), method='BFGS', options=dict(gtol=1e-7, maxiter=maxiter))
    c, a = unpack(r.x, n)
    return r.fun, c, a

if __name__ == '__main__':
    # sanity: H atom pair -> He atom single Gaussian: E = 2*(3a/2) - 2*2*2sqrt(2a/pi)... known optimum E=-2.3010 Ha
    E, c, a = optimise(np.zeros((1, 3)), [0.7], [2.0], np.zeros((1, 3)))
    print('He single gaussian', E, a, '(exact for this ansatz: -2.30099, a=0.7670)')
    # H2
    for R in [1.0, 1.4, 1.474, 2.0, 3.0, 5.0]:
        Rs = np.array([[0, 0, -R / 2], [0, 0, R / 2]])
        E, c, a = optimise(np.zeros((1, 3)), [0.4], [1, 1], Rs)
        print('H2', R, E, a)
