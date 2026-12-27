"""How to solve the self-consistent problem at fixed cost: plain fixed point vs Newton (= one charge-equilibration
linear solve per step) vs one-shot second order.  Errors are measured against the converged solution."""
import numpy as np
from core import *
np.set_printoptions(precision=2, linewidth=200)
def study(name, tb, fun, Vext=None):
    J = tb.coulomb(); Vext = tb.zeroV() if Vext is None else Vext; scc = SCC(fun, J)
    Eref, Pref, dnref = scc.solve(Vext)
    def out(dn):
        V = [Vext[i] + (J @ dn)[i] * np.eye(tb.dims[i]) for i in range(tb.na)]
        E, P = fun.band(V); n = scc.pops(P) - tb.nval
        return E - (J @ dn) @ (n + tb.nval) + 0.5 * dn @ J @ dn, n      # Harris-type energy, output charges
    def chi(dn, h=1e-5):
        base = out(dn)[1]; X = np.zeros((tb.na, tb.na))
        for j in range(tb.na):
            Vp = [Vext[i] + ((J @ dn)[i] + h * (i == j)) * np.eye(tb.dims[i]) for i in range(tb.na)]
            X[:, j] = (scc.pops(fun.band(Vp)[1]) - tb.nval - base) / h
        return X
    X0 = chi(np.zeros(tb.na))
    rho = np.abs(np.linalg.eigvals(X0 @ J)).max()
    # Newton with the exact Jacobian
    dn = np.zeros(tb.na); errN = []; eN = []
    for it in range(5):
        E, n = out(dn); errN.append(np.abs(dn - dnref).max()); eN.append(E - Eref)
        dn = dn - np.linalg.solve(chi(dn) @ J - np.eye(tb.na), n - dn)
    # frozen-Jacobian (response computed once at dn=0): one factorisation, reused
    dn = np.zeros(tb.na); errF = []; A = X0 @ J - np.eye(tb.na)
    for it in range(5):
        E, n = out(dn); errF.append(np.abs(dn - dnref).max())
        dn = dn - np.linalg.solve(A, n - dn)
    # plain fixed point with optimal-ish linear mixing
    dn = np.zeros(tb.na); errM = []
    for it in range(30):
        E, n = out(dn); errM.append(np.abs(dn - dnref).max()); dn = dn + 0.2 * (n - dn)
    print("%-34s rho(chi J)=%.2f  max|dn| %.3f | Newton: charge error after 0..4 steps %s ; energy error (eV) %s" % (name, rho, np.abs(dnref).max(), np.array(errN), np.array(eN)))
    print("%-34s frozen-response Newton %s | linear mixing 0.2 after 10/20/30 steps: %.1e %.1e %.1e" % ("", np.array(errF), errM[10], errM[20], errM[29]))
for name, tb in (("water-like", water()), ("ethylene-like", ethylene()), ("propane-like", alkane(3)), ("pi chain n=12 alt. eps +-1", chain(12, eps=np.array([1.0, -1.0] * 6)))):
    study(name + " / pinch", tb, Pinch(tb))
    study(name + " / bond", tb, BondPinch(tb))
tb = water(); study("water-like, field 2 V/A / pinch", tb, Pinch(tb), tb.fieldV([2.0, 0, 0]))
study("water-like, field 2 V/A / bond", tb, BondPinch(tb), tb.fieldV([2.0, 0, 0]))
