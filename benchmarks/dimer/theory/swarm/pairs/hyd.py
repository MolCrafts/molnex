"""Lone-pair test with the floating-function / low-rank density-matrix object."""
from fbasis import *
from mols import g_h2o, g_nh3, g_nh3_planar, hnh, g_ch4, TD, ang
import sys, time

def funcs_for(Z, Hs, ncore, nval, hs=1):
    f = heavy_funcs(Z, ncore=ncore, nval=nval)
    for H in Hs:
        f.append({'t': 'S', 'c': list(0.95 * H), 'a': 0.4})
        if hs == 2: f.append({'t': 'S', 'c': list(0.9 * H), 'a': 1.3})
    return f

def run(mol, ncore, nval, hs=1):
    t0 = time.time(); tag = f'{mol} core{ncore} val{nval} hs{hs}'
    if mol == 'h2o':
        Zs = [8., 1, 1]; q0 = onp.array([0.947 * A2B, onp.radians(105.)]); geom = g_h2o; m = 5
        fb = FB(funcs_for(8, onp.array(geom(q0))[1:], ncore, nval, hs))
        E, q, y, C, g = opt_fb(fb, Zs, m, geom, q0)
        print(f'{tag} nf {fb.nf} nprim {fb.model.nprim} ny {fb.ny}: E {E:.5f} r {q[0]/A2B:.4f} angle {onp.degrees(q[1]):.2f} |g| {g:.1e} {time.time()-t0:.0f}s', flush=True)
        onp.savez(f'fb_{mol}_{ncore}{nval}{hs}.npz', q=q, y=y, C=C)
    if mol == 'nh3':
        Zs = [7., 1, 1, 1]; q0 = onp.array([1.002 * A2B, onp.radians(68.)]); geom = g_nh3; m = 5
        fb = FB(funcs_for(7, onp.array(geom(q0))[1:], ncore, nval, hs))
        E, q, y, C, g = opt_fb(fb, Zs, m, geom, q0)
        fb.dm = None
        Ep, qp, yp, Cp, gp = opt_fb(fb, Zs, m, g_nh3_planar, q[:1], y0=y)
        fbp = FB(funcs_for(7, onp.array(g_nh3_planar(q[:1]))[1:], ncore, nval, hs))
        Ep2, qp2, yp2, Cp2, gp2 = opt_fb(fbp, Zs, m, g_nh3_planar, q[:1])
        print(f'{tag} nf {fb.nf} nprim {fb.model.nprim} ny {fb.ny}: E {E:.5f} r {q[0]/A2B:.4f} HNH {hnh(q[1]):.2f} inversion barrier {(min(Ep,Ep2)-E)*KCAL:.2f} (two planar starts {Ep:.5f} {Ep2:.5f}) |g| {g:.1e} {gp:.1e} {time.time()-t0:.0f}s', flush=True)
        onp.savez(f'fb_{mol}_{ncore}{nval}{hs}.npz', q=q, y=y, C=C)
    if mol == 'ch4':
        Zs = [6., 1, 1, 1, 1]; rs = onp.random.RandomState(1); q0 = (2.05 * TD + 0.2 * rs.randn(4, 3)).ravel(); m = 5
        fb = FB(funcs_for(6, onp.array(g_ch4(q0))[1:], ncore, nval, hs))
        E, q, y, C, g = opt_fb(fb, Zs, m, g_ch4, q0)
        R = onp.array(g_ch4(q)); rr = onp.linalg.norm(R[1:], axis=1) / A2B
        angs = [ang(R[i], R[0], R[j]) for i in range(1, 5) for j in range(i + 1, 5)]
        print(f'{tag} nf {fb.nf} nprim {fb.model.nprim}: E {E:.5f} r {rr.min():.4f}-{rr.max():.4f} HCH {min(angs):.2f}-{max(angs):.2f} (start was distorted: no symmetry imposed) |g| {g:.1e} {time.time()-t0:.0f}s', flush=True)
        onp.savez(f'fb_{mol}_{ncore}{nval}{hs}.npz', q=q, y=y, C=C)

if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
