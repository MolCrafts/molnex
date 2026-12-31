"""Static graph tables and infinite-range gas phase checks shared by the blind panels.

A fit is read once. Only the caller-specified, signed branches are exported.
The Coulomb correction in 31 is evaluated separately from all energy profiles.
"""

from __future__ import annotations

import numpy as np
from spherical import COULOMB, evaluate

from cloud_fit import freeze as cloud
from cloud_fit import sites
from cross_domain import context
from cross_domain import freeze as previous
from generalization import channels, development, freeze
from nonbonded import descriptors, sealed
from nonbonded.induction import solve
from rigid_force import freeze as forces
from rigid_force import radial

NAMES = ("s25", "p25", "s26", "p26", "s27", "p27")
EXTRA = ("se", "pe", "s30", "p30")
MODES = ("static", "mutual")


def tablebook(production, des, contextual, root=None, force=None, physical=None):
    prior = sealed.require(des)
    weights = {}
    for code, k in zip("sp", MODES, strict=True):
        weights[code + "26"] = previous.require(contextual, k)
        if root is not None:
            weights[code + "27"] = freeze.require(root, k)
        if force is not None:
            weights[code + "e"] = forces.require(force, "energy_" + k)
            weights[code + "30"] = forces.require(force, k)
    updated = cloud.require(physical) if physical is not None else None

    def convert(table, x):
        rows = {}
        for code, k in zip("sp", MODES, strict=True):
            base = descriptors.parameters(table, np.asarray(prior[k]["weights"]))
            rows[code + "25"] = np.zeros(len(base), np.int32), base[:, None, :]
        for tag, (w, t) in weights.items():
            rows[tag] = channels.parameters(table, x, t, w)
        if updated is not None:
            w, t, use = updated
            rows["cloud"] = sites.parameters(table, x, t, w, use)
        return rows

    return development.Cache(production, convert)


def energy_only(left, right, x, keys):
    a, p = left
    b, q = right
    _, r = radial.displacement(x, len(a["z"]))
    cp = evaluate(r, dict(a, b7s=a["effective"]), dict(b, b7s=b["effective"]))[:, 4]
    pol = solve(a, b, x, "element", verify=True)[:, 0]
    out = {}
    for k in keys:
        rep, disp = context.interaction(p[k], q[k], r)
        out[k] = cp + rep + disp + (pol if k.startswith("p") else 0.0)
    return out


def fd_check(left, right, x, result, keys, step=0.0003):
    n = len(left[0]["z"])
    err = 0.0
    for axis in range(3):

        def shift(scale):
            z = x.copy()
            z[:, :n, axis] -= 0.5 * scale * step
            z[:, n:, axis] += 0.5 * scale * step
            return energy_only(left, right, z, keys)

        v = [shift(scale) for scale in (-1, 1, 2, -2)]
        for k in keys:
            calc = (8 * (v[0][k] - v[1][k]) + v[2][k] - v[3][k]) / (12 * step)
            expected = result["f_" + k][:, axis]
            np.testing.assert_allclose(expected, calc, atol=2.0e-7, rtol=2.0e-9)
            err = max(err, float(abs(calc - expected).max()))
    return err


def predict(left, right, x, keys, *, verify=False):
    a, p = left
    b, q = right
    d, r = radial.displacement(x, len(a["z"]))
    cp, cf = radial.charge(a, b, d, r)
    pol, pf, pivot, err = radial.induction(a, b, x)
    qa, qb = (np.asarray(v["q"]) for v in (a, b))
    sa, sb = (np.asarray(v["effective"]) for v in (a, b))
    point = (COULOMB * sa[:, None] * sb / r).sum((1, 2))
    mono = (COULOMB * qa[:, None] * qb / r).sum((1, 2))
    out = dict(
        nearest=r.min((1, 2)),
        point=point,
        mono=mono,
        cp=cp,
        induced=pol,
        cp_force=cf,
        induced_force=pf,
        pivot=pivot,
        solve=err,
    )
    if "cloud" in p:
        out["cloud"], out["cloud_force"] = radial.charge(p["cloud"], q["cloud"], d, r)
    for k in keys:
        a1, b1 = p[k], q[k]
        pair = context.pair_sites(a1, b1)
        v, f = radial.short_range(*pair, d, r)
        rep, disp = context.interaction(a1, b1, r)
        np.testing.assert_allclose(v, rep + disp, atol=1.0e-10, rtol=1.0e-13)
        out[k] = cp + v + (pol if k.startswith("p") else 0.0)
        out["f_" + k] = cf + f + (pf if k.startswith("p") else 0.0)
        out["rep_" + k], out["disp_" + k] = rep, disp
    if not all(len(t) == len(x) and np.isfinite(t).all() for t in out.values()):
        raise ValueError("Nonfinite energy or force")
    if verify:
        other = energy_only(left, right, x, keys)
        for k in keys:
            np.testing.assert_allclose(out[k], other[k], atol=1.0e-9, rtol=1.0e-12)
        return out, fd_check(left, right, x, out, keys)
    return out, 0.0
