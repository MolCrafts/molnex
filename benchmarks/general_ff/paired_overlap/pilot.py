"""Fit six real examples, exercise sliced tables and check the compiled kernel."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from field_response import common as c
from native_release import finite
from nonbonded import pair_export
from paired_overlap import data, export, kernel
from split_readout import features, pilot, routed
from split_readout import kernel as k
from split_readout.kernel import checked


def overfit(x, y):
    a = x.reshape(-1, k.FEATURES)
    b = y.reshape(-1, 2)
    w, _, rank, sv = np.linalg.lstsq(a, b, rcond=1.0e-13)
    err = float(abs(a @ w - b).max())
    checked(rank == len(a) and err < 1.0e-8, ("Real fit failure", rank, err))
    return w, dict(rank=int(rank), maximum=err, condition=float(sv[0] / sv[-1]))


def table(size, coeff):
    # Real correction on a nonzero analytic penetration and repulsion fixture.
    a = np.r_[[0.18, 1.0, 2.7, 3.0, 3.1, 2.0, 1.4], size, coeff]
    b = np.array([-0.2, 4.0, 3.6, 6.0, 3.5, 3.0, 1.7])
    opts = dict(zip(("taper", "cut"), finite.GAS_WINDOWS["gas16"], strict=True))
    f = io.StringIO()
    n = pair_export.emit_curve(
        f, "Y", a, b, finite.ELECTRIC, **opts, evaluate=export.adjusted, refine_first=True
    )
    curve = mp.io.lammps.LammpsPairTables.read(mp.io.Text(f.getvalue()))["Y"]
    x, e, g = curve.distances, curve.energies, curve.forces
    checked(len(curve) == n and not len(curve.inconsistent), "Inconsistent knots")
    t = np.linspace(1.4, 7.2, 240)
    ref = export.adjusted(t, a, b, finite.ELECTRIC, **opts)
    de, df = [
        float(abs(CubicSpline(x, y)(t) - z).max()) for y, z in zip((e, g), ref, strict=True)
    ]
    checked(de < 1.0e-6 and df < 1.0e-5, ("Table drift", de, df))
    return de, df


def compare(d, site, idx, w, x, proj, *, check_table=False):
    g = np.random.default_rng(113)
    rotation = np.linalg.qr(g.normal(size=(3, 3)))[0]
    pointers = features.cuts(d)
    worst = {}

    def compare_one(label, test, expected, limit=1.0e-8):
        delta = float(np.max(abs(np.asarray(test) - expected)))
        checked(delta < limit, ("Mismatch", label, delta))
        worst[label] = max(worst.get(label, 0.0), delta)

    for j, t in zip(idx, x, strict=True):
        a, b, r, unit = features.pair(d, site, j, pointers)
        size = kernel.sizes(a, b)

        def full(a, b):
            left, right = torch.from_numpy(a[:, None]), torch.from_numpy(b[None, :])
            return (
                k.coefficients(left, right, torch.from_numpy(w), *k.constants()[1:])
                .reshape(len(a), len(b), 4, 2)
                .numpy()
            )

        co = full(a, b)
        val = kernel.evaluate(r, unit, size, co)
        compare_one("static", val, t @ w)
        mirror = kernel.evaluate(r.T, -unit.transpose(1, 0, 2), size.T, full(b, a))
        compare_one("exchange", mirror, val * np.array([1, -1, -1, -1])[:, None])
        ia, ib = g.permutation(len(a)), g.permutation(len(b))
        turn = kernel.evaluate(
            r[ia][:, ib], unit[ia][:, ib] @ rotation, size[ia][:, ib], full(a[ia], b[ib])
        )
        compare_one("rotation_permutation", turn, np.vstack([val[0], rotation.T @ val[1:]]))
        active = np.flatnonzero((a[:, :8].sum(0) + b[:, :8].sum(0)) > 0)
        elements = [k.ELEMENTS[i] for i in active]
        cols = routed.subset(elements)[1]
        for key in routed.MODES:
            cut = routed.select(kernel.expand(w), proj, elements, key)
            rep = routed.pair(a[:, cols], b[:, cols], cut["parameters"], key)
            which = 0 if key == "J" else 1
            compare_one("cut_" + key, rep.sum(-1), co[..., which])
        delta = unit * r[..., None]

        def energy(shift):
            dist = np.linalg.norm(delta + shift, axis=-1)
            return np.einsum("ijk,ijkt->t", kernel.basis(dist, size)[0], co)

        h = 1.0e-5
        fd = np.stack([(energy(-dx) - energy(dx)) / (2 * h) for dx in h * np.eye(3)])
        compare_one("derivative", fd, val[1:], 1.0e-6)
        if check_table:
            i, l = np.unravel_index(np.argmin(r / size), r.shape)
            for u in range(2):
                de, df = table(size[i, l], co[i, l, :, u])
                compare_one("table_energy", de, 0.0, 1.0e-6)
                compare_one("table_force", df, 0.0, 1.0e-5)
    return worst


def signature(root):
    return dict(
        **data.signature(root),
        pilot=c.digest(__file__),
        render=c.digest(export.__file__),
        route=c.digest(routed.__file__),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
    )


def run(root, history, audit):
    sign = signature(root)
    d, z, idx, y, proj, mask = data.inputs(history, audit)
    take = np.arange(0, 18, 3)
    probes = idx[take]
    args = features.pack(d, z, probes, features.cuts(d))
    results = {}
    for name, fn in data.DESIGNS.items():
        full = fn(*args).numpy()
        checked(np.count_nonzero(full[6:]) == 0, "Padded graph leaked")
        w, small = overfit(full[:6], y[take])
        out = dict(fit=small)
        if name == "contact":
            out["validation"] = compare(d, z, probes, w, full[:6], proj, check_table=True)
            print(name, out, flush=True)
            out["compile"] = pilot.graph(fn, args)
        results[name] = out
    print(results)
    return c.save(
        root / "records/pilot.json",
        dict(signature=sign, indices=probes.tolist(), mask=mask, results=results),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "history", "audit"):
        p.add_argument(name, type=Path)
    print(run(**vars(p.parse_args())))
