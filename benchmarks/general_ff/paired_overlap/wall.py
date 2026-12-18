"""Inspect the projected central potential, for observed pairs and short radial scans.

Includes the point monopoles, spherical penetration, and 78A repulsion and
dispersion. It omits all directional multipoles and the induced solve. Individual
radial signs do not determine the fragment's force.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from field_response import common as c
from generalization.organic import RADII
from geometry_audit import sensitivity as s
from medium_contacts import panel
from native_release import finite
from nonbonded import pair_export
from paired_overlap import export, kernel, train
from split_readout import kernel as k
from split_readout import predict, routed
from split_readout.kernel import checked

RATIOS = (0.45, 0.50, 0.55, 0.60, 0.64, 0.67, 0.70, 0.74, 0.80, 0.90, 1.0, 1.2)


def radii(na, nb, z, w):
    return np.array([RADII[i] + RADII[j] for i in z for j in w]).reshape(na, nb)


def assemble(tables, xyz):
    a, b = tables.values()
    n, m = len(a["z"]), len(b["z"])
    co = np.asarray(a["contact_readout"])
    checked(co.shape == (n, m, len(kernel.SCALES)), "Bad paired template")
    u = np.array([finite.pair((a, i), (b, j)) for i, j in np.ndindex((n, m))])
    v = np.array([finite.pair((b, j), (a, i)) for i, j in np.ndindex((n, m))])
    xyz = np.asarray(xyz, dtype=float)
    checked(xyz.shape == (n + m, 3), "Bad paired geometry")
    dist = mp.Box(mp.core.Cell.undefined()).pairwise_distances(xyz[:n], xyz[n:])
    checked(np.isfinite(dist).all() and np.all(dist > 0), "Invalid contact distance")
    size = radii(n, m, a["z"], b["z"])
    return dict(
        u=u,
        v=v,
        w=co.reshape(-1, 4),
        size=size.ravel(),
        d=dist.ravel(),
        z=np.repeat(a["z"], m),
        other=np.tile(b["z"], n),
    )


def forces(batch):
    u, v = batch["u"].T, batch["v"].T
    size, w = batch["size"], batch["w"]
    x = np.vstack([batch["d"], np.full(len(w), 1.40), np.asarray(RATIOS)[:, None] * size])
    v0, f0 = pair_export.pair_value(x, u, v, finite.ELECTRIC, taper=16.0, cut=19.0)
    val, grad = kernel.basis(x, size)
    charge = finite.ELECTRIC * u[0] * v[0]
    e = v0 + charge / x
    f = f0 + charge / x**2
    after = e + np.einsum("nbk,bk->nb", val, w)
    change = np.einsum("nbk,bk->nb", grad, w)
    checked(np.isfinite([e, f, after, change]).all(), "Nonfinite central table")
    return x, f, change, after


def describe(batch, arrays, mask):
    x, f, delta, e = [v[:, mask] for v in arrays]
    result = {}
    for i, key in enumerate(("observed_near", "r1.4", *(f"u{r:.2f}" for r in RATIOS))):
        new = f[i] + delta[i]
        change = (f[i] > 0) & (new < 0)
        strong = (f[i] >= 1.0) & (new <= -1.0)
        worst = int(np.argmin(new))
        result[key] = dict(
            n=len(new),
            original_negative=int((f[i] < 0).sum()),
            negative=int((new < 0).sum()),
            new_attraction=int(change.sum()),
            strong_reversal=int(strong.sum()),
            worst_reversal=float(new[change].min()) if change.any() else None,
            min_force=float(new[worst]),
            min_energy=float(e[i].min()),
            max_movement=float(abs(delta[i]).max()),
            origin=[int(batch[k][mask][worst]) for k in ("index", "z", "other")],
            distance=float(x[i, worst]),
        )
    return result


def run(a):
    doc = panel.inputs(a.contacts)
    w = train.sealed(a.root, a.pin, "weights")
    el = list(k.ELEMENTS)
    graphs = routed.Graphs(a.weights, el, ["J"])
    matrix, proj, short = export.inventory(w["contact"], w, a.short)
    graphs.enabled = ("S", "P")
    graphs.matrices.update(short)
    results = {}
    for mode in ("S", "P"):
        gen = export.Generator(graphs, mode, routed.select(matrix, proj, el, mode), a.pin)
        results[mode] = {}
        for part, count in train.COUNTS.items():
            base, ids, _ = predict.sealed(a.history, s.LOCK, part)
            pred = train.sealed(a.root, a.pin, part)
            peak = 0.0
            records = []
            for i, (index, r) in enumerate(panel.selected(doc, part, count)):
                row = panel.pair_data(doc, index, i)
                checked(row["key"] == ids["keys"][i], "Observation order")
                items = {
                    name: (smiles, None)
                    for name, smiles in zip(("left", "right"), row["molecules"], strict=True)
                }
                tables = gen.tables(items, gen.mode)
                xyz = np.asarray(row["x"])
                energy, atom = export.analytic(xyz, *tables.values())
                values = np.column_stack((energy, atom[:, row["n"] :].sum(1)))
                expected = (pred["contact_" + mode.lower()] - base[mode.lower() + "78"])[
                    3 * i : 3 * i + 3
                ]
                peak = max(peak, float(abs(values - expected).max()))
                t = assemble(tables, xyz[0])
                records.append(dict(**t, index=np.full(len(t["w"]), index)))
            checked(peak < 1.0e-8, ("Packed prediction changed", peak))
            allpairs = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
            heavy = (allpairs["z"] > 1) & (allpairs["other"] > 1)
            blocks = [
                forces({k: t[start : start + 4096] for k, t in allpairs.items()})
                for start in range(0, len(heavy), 4096)
            ]
            calculated = tuple(np.concatenate([a[i] for a in blocks], axis=1) for i in range(4))
            out = {
                name: describe(allpairs, calculated, sel)
                for name, sel in (("heavy", heavy), ("hydrogen", ~heavy))
            }
            results[mode][part] = dict(peak=peak, panels=out, atom_pairs=len(heavy), pairs=count)
            print(
                mode,
                part,
                peak,
                len(heavy),
                {
                    k: [v[t]["strong_reversal"] for t in ("r1.4", "u0.60", "observed_near")]
                    for k, v in out.items()
                },
            )
    print(
        c.save(
            a.root / "records/wall.json",
            dict(
                pin=a.pin,
                code=c.digest(__file__),
                history=s.LOCK,
                results=results,
                interpretation="central_only",
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "history", "contacts", "short", "weights"):
        p.add_argument(key, type=Path)
    p.add_argument("pin")
    run(p.parse_args())
