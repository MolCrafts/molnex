"""Score the locked harmonic tables on the exact geometries and references used by 81."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bond_harmonics import export, fit, head, inputs
from intra_scale import plan, seal
from intra_scale import score as parent
from torsion_scan import common as c

LOCK = "78d9358998ed641beb25f1c7b3b9ab99291348bc80f547baf682c7784c3e6138"
METHODS = (*seal.ALL, *head.MODES)
CHECKS = (*METHODS, "reference")


def residual(row, ref):
    e = np.asarray(row["energy"], float) - ref["energy"]
    t = np.asarray(row["torque"], float) - ref["torque"]
    c.require(np.isfinite(e).all() and np.isfinite(t).all(), "Non-finite differences")
    return e, t


def mixed(e, t):
    """Residual orthogonal to additive f(CC) + g(CO), and each torque's own-axis mean.

    These are RMSE lower bounds. Energy and torque projections are deliberately
    unconstrained with respect to each other. A conservative potential can only
    achieve the same or a greater residual on this grid.
    """
    e, t = map(np.asarray, (e, t))
    c.require(e.shape == (96,) and t.shape == (96, 2), "Partial surface")
    axis = plan.MAP.reshape(12, 8, 2)
    c.require(
        np.ptp(axis[:, :, 0], axis=1).max() == 0.0 and np.ptp(axis[:, :, 1], axis=0).max() == 0.0,
        "Map ordering",
    )
    E = e.reshape(12, 8)
    T = t.reshape(12, 8, 2)
    coupled = E - E.mean(0, keepdims=True) - E.mean(1, keepdims=True) + E.mean()
    change = T.copy().astype(float)
    change[:, :, 0] -= T[:, :, 0].mean(1, keepdims=True)
    change[:, :, 1] -= T[:, :, 1].mean(0, keepdims=True)
    return coupled.ravel(), change.reshape(96, 2)


def rms(arr):
    return float(np.sqrt(np.mean(arr**2)))


def bounds(surfaces):
    report = {}
    for k, rows in surfaces.items():
        base = rows["base"]
        err_e, err_t = residual(base, rows["reference"])
        if k == parent.MAP:
            e, t = mixed(err_e, err_t)
            changes = {}
            for name in head.MODES:
                x, y = mixed(*residual(rows[name], base))
                changes[name] = dict(energy=float(abs(x).max()), torque=float(abs(y).max()))
                c.require(max(changes[name].values()) < 1.0e-8, "Nonadditive harmonic increment")
            report[k] = dict(
                energy_rmse=rms(e),
                torque_rmse=rms(t),
                per_axis=[rms(a) for a in t.T],
                peak=float(abs(e).max()),
                energy=e.tolist(),
                torque=t.tolist(),
                changes=changes,
            )
            continue
        diff = residual(rows["control"], base)
        for x in diff:
            np.testing.assert_allclose(x, np.roll(x, 8, axis=0), atol=1.0e-8, rtol=0.0)
        report[k] = dict(energy_mae=fit.floor(err_e), torque_mae=fit.floor(err_t[:, 0]))
        for metric in parent.CRITERIA:
            c.require(
                parent.compare(rows["control"], rows["reference"])[metric] + 1.0e-8
                >= report[k][metric],
                "Broken periodic lower bound",
            )
    return report


def minimum(k, row, ref):
    angle = np.rad2deg(plan.angle_array(k)[: plan.nprimary(k)])
    idx = int(np.argmin(row["energy"]))
    target = int(np.argmin(ref["energy"]))
    # A distant degenerate minimum can be physically equivalent. Report the
    # energy cost too so a raw angular difference is not overinterpreted.
    return dict(
        deg=np.round(angle[idx], 6).tolist(),
        difference=np.round(abs((angle[idx] - angle[target] + 180) % 360 - 180), 6).tolist(),
        cost=float(ref["energy"][idx] - ref["energy"][target]),
        predicted_cost=float(row["energy"][target] - row["energy"][idx]),
    )


def macro(rows):
    c.require(len(rows) > 0, "No scores")
    return {
        m: {metric: float(np.mean([x[m][metric] for x in rows])) for metric in parent.METRICS}
        for m in METHODS
    }


def evaluate(curves, locked):
    c.require(
        set(curves) == set(plan.TEST)
        and set(locked) == set(head.MODES)
        and all(set(v) == set(curves) for v in locked.values()),
        "Missing scan",
    )
    profiles = {}
    surfaces = {}
    for k in plan.TEST:
        c.require(set(curves[k]) == set(parent.METHODS), "Missing baseline")
        series = dict(curves[k])
        for mode in head.MODES:
            p = locked[mode][k]
            row = parent.centered(k, p)
            c.require(p["projection"] == row["projection"], "Changed probe result")
            series[mode] = row
        ref = series["reference"]
        profiles[k] = {
            m: dict(parent.compare(row, ref), minimum=minimum(k, row, ref))
            for m, row in series.items()
        }
        surfaces[k] = series
    mol = {n: macro([profiles[k] for k in plan.AXES if k.split("-")[0] == n]) for n in plan.NAMES}
    groups = dict(
        new=macro([mol[n] for n in plan.NEW]),
        same_graph=macro([v for n, v in mol.items() if n not in plan.NEW]),
        all_graphs=macro(list(mol.values())),
        surface=macro([profiles[parent.MAP]]),
    )
    changes = {
        n: {q: v["multiple"][q] - v["base"][q] for q in parent.CRITERIA} for n, v in mol.items()
    }
    worst = {q: max(changes, key=lambda n: changes[n][q]) for q in parent.CRITERIA}
    peak = {
        m: max(v[m]["projection"] for k, v in surfaces.items() if k != parent.MAP) for m in CHECKS
    }
    return dict(
        groups=groups,
        molecules=mol,
        deltas=changes,
        worst=worst,
        profiles=profiles,
        curves=surfaces,
        bounds=bounds(surfaces),
        checks=peak,
    )


def run(root, existing, stamp):
    inputs.verify(root)
    lock = c.read(root / "evidence/predictions.json", LOCK)
    c.require(
        lock["sources"] == inputs.sources()
        and lock["head"] == export.FIT
        and lock["export"] == c.digest(export.__file__),
        "Changed exporter",
    )
    p = c.read(existing / "records/scores.json", stamp)
    c.require(
        p["spec"] == plan.SPEC
        and p["design"] == inputs.TEST
        and p["predictions"] == inputs.PRED
        and p["source"] == c.digest(parent.__file__)
        and p["quantum"]["points"] == 356,
        "Changed 81 scoring",
    )
    scores = evaluate(p["curves"], lock["scores"]["test"])
    for k, v in scores["groups"].items():
        c.require(all(v[m] == p["groups"][k][m] for m in seal.ALL), "Mismatched baseline weights")
    record = dict(
        spec=inputs.SPEC, parent=stamp, predictions=LOCK, source=c.digest(__file__), **scores
    )
    print(scores["groups"]["new"], scores["worst"], scores["checks"])
    print(c.save(root / "records/scores.json", record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("existing", type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
