"""Fit only the observable part of the fixed graph readout, then seal both exports."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from axis_support import census
from field_response import common as c
from field_response.common import require
from molecular_anchor import calibrate, data, graph
from molecular_anchor import operator as op
from native_flexible import axes_native
from native_quadrupole import projection
from recorded_sources import sources_for

PILOT = "ff57612e8ef5621ddeaf854cc3caf1f446b836554a621423033e71fe7e66c1f7"
MODES = ("parent", "reduced", "direct", "projected")


def signature(code=c.digest):
    return dict(
        implementation=code(__file__),
        calibration=PILOT,
        operators=calibrate.signature(code),
        derivatives=code(census.__file__),
        frames=code(axes_native.__file__),
    )


def solve(a, b, l2):
    require(
        l2 > 0 and len(a) == len(b) and np.isfinite(a).all() and np.isfinite(b).all(),
        "Finite ridge input",
    )
    g = a.T @ a
    g.flat[:: len(g) + 1] += l2
    rhs = a.T @ b
    w = (
        torch.cholesky_solve(
            torch.from_numpy(rhs[:, None]), torch.linalg.cholesky(torch.from_numpy(g))
        )
        .numpy()
        .ravel()
    )
    residual = a @ w - b
    stationarity = float(abs(a.T @ residual + l2 * w).max())
    obj = float(residual @ residual + l2 * (w @ w))
    require(stationarity < 1e-9 and obj <= b @ b + 1e-10, "Linear solve failed")
    return w, dict(
        objective=obj,
        initial=float(b @ b),
        data=float(residual @ residual),
        regularization=float(l2 * (w @ w)),
        first_order=stationarity,
        norm=float(np.linalg.norm(w)),
        parameters=len(w),
    )


def predict(sm, w):
    u = sm.raw(w)
    v = sm.projector @ u
    ap = np.max(abs(sm.a @ (u - v)), initial=0)
    cut = np.max(abs(sm.raw(w, False) - u), initial=0)
    off = float(np.linalg.norm(u - v))
    rank = len(sm.spectrum)
    cond = float(sm.spectrum[0] / sm.spectrum[-1]) if rank else None
    require(
        ap < 1e-8 and cut < 1e-10 and abs(u @ u - (v @ v + off**2)) < 1e-9,
        "Unequal template or graph slice",
    )
    return dict(direct=sm.emit(u), projected=sm.emit(v)), dict(
        dof=len(u),
        rank=rank,
        nullity=len(u) - rank,
        condition=cond,
        minimum=float(sm.spectrum.min()) if rank else None,
        raw=float(np.linalg.norm(u)),
        visible=float(np.linalg.norm(v)),
        unseen=off,
        template=float(ap),
        weights=int(np.any(sm.features != 0, axis=0).sum() * len(np.unique(sm.components))),
        slice=float(cut),
    )


def check(item, stats, w, rng):
    parent, x, h, ties = item
    sm = data.build(item, stats)
    coeff, report = predict(sm, w)
    moments = {"parent": op.measured(parent, x), "reduced": sm.origin}
    native = value = 0.0
    delta = sm.a @ sm.raw(w)
    shaken = x + rng.normal(size=x.shape) * 0.01
    moved = []
    for mode, arr in coeff.items():
        row = dict(parent, coeff=arr.tolist())
        measured = op.measured(row, x)
        np.testing.assert_allclose(measured, sm.origin + delta, atol=1e-8, rtol=0)
        render = projection.render(row, x)
        value = max(value, *axes_native.errors(render, x[None]))
        native = max(native, census.native_error(render, x, rng))
        moved.append(op.measured(row, shaken))
        moments[mode] = measured
    gap = moved[0] - moved[1]
    report.update(
        native=native,
        value=value,
        perturbed_dipole=float(np.linalg.norm(gap[:3])),
        perturbed_quadrupole=float(np.linalg.norm(gap[3:])),
    )
    require(value < 1e-10 and native < 1e-6, "Native representation mismatch")
    return dict(
        coefficients={k: v.tolist() for k, v in coeff.items()},
        moments={k: v.tolist() for k, v in moments.items()},
        audit=report,
    )


def lock(root, stamp):
    d = c.read(root / "records/predictions.json", stamp)
    path = root / "records/weights.npz"
    require(
        d["signature"] == signature(sources_for(root / "records/predictions.json"))
        and d["weights"] == c.digest(path)
        and not d["release"]
        and len(d["tables"]) == sum(graph.COUNT.values()),
        "Broken fit lock",
    )
    with np.load(path, allow_pickle=False) as z:
        w = z["w"]
        stats = {k: z[k] for k in ("mean", "scale", "counts")}
    return d, w, stats


def run(root, contacts, prior):
    proof = c.read(root / "records/calibration.json", PILOT)
    require(
        proof["signature"]
        == calibrate.signature(sources_for(root / "records/calibration.json"))
        and proof["compiler"] == {"graphs": 1, "breaks": 0}
        and len(proof["probes"]) == 6,
        "Invalid calibration",
    )
    sources, stats, train = data.load(root, contacts, prior)
    t0 = perf_counter()
    a, b, scale = data.training(sources, stats, train)
    t1 = perf_counter()
    solution, report = solve(a, b, op.L2)
    w = solution.reshape((5, op.WIDTH))
    t2 = perf_counter()
    report.update(
        fit=len(train), scale=scale.tolist(), l2=op.L2, features=t1 - t0, solve=t2 - t1
    )
    print(report, flush=True)
    results = {}
    rng = np.random.default_rng(10802)
    for k, v in sources.items():
        results[k] = check(v, stats, w, rng)
        if len(results) % 64 == 0:
            print(len(results), flush=True)
    report.update(export_checks=perf_counter() - t2)
    path = root / "records/weights.npz"
    require(not path.exists(), "Previous weights")
    np.savez(path, w=w, **stats)
    print(
        c.save(
            root / "records/predictions.json",
            dict(
                weights=c.digest(path),
                signature=signature(),
                report=report,
                tables=results,
                release=False,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "prior"):
        parser.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
