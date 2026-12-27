"""Fit a fixed factorial design on fit pairs only, then write all held-out predictions."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve

from nonbonded.identity import digest, read, save
from radial_roles import check, overlap
from split_readout import assemble, features, fit, labels, metrics, pilot, predict, revisit
from split_readout import kernel as k
from split_readout.kernel import checked

LEVELS = (("60", "78"), ("r", "x"), ("C", "T"))
NAMES = tuple("".join(v) for v in product(*LEVELS))
MAIN = "78xC"
KINDS = ("s", "p")
PHASES = ("dev", "confirm")


def solve(x, y):
    checked(
        x.shape == (len(y), 4, k.FEATURES)
        and y.shape == (len(x), 4, 8)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and x.dtype == y.dtype == np.float64
        and len(x) > 0,
        "Invalid paired operator",
    )
    norm = np.array([1, *([k.SCALE] * 3)])[None, :, None]
    a = (x * norm).reshape(-1, k.FEATURES)
    b = (y * norm).reshape(-1, y.shape[2])
    gram = (a.T @ a) / len(y)
    reg = gram.copy()
    reg.flat[:: len(reg) + 1] += k.L2
    rhs = a.T @ b / len(y)
    factor = cho_factor(reg, lower=True)
    w = cho_solve(factor, rhs)
    residual = float(abs(reg @ w - rhs).max())
    checked(residual < 1e-9 and np.isfinite(w).all(), "Unstable solution")
    bounds = np.linalg.eigvalsh(reg)[[0, -1]]
    return w, dict(
        maximum=float(abs(w).max()),
        residual=residual,
        condition=float(bounds[1] / bounds[0]),
        dof=float(np.trace(cho_solve(factor, gram))),
    )


def regression(d, train, x, z, j):
    idx = train["indices"]
    values = metrics.baseline(d)
    total = d["target"][idx]
    jpred = values["j72"][idx] + x[idx] @ j
    labels_by_kind = {"C": train["remainder"], "T": total - jpred}
    outputs = {}
    audit = {}
    for family, mat in (("r", x), ("x", z)):
        names = [name for name in NAMES if name[2] == family]
        y = np.stack(
            [
                labels_by_kind[name[-1]] - values["r" + mode + name[:2]][idx]
                for name in names
                for mode in KINDS
            ],
            axis=-1,
        )
        w, info = solve(mat[idx], y)
        audit[family] = info
        for i, name in enumerate(names):
            outputs[name] = w[:, 2 * i : 2 * i + 2].copy()
    return outputs, audit


def predict_aligned(roots, phase, base, x, z, weights, j):
    previous, ids, _ = predict.sealed(roots, check.LOCK, phase)
    rows = metrics.baseline(base)
    for name, arr in rows.items():
        np.testing.assert_array_equal(arr, previous[name])
    rows["j88"] = rows["j72"] + x @ j
    np.testing.assert_allclose(rows["j88"], previous["j88"], atol=1.0e-9, rtol=0)
    matrix = {"r": x, "x": z}
    made = {"j88": rows["j88"]}
    for name in NAMES:
        delta = matrix[name[2]] @ weights[name]
        for i, mode in enumerate(KINDS):
            other = rows["r" + mode + name[:2]] + delta[:, :, i]
            made["r" + mode + name] = other
            made[mode + name] = rows["j88"] + other
    for mode in KINDS:
        made[mode + "keep"] = rows[mode + "78"]
        made["r" + mode + "keep"] = made[mode + "keep"] - rows["j88"]
        for prefix in (mode, "r" + mode):
            np.testing.assert_allclose(
                made[prefix + "60rC"], previous[prefix + "88"], atol=1.0e-7, rtol=0
            )
    checked(
        all(v.shape == x.shape[:2] and np.isfinite(v).all() for v in made.values()),
        "Invalid numerical result",
    )
    return made, ids


def batch(fn, d, z):
    indices = np.arange(len(d["n"]))
    x = np.concatenate(list(features.blocks(d, z, indices, fn=fn)))
    test = indices[::177]
    checked(x.shape == (len(indices), 4, k.FEATURES) and np.isfinite(x).all(), "Incomplete matrix")
    parity = overlap.parity(d, z, test, x[test])
    return x, parity


def inputs(source):
    d = pilot.load(source)
    train = labels.load(source, "fit", check.FIT)
    fit.validate_pose_labels(d, train, "fit")
    np.testing.assert_array_equal(train["indices"], np.arange(7296))
    old = assemble.load(source, fit.DESIGN)
    fixed, transform, _ = fit.load(source, check.WEIGHT, controls=False)
    for key, value in transform.items():
        np.testing.assert_array_equal(value, old[key])
    return d, train, old, fixed


def stamp(root):
    return dict(
        proof=check.signature(root),
        train=digest(Path(__file__)),
        predict=digest(predict.__file__),
        metrics=digest(metrics.__file__),
        fit=digest(fit.__file__),
        family=list(NAMES),
        main=MAIN,
        rate=list(overlap.RATES),
        reference=overlap.REFERENCE,
    )


def run(root, source, pin):
    start = perf_counter()
    check.verify(root, pin)
    release = root / "release"
    checked(not release.exists(), "No replacement")
    d, train, old, fixed = inputs(source)
    j = fixed[:, 0]
    fn = torch.compile(overlap.design, dynamic=False, fullgraph=True)
    overlap_fit, parity = batch(fn, d, old["site"])
    t = perf_counter()
    weights, info = regression(d, train, old["x"], overlap_fit, j)
    elapsed = perf_counter() - t
    agreement = float(np.max(abs(weights["60rC"] - fixed[:, 1:])))
    checked(agreement < 1.0e-7, "Old 88 readout was not recovered")
    print("solve", info, "replica", agreement, flush=True)
    dev = np.flatnonzero(d["dev"])
    reference = revisit.load(source, predict.REVISIT)
    test, extra = batch(fn, reference, reference["site"])
    rows = {}
    preds = {}
    for phase in PHASES:
        if phase == "dev":
            base = {
                key: d[key][dev]
                for key in ("cloud", "r1", "induced", "m60", "s60", "m65", "s65", "m78", "s78")
            }
            x, z = old["x"][dev], overlap_fit[dev]
        else:
            base = reference
            x, z = reference["x"], test
        pred, ids = predict_aligned(source, phase, base, x, z, weights, j)
        preds[phase] = {**pred, **ids}
        rows[phase] = dict(n=len(x), pairs=len(ids["indices"]), models=sorted(pred))
    release.mkdir()
    # The runtime contains only J and the two default incremental readouts.
    np.savez(release / "readout.npz", coefficients=np.column_stack([j, weights[MAIN]]))
    np.savez(release / "controls.npz", **weights)
    for phase, arrays in preds.items():
        np.savez(release / (phase + ".npz"), **arrays)
    files = {p.name: digest(p) for p in release.glob("*.npz")}
    result = dict(
        inputs=stamp(root),
        calibration=pin,
        agreement=agreement,
        fit_rows=len(train["indices"]),
        solver=info,
        duration=elapsed,
        seconds=perf_counter() - start,
        source="retrospective",
        cases=rows,
        sizes=[1200, 1200, 1200],
        checks=[parity, extra],
        files=files,
        targets=False,
        md_enabled=False,
    )
    print(save(release / "lock.json", result))


def sealed(root, pin):
    output = root / "release"
    info = read(output / "lock.json", pin)
    check.verify(root, info["calibration"])
    checked(
        pin
        and info["inputs"] == stamp(root)
        and not info["targets"]
        and not info["md_enabled"]
        and info["agreement"] < 1.0e-7
        and info["fit_rows"] == 7296
        and set(info["files"]) == {"readout.npz", "controls.npz", "dev.npz", "confirm.npz"}
        and all(digest(output / f) == h for f, h in info["files"].items()),
        "Stale or incomplete release",
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin")
    run(**vars(parser.parse_args()))
