"""Freeze the outputs before reading the previously unused SPICE confirmation targets."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import h5py
import molpy as mp
import numpy as np
import torch

from charge_projection import bridge, cache, calibrate, population
from charge_projection import transfer as tf
from conformers import pack
from deformation import basis, dataset
from field_response.common import require
from nonbonded.identity import digest, read, save
from response_population import evaluate

SELECT = "ac2277a9083afe895f78265ba187225ded171ce62999fd0392e804cc9a027416"
METHODS = ("r1", "r1_all", "r1_calibrated", "prior", "shared_all", "shared_calibrated")
HISTORY = "c569748e6216e5dc523cb339b8a2edc236dea5d1f1bb55086ad7c96d5766f5c5"


def weights(root, stamp):
    folder = root / "records"
    info = read(folder / "readouts.json", stamp)
    cached = read(folder / "cache.json", info["cache"])
    first = read(folder / "pilot.json", cache.PILOT)
    p = folder / "readouts.npz"
    require(
        info["spec"] == population.SPEC == digest(root / "evidence/spec.md")
        and info["program"] == SELECT == digest(calibrate.__file__)
        and info["arrays"] == digest(p)
        and cached["program"] == calibrate.CODE == digest(cache.__file__)
        and cached["data"] == cache.DATA
        and cached["pilot"] == cache.PILOT
        and first["features"] == digest(bridge.__file__)
        and first["transfer"] == digest(tf.__file__)
        and first["operators"] == digest(calibrate.op.__file__),
        "Unverified calibration",
    )
    name = info["choice"]
    require(calibrate.choose(info["dev"])[0] == name and name in calibrate.GRID, "Wrong recipe")
    use = tf.ids(calibrate.GRID[name][0])
    with np.load(p, allow_pickle=False) as d:
        params = {k: d[k + "." + name] for k in tf.BASES}
    for q in params.values():
        require(
            q.shape == (tf.SIZE,) and np.isfinite(q).all() and not np.any(np.delete(q, use)),
            "Unexpected readout",
        )
    return name, params


def coords(group, r):
    k, n = r["frames"], len(r["z"])
    require(
        group["smiles"].asstr()[0] == r["smiles"]
        and r["net"] == 0
        and r["pool"] == "neutral_confirmation"
        and r["split"] == "dev",
        "Unexpected confirmation example",
    )
    np.testing.assert_array_equal(group["atomic_numbers"][:], r["z"])
    x = pack.field(group, "conformations", (k, n, 3), "bohr")
    return (mp.op.center_points(x)[0]) * pack.BOHR


def case(x, states, w, params):
    scores = {}
    peak = []
    changes = []
    error = 0.0
    for tag in tf.BASES:
        g, weights = states[tag], w[tag]
        label = "prior" if tag == "shared" else "r1"
        scores[label] = basis.base(g, x)
        base = tf.corrected(g, weights, None)
        full = tf.corrected(g, weights, params[tag])
        q = g.q
        delta = full.charges - q
        values = tf.design(g, weights) @ params[tag]
        require(
            abs(delta.sum()) < 1e-9 and np.max(abs(delta)) <= tf.LIMIT + 1e-12,
            "Unbalanced correction",
        )
        peak.append(float(abs(values).max()))
        changes.append(delta)
        first = tf.absolute(g, base, x)
        last = tf.absolute(g, full, x)
        scores[tag + "_all"] = first
        scores[tag + "_calibrated"] = last
        error = max(
            error, float(np.max(np.abs(last - first - tf.field_jacobian(base, x) @ delta)))
        )
    return (
        np.stack([scores[k] for k in METHODS], axis=1),
        peak,
        np.stack(changes, axis=1),
        error,
    )


def compute(a, rows, geometry, name, params):
    models = bridge.load(a)
    results = []
    charges = []
    scales = []
    gap = 0.0
    cases = []
    start = 0
    before = perf_counter()
    for i, g in bridge.sections(models, rows):
        r = rows[i]
        x = geometry(r)
        flags = dataset.screen(r["z"], r["bonds"], x)
        p, amplitude, delta, replay = case(x, g, models[2], params)
        gap = max(gap, replay)
        require(
            np.isfinite(p).all() and gap < 1.0e-9 and p.shape == (r["frames"], len(METHODS), 3),
            "Table replay failed",
        )
        cases.append(
            dict(
                index=i, start=start, frames=len(x), net=r["net"], flags=flags, group=r["group"]
            )
        )
        start += len(x)
        results.append(p)
        charges.append(delta)
        scales.append(amplitude)
        if i % 256 == 0:
            print(i, len(rows), start, gap, round(perf_counter() - before, 1), flush=True)
    require(len(cases) == len(rows) == len({v["group"] for v in cases}), "Coverage error")
    path = a.root / "records" / (a.side + ".npz")
    require(not path.exists(), "Predictions already locked")
    np.savez(
        path,
        values=np.concatenate(results),
        charges=np.concatenate(charges),
        peak=np.asarray(scales),
    )
    print(
        save(
            path.with_suffix(".json"),
            dict(
                program=digest(__file__),
                source=cache.CENSUS if a.side == "confirmation" else HISTORY,
                readout=a.token,
                name=name,
                side=a.side,
                methods=METHODS,
                slots=list(tf.BASES),
                frames=start,
                cases=cases,
                arrays=digest(path),
                peak=gap,
                seconds=perf_counter() - before,
            ),
        )
    )


@torch.inference_mode()
def run(a):
    name, w = weights(a.root, a.token)
    if a.side == "confirmation":
        require(
            digest(a.source) == pack.SOURCE == population.roster.SOURCE, "Different SPICE input"
        )
        book = read(a.root / "records/roster.json", cache.CENSUS)
        require(
            book["program"] == digest(population.__file__) and book["source"] == pack.SOURCE,
            "Changed split",
        )
        with h5py.File(a.source, "r") as f:
            compute(a, book["confirmation"], lambda r: coords(f[r["uid"]], r), name, w)
    else:
        rows, p = evaluate.data(a.source)
        with np.load(p, allow_pickle=False) as f:
            pos = f["coords"]

        def positions(r):
            i, k, n = r["offset"], r["frames"], len(r["z"])
            return pos[i : i + k * n].reshape(k, n, 3)

        compute(a, [r for r in rows if r["primary"]], positions, name, w)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "dev", "student", "compact", "source"):
        p.add_argument(k, type=Path)
    p.add_argument("token")
    p.add_argument("side", choices=("confirmation", "historical"))
    run(p.parse_args())
