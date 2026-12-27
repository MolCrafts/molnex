"""Diagnose numerical differences in the native periodic AMOEBA pilot only."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_tables.periodic import pair
from nonbonded.identity import digest, read, save
from nonbonded.induction import ELECTRIC
from nonbonded.pair_export import pair_value
from polar_box import reference

PILOTS = {
    "pilot5": "a76003f725d8d16f39146794a18c58c1a7712c73de3d6be7d41993ecad736cec",
    "pilot1": "ecdeed9c05a58e8f2ba1a9a6278e387b9968e9c11eda3c157ad93305cf1038da",
    "pilot2": "31d0d911a9a077ee67bbfcb8892583e41700b445829e77b058ab2a3d2974cf1b",
    "pilot3": "1b2f2c97b45818f31a213a541bcddd308384974de1ad07ed7f5ca3ddd6e95a93",
    "pilot4": "193513e8f5a9575cf9db105546e7bf43e3df78d7d282c1faedc25f804f8c881a",
}


def unscaled(x, args):
    """Force missing if the reciprocal charge potential lacks its unit factor.

    This prediction uses explicit k vectors. It is a diagnostic only and is
    never added to an engine calculation or used to accept a simulation.
    """
    u = reference.components(torch.from_numpy(x), *args)[-1].numpy().reshape(-1, 3)
    q = args[5].numpy()
    k, c = (p.numpy() for p in args[-2:])
    phi = x[0] @ k.T
    a, b = np.cos(phi), np.sin(phi)
    response = (a * (q @ a) + b * (q @ b)) * (u @ k.T)
    return (1.0 - ELECTRIC) * ((response * c) @ k)


def internal(params, x):
    total = 0.0
    for instance in params["instances"]:
        t = params["templates"][instance["name"]]
        origin = instance["start_id"] - 1
        for i, j in t["bonds"]:
            r = np.linalg.norm(x[origin + i] - x[origin + j])
            total += float(
                pair_value(np.array([r]), pair((t, i), (t, j)), pair((t, j), (t, i)), ELECTRIC)[0][
                    0
                ]
            )
    return total


def read_case(folder, signature):
    h = read(folder / "inference.json", signature)
    deck = read(folder / "deck.json", h["deck"])
    params = read(folder / "parameters.json", deck["parameters"])
    out = folder / "mp"
    log = out / "log.lammps"
    dump = out / "frames.dump"
    if (
        deck["steps"] != 0
        or any(digest(out / name) != key for name, key in deck["files"].items())
        or read(out / "summary.json")["inputs"] != deck["files"]
    ):
        raise ValueError("Expected a verified single point")
    t = mp.io.read_lammps_log(log).runs[0].thermo.rows
    f = mp.io.read_lammps_dump(dump)
    z = np.column_stack([f["atoms"][k] for k in ("xu", "yu", "zu", "fx", "fy", "fz")])
    if len(t) != 1 or t.shape[1] != 9 or z.shape != (deck["atoms"], 6) or not np.isfinite(z).all():
        raise ValueError("Invalid output")
    return (
        params,
        z[:, :3].copy(),
        z[:, 3:],
        t[0],
        dict(log=digest(log), dump=digest(dump), deck=h["deck"]),
    )


def run(root, stages):
    base = root / "cases/26A"
    indices = {k: read(base / k / "index.json", PILOTS[k]) for k in stages}
    results = {}
    for name in ("water", "mix"):
        rows = {}
        for stage, h in indices.items():
            params, x, f, t, info = read_case(base / stage / name, h["cases"][name])
            if not rows:
                ref = x
                canonical = params
                args, _ = reference.constants(params, x[None], 0.36)
                energy, force, checks = reference.audit(params, x[None], verify=False)
                estimate = unscaled(x[None], args)
                bond = internal(params, x)
            np.testing.assert_array_equal(x, ref)
            if params != canonical:
                raise ValueError("Not using the same physical model")
            error = t[[7, 8, 3]] - energy[0]
            delta = f - force[0]
            peak = float(abs(delta).max())
            predicted = float(abs(delta - estimate).max())
            rows[stage] = dict(
                **info,
                errors=error.tolist(),
                total=float(t[1] - energy.sum()),
                force=peak,
                net=float(abs(f.sum(0)).max()),
                unscaled_residual=predicted,
            )
            print(
                name,
                stage,
                "E",
                np.round(error, 8),
                "F",
                peak,
                "unscaled_residual",
                predicted,
                flush=True,
            )
        results[name] = dict(rows=rows, energy=energy[0].tolist(), checks=checks, bonds=bond)
    report = dict(
        stamps={k: PILOTS[k] for k in stages},
        result=results,
        reference=digest(Path(reference.__file__)),
        code=digest(Path(__file__)),
    )
    print(save(root / "records" / ("pilot-" + stages[-1] + ".json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stages", nargs="+")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
