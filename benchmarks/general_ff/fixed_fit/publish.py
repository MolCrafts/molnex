"""Sign a verified choice into a minimal local readout artifact, before scoring any holdout."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from fixed_fit.contract import digest, read, require, save
from fixed_fit.selection import verify

SCHEMA = "molnex.static-readout.v1"


def publish(
    root, *, name, program, manual, replay, protocol, origin, choice, matrices, projection=None
):
    h = verify(root, replay, protocol)
    require(
        h["program"] == digest(program)
        and h["choice"] == choice
        and h["protocol"] == protocol
        and digest(root / "results/development.npz") == h["arrays"],
        "Changed development replay",
    )
    require(
        len(manual) == 64 and manual == digest(root / "evidence/freeze.md"), "Unsigned selection"
    )
    require(
        set(matrices) == set(choice.values())
        if isinstance(choice, dict)
        else set(matrices) == {choice},
        "Unexpected arm",
    )
    out = root / "release"
    require(not (out / "manifest.json").exists(), "Already sealed")
    out.mkdir(exist_ok=True)
    columns = {}
    for k, w in matrices.items():
        path = out / (k + ".npy")
        require(
            w.ndim in (1, 2)
            and w.dtype == np.float64
            and np.isfinite(w).all()
            and path.parent == out,
            "Invalid parameters",
        )
        np.save(path, np.asarray(w, dtype="<f8"), allow_pickle=False)
        columns[k] = dict(shape=list(w.shape), sha256=digest(path), step=h["scores"][k]["step"])
    basis = None
    if projection is not None:
        src, key = projection
        require(digest(src) == key, "Stale projection matrix")
        shutil.copyfile(src, out / "projection.npz")
        basis = digest(out / "projection.npz")
        require(basis == key, "Projection copy failed")
    return save(
        out / "manifest.json",
        dict(
            schema=SCHEMA,
            task=name,
            freeze=manual,
            protocol=protocol,
            replay=replay,
            projection=basis,
            origin=origin,
            selection=h["sources"]["selection"],
            choice=choice,
            build=digest(Path(__file__)),
            tables=columns,
        ),
    )


def header(root, expected, name):
    require(isinstance(expected, str) and len(expected) == 64, "Need a frozen artifact digest")
    info = read(root / "release/manifest.json", expected)
    require(info["schema"] == SCHEMA and info["task"] == name, "Wrong readout")
    return info


def weights(root, record, arm, allowed):
    info = record["tables"][arm]
    path = root / "release" / (arm + ".npy")
    require(path.parent == root / "release" and digest(path) == info["sha256"], "Changed readout")
    matrix = np.load(path, allow_pickle=False)
    require(
        matrix.dtype == np.float64
        and list(matrix.shape) == info["shape"]
        and matrix.shape in allowed
        and np.isfinite(matrix).all(),
        "Different weight format",
    )
    return matrix


def projection(root, record, expected):
    path = root / "release/projection.npz"
    require(record["projection"] == expected == digest(path), "Changed projection")
    with np.load(path, allow_pickle=False) as f:
        raw = dict(f)
    require(
        raw["center"].shape == (512,)
        and raw["projection"].shape == (512, 128)
        and all(np.isfinite(v).all() for v in raw.values()),
        "Invalid basis",
    )
    return raw
