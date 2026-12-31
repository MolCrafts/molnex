"""Seal two matched 65A readouts and their zero-share controls after graph replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cross_domain.freeze import B8M, PROJECTION
from fixed_fit import publish
from fixed_fit.contract import digest, read, require
from generalization import channels
from medium_fit import geometry, kernel, preflight, replay


def origin():
    return dict(
        base=B8M, channels=digest(Path(channels.__file__)), initial=geometry.BASE, permanent_rank=2
    )


def seal(root, previous, contacts, manual, stamp):
    ready = root / "evidence/readiness.json"
    approval = read(ready)
    proof = preflight.cpu(root, preflight.audit(root, previous, contacts, approval["inputs"]))
    require(approval == proof, "Stale calibration inputs")
    records, sources = replay.choose(root, previous)
    choice = replay.winners(records)
    checked = read(root / "results/replay.json", stamp)
    require(
        checked["base"] == geometry.BASE
        and checked["readiness"] == digest(ready)
        and checked["native"] == proof["native"]
        and sources == checked["sources"]
        and sources["data"] == proof["inputs"]
        and checked["choice"] == choice
        and set(checked["scores"]) == set(kernel.ARMS)
        and checked["eligible"] == replay.gates(choice, checked["scores"]),
        "Development replay or choice mismatch",
    )
    for k, row in records.items():
        replay.compare(checked["scores"][k], row["metrics"])
        require(checked["scores"][k]["step"] == row["step"], "Wrong step")
    matrices = {}
    for k in choice.values():
        w = records[k]["weights"]
        require(w.shape == (1024, 4) and np.isfinite(w).all(), "Bad readout matrix")
        matrices[k] = w
    token = publish.publish(
        root,
        name=kernel.NAME,
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=geometry.PROTOCOL,
        choice=choice,
        origin=origin(),
        matrices=matrices,
        projection=(previous / "release/projection.npz", PROJECTION),
    )
    for k, arm in choice.items():
        w, _ = recover(root, k, token)
        np.testing.assert_array_equal(w, matrices[arm])
    return token


def recover(root, mode, token):
    header = publish.header(root, token, kernel.NAME)
    require(
        header["origin"] == origin()
        and header["protocol"] == geometry.PROTOCOL
        and set(header["choice"]) == set((*kernel.MODES, *kernel.ARMS[:2]))
        and mode in header["choice"],
        "Changed axes or profile",
    )
    key = header["choice"][mode]
    if mode in kernel.MODES:
        require(key in kernel.ARMS[2:] and key.endswith("_" + mode), "Unmatched transfer arm")
    else:
        require(key == mode, "Invalid continuation control")
    return publish.weights(root, header, key, {(1024, 4)}), publish.projection(
        root, header, PROJECTION
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "contacts"):
        p.add_argument(key, type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    print(seal(**vars(p.parse_args())))
