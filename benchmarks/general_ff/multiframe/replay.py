"""Rebuild frozen networks and compare all development optima on the uncompressed ESP grids."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from fixed_fit.selection import audit
from medium.shards import load
from medium.static_tables import charge_checks
from multiframe import kernel, latent, moments
from multiframe.direct import NAMES, ledger
from multiframe.joining import PROTOCOL
from multiframe.training import metric
from nonbonded.identity import digest, read, save
from predict import graph
from reference import DEBYE, ELEMENTS


def score(v):
    e, mu = (np.array(v["first"]) + 2 * np.array(v["alternate"])) / 3
    np.testing.assert_allclose(
        (np.array(v["first"]) + v["alternate"]) / 2, v["paired"], atol=1.0e-10, rtol=0.0
    )
    return e + 3.0 * mu


def trained(work):
    selected, sources = audit(work, kernel.ARMS, kernel.TOTAL, kernel.REPORT, (256, 3), score)
    winner = min(kernel.ARMS, key=lambda k: selected[k]["score"])
    return winner, selected, sources


def merge(w0, matrix):
    if w0.shape != (768,) or matrix.shape != (256, 3) or not np.isfinite(matrix).all():
        raise ValueError("Unknown weight format")
    return w0 + matrix.T.reshape(-1)


@torch.no_grad()
def apply(model, w):
    if w.shape != (768,) or w.dtype != np.float64 or not np.isfinite(w).all():
        raise ValueError("Invalid effective layer")
    block = model.effective.delta
    block.atom.weight.copy_(torch.from_numpy(w[:512])[None])
    block.bond[-1].weight.copy_(torch.from_numpy(w[512:])[None])
    np.testing.assert_array_equal(latent.weights(model), w)


def open_labels(root, stamp):
    records, alt = latent.roster(root)
    ids = [r["uid"] for r in records]
    h = read(root / "cache/direct.json", stamp)
    if h["records"] != ids:
        raise ValueError("Changed fitting set")
    books = {k: ledger(root, k, h["source"][k], ids) for k in NAMES}
    return [v for v in records if v["split"] == "dev"], alt, books


def measures(charges, x, y, mu):
    esp = np.mean((charges @ x[0].charge_design.T - y) ** 2, axis=1)
    dip = np.sum((charges @ x[1] - mu[None] * DEBYE) ** 2, axis=1)
    return np.stack((esp, dip), 1)


def grid_scores(root, row, alt, surfaces, books, charges):
    uid = row["uid"]
    results = []
    for key, g in zip(NAMES, (row, alt[uid]), strict=True):
        p = surfaces[key][uid + "_base_1.6"]
        op = moments.operators(g, p)
        path = root / key / (uid + "_base.npz")
        if digest(path) != books[key]["references"][key][uid]["sha256"]:
            raise ValueError("Changed validation label")
        with np.load(path, allow_pickle=False) as f:
            results.append(measures(charges, op, f["1.6"], f["dipole"]))
        if key == NAMES[0]:
            y, mu, _ = moments.source(g, p)
            mbis = measures(charges, op, y, mu)
    return np.stack([*results, mbis], 1)


@torch.inference_mode()
def charge_block(model, row, base, optima):
    expected, err, _ = latent.capture(model, row, base)
    inputs = graph(row["z"], row["graph"])
    args = [expected[k] for k in ("atom", "bond", "base", "ij", "formal", "eq")]
    charges = []
    for w in optima:
        apply(model, w)
        q = model(inputs, reference=True)["effective"]
        charge_checks(q, row, inputs)
        ref = latent.numpy_readout(*args, w)
        err = max(err, float(abs(q.numpy() - ref).max()))
        charges.append(q.numpy())
    apply(model, base)
    if err > 1.0e-10:
        raise ValueError("Charge table mismatch")
    return charges, expected["original"], err


def replay(root, work, b8m, r1):
    winner, selected, sources = trained(work)
    meta = read(work / "cache/fitting.json", sources["data"])
    if digest(work / "evidence/training.md") != PROTOCOL or meta["protocol"] != PROTOCOL:
        raise ValueError("Protocol changed")
    records, alt, books = open_labels(root, meta["direct"])
    inputs = []
    for key, model_root in zip(kernel.BASES, (b8m, r1), strict=True):
        model, _ = load(
            model_root / "shards/b8m", ELEMENTS, "effective", expected_hash=latent.MODELS[key]
        )
        w0 = latent.weights(model)
        cases = [merge(w0, selected[k]["weights"]) for k in kernel.ARMS if k.startswith(key + "_")]
        inputs.append((model, w0, cases))
    errors = []
    worst = 0.0
    with ExitStack() as stack:
        grids = {k: moments.panel(root, k, stack) for k in NAMES}
        for i, row in enumerate(records, 1):
            active = []
            controls = []
            for model, w0, cases in inputs:
                q, b, e = charge_block(model, row, w0, cases)
                active.extend(q)
                controls.append(b)
                worst = max(worst, e)
            errors.append(grid_scores(root, row, alt, grids, books, np.stack(active + controls)))
            if i % 64 == 0:
                print(i, worst, flush=True)
    tensor = np.stack(errors)
    if tensor.shape != (384, 10, 3, 2):
        raise ValueError("Missing development statistics")
    scores = metric(tensor)
    for k, v in scores.items():
        for field, val in v.items():
            np.testing.assert_allclose(val, selected[k]["metrics"][field], atol=1.0e-8, rtol=0)
        v["step"] = selected[k]["step"]
        print(k, v, flush=True)
    if min(kernel.ARMS, key=lambda k: scores[k]["score"]) != winner:
        raise ValueError("Ambiguous selection")
    controls = metric(tensor[:, 8:], names=kernel.BASES)
    for key in kernel.BASES:
        scores[key] = dict(**controls[key], step=0)
        print(key, scores[key], flush=True)
    path = work / "results/development.npz"
    np.savez(path, squared=tensor)
    info = dict(
        sources=sources,
        choice=winner,
        scores=scores,
        protocol=PROTOCOL,
        error=worst,
        program=digest(Path(__file__)),
        arrays=digest(path),
        records=[r["uid"] for r in records],
    )
    print(winner, save(work / "results/replay.json", info), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "b8m", "r1"):
        p.add_argument(name, type=Path)
    torch.set_num_threads(1)
    replay(**vars(p.parse_args()))
