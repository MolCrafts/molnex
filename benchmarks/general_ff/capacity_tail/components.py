"""Exact charge-branch reconstruction on historical graphs. No electronic targets are loaded."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from chemistry import mapped_mol
from compact_flow import fit
from compact_prior import model
from compact_response import encoder
from compression import activations
from deformation import basis, frozen
from field_response.common import require
from medium import batch
from medium.model import average
from network import group_mean
from nonbonded.identity import digest, read, save
from predict import axes_for
from reference import DEBYE
from response_population import evaluate, statistics_panel

SPEC = "9bb2b7c9b1254c429d46c885f4cd9e7f35301cda2c1b89e64c6c09afaf581ed2"
PRED = "c569748e6216e5dc523cb339b8a2edc236dea5d1f1bb55086ad7c96d5766f5c5"
NAMES = ("bond", "collective", "dipole", "deformation")


def size(conj):
    if not len(conj):
        return 0
    rows = mp.core.AtomPartition(np.asarray(conj).reshape(-1))
    top = mp.core.Topology(rows.n_classes)
    top.add_bonds(rows.indices.reshape(-1, 2).tolist())
    return int(mp.core.AtomPartition(top.connected_components()).counts.max())


def describe(m):
    z = chemistry.numbers(m)
    heavy = [j for j, k in enumerate(z) if k > 1]
    charges = m.formal_charges()
    conjugated = np.asarray(mp.perceive.perceive_conjugated_bonds(m), dtype=bool)
    conj = m.topology().bonds()[conjugated | (m.bonds["bond_type"] == 4)]
    diameter = int(chemistry.distance_matrix(m)[np.ix_(heavy, heavy)].max())
    return dict(
        net=m.net_formal_charge(),
        formal=int(np.count_nonzero(charges)),
        atoms=len(z),
        heavy=len(heavy),
        elements=sorted(set(z)),
        conjugated=size(conj),
        diameter=diameter,
    )


def split(g, edge, atom):
    i, j = g["pairs"].unbind(1)
    bond = torch.zeros_like(atom).index_add(0, j, edge).index_add(0, i, -edge)
    collective = atom - average(g, atom[:, None]).flatten()
    return group_mean(torch.column_stack((bond, collective)), g["equivalent"], g["count"])


def partition(full, small, graphs):
    g = batch.pack(graphs)
    result, features = model.tap(full, g)
    new = result["physical"]
    old = small(g, reference=True)["physical"]
    changes = split(g, *fit.targets(full.physical.delta, g, features["state"]))
    np.testing.assert_allclose(
        (new["charge"] - old["charge"]).numpy(), changes.sum(1).numpy(), rtol=0, atol=1e-12
    )
    out = torch.column_stack(
        (old["charge"], changes, old["coefficients"][:, :2], new["coefficients"][:, :2])
    )
    return out.numpy()


def one(g, t, x):
    q = t[:, :3]
    require(np.max(abs(q[:, 1:].sum(0))) < 1e-10, "Unbalanced redistribution")
    z, h = basis.capacity.local(x, axes_for(g).numpy())
    mu = (x.transpose(0, 2, 1) @ q).transpose(0, 2, 1) * DEBYE
    sites = (
        np.stack([(h * t[:, i, None] + z * t[:, i + 1, None]).sum(1) for i in (3, 5)], axis=1)
        * DEBYE
    )
    old = mu[:, 0] + sites[:, 0]
    new = mu.sum(1) + sites[:, 1]
    return old, new, mu[:, 1], mu[:, 2], sites[:, 1] - sites[:, 0]


@torch.inference_mode()
def run(a):
    require(digest(a.root / "evidence/spec.md") == SPEC, "Wrong scope")
    entries, path = evaluate.data(a.history)
    records = a.history / "records"
    info = read(records / "predictions.json", PRED)
    require(
        info["arrays"] == digest(records / "predictions.npy")
        and info["methods"] == list(evaluate.METHODS)
        and PRED == statistics_panel.PREDICTIONS,
        "Wrong history",
    )
    pred = np.load(records / "predictions.npy", allow_pickle=False)
    with np.load(path, allow_pickle=False) as f:
        coords = f["coords"]
    chosen = [(i, r) for i, r in enumerate(entries) if r["primary"]]
    full = activations.model(a.base)
    small = encoder.prior(a.student)
    parts = []
    cases = []
    params = []
    peak = 0.0
    index = 0
    start = 0
    graphs = (frozen.parse(r) for i, r in chosen)
    for section in batch.blocks(graphs, 1024):
        split_rows = partition(full, small, section)
        pos = 0
        for g in section:
            idx, r = chosen[index]
            k, n = r["frames"], len(r["z"])
            j, u = r["offset"], r["start"]
            t = split_rows[pos : pos + n]
            pos += n
            m = describe(mapped_mol(r["smiles"]))
            require(
                m["atoms"] == n and m["net"] == r["net"] and abs(t[:, 0].sum() - r["net"]) < 1e-10,
                "Graph order",
            )
            x = coords[j : j + n * k].reshape(k, n, 3)
            old, new, b, c, d = one(g, t, x)

            def previous(name):
                return pred[u : u + k, evaluate.METHODS.index(name)]

            peak = max(
                peak,
                float(abs(old - previous("prior")).max()),
                float(abs(new - previous("r1")).max()),
            )
            f = previous("r1_all") - previous("r1") - (previous("shared_all") - previous("prior"))
            values = np.stack((b, c, d, f), axis=1)
            np.testing.assert_allclose(
                values.sum(1), previous("r1_all") - previous("shared_all"), rtol=0, atol=1e-9
            )
            parts.append(values)
            params.append(t)
            cases.append(dict(row=idx, start=start, frames=k, **m))
            start += k
            index += 1
            if index % 512 == 1:
                print(index, start, peak, flush=True)
        require(pos == len(split_rows), "Batch size")
    require(peak < 1e-9 and index == len(chosen) == 4243, "Panel mismatch")
    p = a.root / "records/vectors.npz"
    np.savez(p, parts=np.concatenate(parts), sites=np.concatenate(params))
    print(
        save(
            p.with_suffix(".json"),
            dict(
                predictions=PRED,
                spec=SPEC,
                program=digest(__file__),
                names=NAMES,
                arrays=digest(p),
                gap=peak,
                rows=cases,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "history", "base", "student"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
