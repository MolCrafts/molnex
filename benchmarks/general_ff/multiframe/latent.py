"""Cache the frozen input to the two final linear layers of B8-M effective charges.

Training poses are excluded from this stage. The two final matrices see only
the covalent graph. All cached outputs are reconciled with the unsliced model
including the graph-equivalence and exact total charge projections.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from medium.shards import load
from medium.static_tables import charge_checks
from multiframe.first import TRAIN
from nonbonded.identity import digest, read, save
from predict import graph
from reference import ELEMENTS

MODELS = {
    "b8m": "f66d19545377b842c7613506c39c506950915bcabb87c4c3d4615696128f3298",
    "r1": "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055",
}
DIM = (512, 256)


def roster(root):
    spec = read(root / "panels.json", TRAIN)
    if spec["purpose"] != "train":
        raise ValueError("Requires paired fitting set")
    panel = {k: read(root / k / "panel.json", v)["records"] for k, v in spec["panels"].items()}
    records = panel["independent"]
    by_id = {r["uid"]: r for r in panel["alternate"]}
    if (
        len(records) != 2304
        or len(by_id) != 2304
        or len(panel["alternate"]) != 2304
        or len({r["uid"] for r in records}) != 2304
        or len({r["group"] for r in records}) != 2304
        or Counter((r["split"], r["net"]) for r in records)
        != {(k, n): v for k, v in (("fit", 640), ("dev", 128)) for n in (-1, 0, 1)}
    ):
        raise ValueError("Incomplete pairs")
    for r in records:
        other = by_id[r["uid"]]
        if (
            not 19 <= len(r["z"]) <= 34
            or not 11 <= sum(z != 1 for z in r["z"]) <= 16
            or int(r["group"][:8], 16) / 2**32 >= 0.8
            or not 1 <= r["shard"] <= 7
            or any(other[k] != r[k] for k in ("graph", "smiles", "net", "z", "group", "split"))
            or other["rmsd"] < 0.2
            or r["x"] == other["x"]
        ):
            raise ValueError("Wrong geometry or split")
    return records, by_id


def weights(model):
    branch = model.effective.delta
    w = np.concatenate(
        [s.weight.detach().cpu().numpy().ravel() for s in (branch.atom, branch.bond[-1])]
    )
    if w.shape != (sum(DIM),) or w.dtype != np.float64 or not np.isfinite(w).all():
        raise ValueError("Changed effective readout")
    return w


def numpy_readout(h, edges, base, ij, formal, eq, w):
    n = len(h)
    i, j = ij.T
    t = base + 0.125 * np.tanh(edges @ w[DIM[0] :])
    raw = formal + np.bincount(j, t, minlength=n) - np.bincount(i, t, minlength=n)
    shift = 0.015 * np.tanh(h @ w[: DIM[0]])
    q = raw + shift - shift.mean()
    sym = (eq[:, None] == eq[None, :]).astype(float)
    return (sym @ q) / sym.sum(1)


@torch.inference_mode()
def capture(model, record, w):
    g = graph(record["z"], record["graph"])
    atoms = []
    bonds = []
    delta = model.effective.delta
    handles = [
        delta.register_forward_pre_hook(lambda _m, a: atoms.append((a[0], a[2]))),
        delta.bond[-1].register_forward_pre_hook(lambda _m, a: bonds.append(a[0])),
    ]
    try:
        output = model(g, reference=True)["effective"]
    finally:
        for handle in handles:
            handle.remove()
    drift = charge_checks(output, record, g)
    if len(atoms) != 1 or len(bonds) != 2:
        raise ValueError("Unexpected number of branches")
    x, t = (u.numpy() for u in atoms[0])
    edge = (bonds[0] - bonds[1]).numpy()
    ij = g["pairs"].numpy()
    formal = g["formal"].numpy()
    eq = g["equivalent"].numpy()
    pred = numpy_readout(x, edge, t, ij, formal, eq, w)
    n = len(x)
    m = len(edge)
    diff = float(np.max(abs(pred - output.numpy())))
    if (
        x.shape != (n, DIM[0])
        or edge.shape != (m, DIM[1])
        or t.shape != (m,)
        or eq.min() < 0
        or eq.max() >= n
        or ij.min() < 0
        or ij.max() >= n
        or abs(formal.sum() - record["net"]) > 1e-12
        or diff > 1e-11
    ):
        raise ValueError(("Changed output", record["uid"], diff))
    return (
        dict(atom=x, bond=edge, base=t, ij=ij, formal=formal, eq=eq, original=output.numpy()),
        diff,
        drift,
    )


def stage(root, parents):
    torch.set_num_threads(1)
    records, _ = roster(root)
    folder = root / "cache"
    folder.mkdir(exist_ok=True)
    names = ("n", "m", "ij", "formal", "eq", "net", "dev")
    cache = {
        "n": np.array([len(r["z"]) for r in records], np.int32),
        "m": np.array([len(r["graph"]["pairs"]) for r in records], np.int32),
        "net": np.array([r["net"] for r in records], np.int32),
        "dev": np.array([r["split"] == "dev" for r in records]),
    }
    status = {}
    for name, stamp in MODELS.items():
        model, book = load(parents[name] / "shards/b8m", ELEMENTS, "effective", expected_hash=stamp)
        w = weights(model)
        blocks = []
        max_replay = max_charge = 0.0
        for i, r in enumerate(records, 1):
            x, drift, err = capture(model, {k: r[k] for k in ("uid", "net", "z", "graph")}, w)
            blocks.append(x)
            max_replay = max(max_replay, drift)
            max_charge = max(max_charge, err)
            if i % 256 == 0:
                print(name, i, max_replay, max_charge, flush=True)
        cache[name + "_w"] = w
        for k in blocks[0]:
            value = np.concatenate([d[k] for d in blocks])
            if k in names:
                np.testing.assert_array_equal(cache.setdefault(k, value), value)
            else:
                cache[name + "_" + k] = value
        status[name] = dict(
            model=stamp,
            source=book["source"],
            max_replay=max_replay,
            max_drift=max_charge,
            retained=book["retained"],
            weights=len(w),
        )
        del model, blocks
    if not all(np.isfinite(v).all() for v in cache.values()):
        raise ValueError("Nonfinite feature")
    path = folder / "latent.npz"
    np.savez(path, **cache)
    stats = dict(
        molecules=len(records),
        atoms=int(cache["n"].sum()),
        bonds=int(cache["m"].sum()),
        min_atoms=int(cache["n"].min()),
        max_atoms=int(cache["n"].max()),
        min_bonds=int(cache["m"].min()),
        max_bonds=int(cache["m"].max()),
    )
    print(stats, status, flush=True)
    print(
        save(
            path.with_suffix(".json"),
            dict(
                code=digest(Path(__file__)),
                input=TRAIN,
                records=[r["uid"] for r in records],
                groups=[r["group"] for r in records],
                status=status,
                stats=stats,
                arrays=digest(path),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for name in MODELS:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    stage(a.root, {name: getattr(a, name) for name in MODELS})
