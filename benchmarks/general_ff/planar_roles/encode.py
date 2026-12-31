"""Single-pass R1 readout. Only mapped topology reaches the frozen graph network."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from medium import batch, model, shards
from planar_roles import measure, roles
from predict import graph
from reference import ELEMENTS

READ = {
    1: "4c6182d671fe8fef9c10089dc1f7fa24b5f2435b4eff51e1fec9c607088b3fe0",
    2: "398114fc574df5a016c9edeff12da56bb7804a864137ad0ba542df3a1a89e7cc",
}
WIDTH = model.WIDTH


def inputs(root, work, shard):
    d = c.read(root / f"records/measure{shard}.json", READ[shard])
    c.require(
        d["catalog"] == measure.SOURCE[shard] and d["program"] == c.digest(measure.__file__),
        "Wrong preprocessing",
    )
    rows = c.read(work / "data.json", d["data"])["records"]
    source = {r["uid"]: r for r in measure.inputs(root, shard)}
    for r in rows:
        c.require(all(r[k] == v for k, v in source[r["uid"]].items()), "Changed record")
    c.require(len({r["group"] for r in rows}) == len(rows) == d["count"], "Repeated group")
    return rows


def prepare(smiles):
    mol, features, sites = roles.parse(smiles)
    z = [a["atomic_number"] for a in mol.atoms]
    return graph(z, features), sites


def message(hidden, sites):
    """Swapping the distinct anchors negates the hidden-state difference."""
    h = np.asarray(hidden)
    c.require(h.ndim == 2 and h.shape[1] == WIDTH and np.isfinite(h).all(), "Unexpected R1 states")
    return np.stack([h[t.anchors[0]] - h[t.anchors[1]] for t in sites])


@torch.inference_mode()
def represent(net, graphs):
    captured = []
    hook = net.backbone.register_forward_hook(
        lambda layer, args, result: captured.append(result.detach().numpy())
    )
    try:
        result = batch.forward_batch(net, [g for g, sites in graphs])
    finally:
        hook.remove()
    c.require(len(captured) == 1, "More than one graph call")
    blocks = np.split(captured[0], np.cumsum([len(g["z"]) for g, s in graphs])[:-1])
    for (g, sites), parameters, h in zip(graphs, result, blocks, strict=True):
        q = parameters["effective"].numpy()
        p = parameters["physical"]["charge"].numpy() if "physical" in parameters else None
        for y in (q, p):
            if y is not None:
                c.require(
                    abs(y.sum()) < 1.0e-10 and all(y[s.twins[0]] == y[s.twins[1]] for s in sites),
                    "Unexpected net or unequal charges",
                )
        yield dict(q=q, physical=p, features=message(h, sites))


def blocks(records, limit):
    group = []
    atoms = 0
    for r in records:
        if group and atoms + len(r["z"]) > limit:
            yield group
            group = []
            atoms = 0
        group.append(r)
        atoms += len(r["z"])
    if group:
        yield group


def characterize(weights, rows):
    elements = sorted({z for row in rows for z in row["z"]})
    field, info = shards.load(weights, elements, "joint", expected_hash=measure.BASE)
    assert field.elements == tuple(z for z in ELEMENTS if z in elements)
    return field, info


def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    records = inputs(a.root, a.dataset, a.shard)
    net, info = characterize(a.weights, records)
    print("model", round(time.monotonic() - start, 2), info["retained"])
    a.work.mkdir()
    layers = []
    for i, part in enumerate(blocks(records, a.limit)):
        pack = [prepare(row["smiles"]) for row in part]
        c.require(
            all(
                g["z"].tolist() == r["z"] and json.loads(json.dumps(s)) == r["roles"]
                for (g, s), r in zip(pack, part, strict=True)
            ),
            "Mismatched role indices",
        )
        est = list(represent(net, pack))
        if not i:
            net2, small = shards.load(
                a.weights, sorted(set(part[0]["z"])), "effective", expected_hash=measure.BASE
            )
            one = next(represent(net2, [pack[0]]))
            parity = max(float(np.max(abs(one[k] - est[0][k]))) for k in ("q", "features"))
            c.require(parity < 1.0e-9 and one["physical"] is None, "Sliced graph parity failed")
            print("first reduced", small["retained"], parity)
        layers.extend(est)
        if i % 40 == 0:
            print(i, len(layers), round(time.monotonic() - start, 2))
    counts = np.array([len(row["roles"]) for row in records])
    file = a.work / "frozen.npz"
    values = {k: np.concatenate([item[k] for item in layers]) for k in layers[0]}
    c.require(
        values["features"].shape == (int(counts.sum()), WIDTH)
        and all(np.isfinite(v).all() for v in values.values()),
        "Invalid graph descriptors",
    )
    np.savez(
        file,
        **values,
        atoms=np.array([len(r["z"]) for r in records]),
        sites=counts,
        uids=np.array([r["uid"] for r in records]),
    )
    report = dict(
        shard=a.shard,
        read=READ[a.shard],
        program=c.digest(__file__),
        model=c.digest(model.__file__),
        source=measure.BASE,
        weights=info["used"],
        batch=a.limit,
        rows=len(layers),
        descriptors=int(counts.sum()),
        pilot_parity=parity,
        sha=c.digest(file),
        zero=int((np.linalg.norm(values["features"], axis=1) < 1.0e-10).sum()),
    )
    print(c.save(a.work / "frozen.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "weights", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("shard", type=int)
    p.add_argument("--limit", type=int, default=768)
    run(p.parse_args())
