"""Uncentered empirical moments of the SiLU channels, never reading QM references."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import silu

from compression import sample
from field_response.common import require
from medium import batch, shards
from nonbonded.identity import digest, read, save
from permanent_export.topology import R1
from reference import ELEMENTS
from three_axis.impact import template

INPUT = "a2fc612512696389fa019e8fb2a6fb1aace04083528baec1a290827ceb0e3e97"


def graphs(root, fit):
    f = root / "records"
    meta = read(f / "sample.json", INPUT)
    path = f / "sample.npz"
    require(
        meta["selection"] == digest(path)
        and meta["spec"] == sample.SPEC == digest(root / "evidence/spec.md")
        and meta["program"] == digest(sample.__file__),
        "Sample mismatch",
    )
    with np.load(path, allow_pickle=False) as pack:
        d = dict(pack)
    bound = meta["fit"]
    offsets = np.vstack((np.zeros(2, np.int64), np.cumsum(d["sizes"], axis=0)))
    require(
        len(d["sizes"]) == bound + meta["check"] and len(np.unique(d["index"])) == len(d["sizes"]),
        "Repeated graph",
    )
    for j in range(0, bound) if fit else range(bound, len(d["sizes"])):
        (n, e), (m, f) = offsets[j : j + 2]
        yield template(d, slice(n, m), slice(e, f))


def model(base):
    return shards.load(base / "shards/b8m", ELEMENTS, "joint", expected_hash=R1)[0]


class Gram:
    def __init__(self):
        self.data = {}
        self.count = Counter()
        self.worst = 0.0

    def update(self, k, t):
        if k not in self.data:
            self.data[k] = torch.zeros_like(t[0])
            self.data[k + "_gram"] = t.new_zeros((t.shape[1], t.shape[1]))
        self.data[k].add_(t.sum(0))
        self.data[k + "_gram"].addmm_(t.T, t)
        self.count[k] += len(t)

    def element(self, layer, mod, x, out):
        y, plan = x
        for kind, j in plan:
            h = silu(y.index_select(0, j) @ mod.up[kind])
            name = f"layer{layer}_z{ELEMENTS[kind]}"
            if name not in self.count:
                self.worst = max(self.worst, float((h @ mod.down[kind] - out[j]).abs().max()))
            self.update(name, h)

    def attach(self, net):
        hooks = []
        for i, layer in enumerate(net.backbone.layers):
            hooks.append(
                layer.element.register_forward_hook(
                    lambda mod, x, v, i=i: self.element(i, mod, x, v)
                )
            )
            hooks.append(
                layer.mixing[1].register_forward_hook(
                    lambda mod, x, v, i=i: self.update(f"layer{i}_shared", v)
                )
            )
        return hooks


@torch.inference_mode()
def run(a):
    begin = perf_counter()
    net = model(a.run)
    gram = Gram()
    hooks = gram.attach(net)
    seen = 0
    n = 0
    for j, chunk in enumerate(batch.blocks(graphs(a.root, True), a.cap)):
        vals = net(batch.pack(chunk), reference=True)
        q = vals["physical"]["charge"]
        require(torch.isfinite(q).all(), "Nonfinite prediction")
        n += len(q)
        seen += len(chunk)
        if j % 16 == 0:
            print(j, seen, n, round(perf_counter() - begin, 2), flush=True)
    for h in hooks:
        h.remove()
    m = read(a.root / "records/sample.json", INPUT)
    require(seen == m["fit"] and gram.worst < 1e-9, "Incomplete pass")
    for k in range(len(net.backbone.layers)):
        require(gram.count[f"layer{k}_shared"] == n, "Missing atom")
        for z in ELEMENTS:
            require(gram.count[f"layer{k}_z{z}"] == m["count"][str(z)]["atoms"], "Wrong routing")
    path = a.root / "records/gram.npz"
    np.savez(path, **{k: v.numpy() for k, v in gram.data.items()})
    print(
        save(
            path.with_suffix(".json"),
            dict(
                sample=INPUT,
                model=R1,
                graphs=seen,
                atoms=n,
                counts=gram.count,
                source=digest(__file__),
                arrays=digest(path),
                max_gap=gram.worst,
                cap=a.cap,
                threads=torch.get_num_threads(),
                seconds=perf_counter() - begin,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--cap", type=int, default=2048)
    run(p.parse_args())
