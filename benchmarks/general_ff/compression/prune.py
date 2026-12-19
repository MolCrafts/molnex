"""Structured width reduction after SiLU. All fitted quantities come from frozen activations."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import lapack, solve
from torch import nn

from compression import activations as act
from field_response.common import require
from nonbonded.identity import digest, read, save
from permanent_export.topology import R1

ELEMENT_WIDTHS = (128, 64, 32)
MIX_WIDTHS = (512, 256, 128)
RIDGE = 1e-7
TRIALS = {
    "full": (256, 1024, True),
    "delete128": (128, 1024, False),
    **{f"element{r}": (r, 1024, True) for r in ELEMENT_WIDTHS},
    **{f"both{r}": (r, w, True) for r, w in zip(ELEMENT_WIDTHS, MIX_WIDTHS, strict=True)},
}


def priority(gram, down):
    """Pivot the response-scaled column Gram. Ties are deterministic."""
    diag = np.linalg.norm(down, axis=1)
    score = gram * diag[:, None] * diag[None, :]
    require(np.all(np.isfinite(score)) and np.trace(score) > 0, "Invalid score")
    score.flat[:: len(score) + 1] += np.max(np.diag(score)) * 1e-12
    _, piv, rank, status = lapack.dpstrf(score, lower=True, tol=0.0)
    require(rank == len(score) and status == 0, "Unstable column order")
    return piv - 1


def reconstruct(gram, down, keep, reg=RIDGE):
    """Regress the discarded contribution on retained activations, with a stable ridge."""
    sub = gram[np.ix_(keep, keep)]
    delta = gram[keep] @ down - sub @ down[keep]
    penalty = reg * np.trace(gram) / len(gram)
    require(penalty > 0 and len(np.unique(keep)) == len(keep), "Singular support")
    sub.flat[:: len(sub) + 1] += penalty
    coeff = down[keep] + solve(sub, delta, assume_a="pos")
    err = down.copy()
    err[keep] -= coeff
    mean = np.sum(down * (gram @ down))
    frozen = np.sum(err * (gram @ err))
    require(mean > 0 and frozen > -1e-9 * mean and np.isfinite(coeff).all(), "Invalid residual")
    return coeff, np.sqrt(max(frozen, 0.0) / mean)


def widths(g):
    v = np.maximum(np.linalg.eigvalsh(g)[::-1], 0.0)
    require(np.isfinite(v).all() and v.sum() > 0, "Invalid spectrum")
    frac = v.cumsum() / v.sum()
    return np.searchsorted(frac, [0.90, 0.99, 0.999, 0.9999]) + 1


def prepare(name, down, mean, second, shared, output):
    g = second - np.outer(mean, mean) if shared else second
    pivot = priority(g, down)
    stats = dict(energy=widths(g).tolist(), features=len(mean), fits={})
    for k in MIX_WIDTHS if shared else ELEMENT_WIDTHS:
        tag = name + "_" + str(k)
        ix = pivot[:k]
        new, gap = reconstruct(g, down, ix)
        output[tag + "_ids"] = ix.astype(np.int64)
        output[tag + "_out"] = new
        if shared:
            output[tag + "_fix"] = mean @ down - mean[ix] @ new
        stats["fits"][k] = float(gap)
    return stats


def emit(root, base, receipt):
    cfg = read(root / "records/gram.json", receipt)
    p = root / "records/gram.npz"
    require(
        cfg["source"] == digest(act.__file__)
        and cfg["sample"] == act.INPUT
        and cfg["model"] == R1
        and cfg["arrays"] == digest(p),
        "Different calibration",
    )
    net = act.model(base)
    results = {}
    plan = {}
    with np.load(p, allow_pickle=False) as g:
        for i, layer in enumerate(net.backbone.layers):
            down = {f"z{z}": layer.element.down[j].numpy() for j, z in enumerate(net.elements)}
            down["shared"] = layer.mixing[2].weight.numpy().T
            for kind, matrix in down.items():
                name = f"layer{i}_{kind}"
                n = cfg["counts"][name]
                results[name] = prepare(
                    name, matrix, g[name] / n, g[name + "_gram"] / n, kind == "shared", plan
                )
            print(i, results[f"layer{i}_shared"], flush=True)
    dst = root / "records/narrow.npz"
    np.savez(dst, **plan)
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                program=digest(__file__),
                parent=receipt,
                model=R1,
                arrays=digest(dst),
                ridge=RIDGE,
                results=results,
                trials=TRIALS,
            ),
        )
    )


def parameter(t):
    return nn.Parameter(torch.as_tensor(t).clone(), requires_grad=False)


def resize(full, plan, rank, hidden, compensate=True):
    """Instantiate actual smaller layers without masks, padding or changes in the teacher."""
    require(rank in (*ELEMENT_WIDTHS, 256) and hidden in (*MIX_WIDTHS, 1024), "Unknown size")
    net = copy.deepcopy(full)
    for i, layer in enumerate(net.backbone.layers):
        if rank < 256:
            up = []
            down = []
            elem = layer.element
            for j, z in enumerate(net.elements):
                prefix = f"layer{i}_z{z}_{rank}"
                ids = plan[prefix + "_ids"]
                up.append(elem.up[j].index_select(1, torch.from_numpy(ids)))
                down.append(
                    torch.as_tensor(plan[prefix + "_out"]) if compensate else elem.down[j][ids]
                )
            elem.up = parameter(torch.stack(up))
            elem.down = parameter(torch.stack(down))
            require(
                elem.up.shape == (len(net.elements), 512, rank)
                and elem.down.shape == (len(net.elements), rank, 512),
                "Element shape",
            )
        if hidden < 1024:
            prefix = f"layer{i}_shared_{hidden}"
            ids = plan[prefix + "_ids"]
            a, _, b = layer.mixing
            a.out_features = b.in_features = hidden
            a.weight = parameter(a.weight[ids])
            a.bias = parameter(a.bias[ids])
            b.weight = parameter(
                np.ascontiguousarray(plan[prefix + "_out"].T) if compensate else b.weight[:, ids]
            )
            if compensate:
                b.bias = parameter(b.bias + torch.from_numpy(plan[prefix + "_fix"]))
            require(
                a.weight.shape == (hidden, 512) and b.weight.shape == (512, hidden), "Shared shape"
            )
    expected = sum(p.numel() for p in full.parameters()) - len(net.backbone.layers) * (
        (256 - rank) * 1024 * len(net.elements) + (1024 - hidden) * 1025
    )
    require(
        sum(p.numel() for p in net.parameters()) == expected
        and not any(p.requires_grad for p in net.parameters()),
        "Compression accounting",
    )
    return net.eval()


def load(root, token):
    p = root / "records/narrow.npz"
    receipt = read(p.with_suffix(".json"), token)
    require(
        receipt["model"] == R1
        and receipt["program"] == digest(__file__)
        and receipt["arrays"] == digest(p),
        "Unverified compression",
    )
    with np.load(p, allow_pickle=False) as d:
        return dict(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("receipt")
    a = p.parse_args()
    emit(a.root, a.run, a.receipt)
