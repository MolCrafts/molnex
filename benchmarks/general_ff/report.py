"""Paired scaffold bootstrap and per-molecule evidence for all E-series arms."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from packed import Dataset, sha
from train import evaluate, fresh, load_weights, save_json


def summarize(values):
    return dict(
        mean=values.mean(0).tolist(),
        median=np.median(values, axis=0).tolist(),
        p90=np.quantile(values, 0.90, axis=0).tolist(),
        maximum=values.max(0).tolist(),
    )


def paired(values, groups, replicates=4096):
    """Resample entire scaffolds, retaining molecule weights within each draw."""
    groups = np.asarray(groups)
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    idx = idx.reshape(-1)
    means = np.empty((replicates, values.shape[1]))
    sums = np.stack([np.bincount(idx, weights=v) for v in values.T], 1)
    gen = np.random.default_rng(137)
    for i in range(0, replicates, 64):
        take = gen.integers(0, len(counts), (min(64, replicates - i), len(counts)))
        means[i : i + len(take)] = sums[take].sum(1) / counts[take].sum(1, keepdims=True)
    ci = np.quantile(means, [0.025, 0.975], axis=0)
    return dict(
        mean=values.mean(0).tolist(),
        lower=ci[0].tolist(),
        upper=ci[1].tolist(),
        better=(values < 0).mean(0).tolist(),
        replicates=replicates,
    )


def compare(data, groups, net, reference="mbis"):
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Missing scores")
    out = {}
    for k, idx in dict(
        all=np.ones_like(net, dtype=bool), neutral=net == 0, positive=net > 0, negative=net < 0
    ).items():
        if not idx.any():
            continue
        agg = {name: summarize(scores[idx]) for name, scores in data.items()}
        diff = {
            name: paired((scores - data[reference])[idx], groups[idx])
            for name, scores in data.items()
            if name != reference
        }
        out[k] = dict(
            molecules=int(idx.sum()),
            scaffolds=len(set(groups[idx])),
            metrics=agg,
            paired_vs_reference=diff,
        )
    return out


def old_check(d, root):
    folder = root.parent / "molnex-experiments-removed-20261204/fullff/results/round138"
    if json.loads((folder / "registration.json").read_text())["data"] != d.book["legacy"]:
        raise ValueError("Wrong lineage")
    net, w, _, _ = fresh(d, "e1")
    net.load_state_dict(load_weights(folder / "esp.pt", "cpu")["weights"])
    scores, drift, q = evaluate(net, d, w, d.held, True)
    report = dict(
        scores=scores,
        drift=drift,
        q=q,
        indices=torch.as_tensor(d.held),
        parent=sha(folder / "esp.pt"),
    )
    save_json(
        dict(mean=scores.mean(0).tolist(), drift=drift, weights=report["parent"]),
        root / "archived.json",
    )
    torch.save(report, root / "archived.pt")
    print("R138", scores.mean(0), drift, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(8)
    d = Dataset(args.cache or root / "cache")
    if args.archived:
        old_check(d, root)
    ids = d.held
    data = {"mbis": d.baseline[ids].numpy(), "e0": d.e0[ids].numpy()}
    paths = {"r138": root / "archived.pt"}
    if not args.archived:
        for arm in ("e1", "e2"):
            folder = root / "runs" / arm
            paths[arm] = folder / "predictions.pt"
            meta = json.loads((folder / "complete.json").read_text())
            if meta["scores_sha256"] != sha(paths[arm]) or meta["weights_sha256"] != sha(
                folder / "model.pt"
            ):
                raise ValueError("Invalid run fingerprint")
    for name, file in paths.items():
        r = load_weights(file, "cpu")
        np.testing.assert_array_equal(ids, r["indices"].numpy())
        data[name] = r["scores"][:, :2].numpy()
    groups = np.array(d.text["group"])[ids]
    nets = d.data["net"][ids].numpy()
    out = compare(data, groups, nets)
    out["units"] = ["kcal/(mol e)", "D"]
    if "e2" in data:
        out["e2-minus-e1"] = paired(data["e2"] - data["e1"], groups)
    out["e0_extra_surfaces"] = summarize(d.independent[ids].numpy())
    out["e0_extra_columns"] = ["e0_1.6", "mbis_1.6", "e0_2.0", "mbis_2.0"]
    dest = root / ("controls" if args.archived else "comparison")
    save_json(out, dest.with_suffix(".json"))
    with gzip.open(dest.with_suffix(".jsonl.gz"), "wt") as f:
        for j, i in enumerate(ids):
            scores = {k: v[j].tolist() for k, v in data.items()}
            print(
                json.dumps(
                    dict(uid=d.text["uid"][i], group=groups[j], net=int(nets[j]), scores=scores)
                ),
                file=f,
            )
    print({k: v["mean"] for k, v in out["all"]["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
