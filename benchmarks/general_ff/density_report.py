"""Compare frozen heads against the very same full physical MBIS probes."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from density_batches import plan
from packed import sha
from permanent import METRICS, DensityDataset, scores
from reference import COULOMB, DEBYE
from report import compare, summarize
from train import load_weights, read_json, save_json


def monopoles(b, charges):
    delta = b["probes"][b["owner"]] - b["x"][:, None, :]
    distance = delta.norm(dim=-1).clamp_min(1e-5)
    kr = b["width"][:, None, :] * distance[:, :, None]
    penetration = (b["pop"][:, None, :] * (1 + 0.5 * kr) * torch.exp(-kr)).sum(-1)
    dip = (delta * b["mu"][:, None, :]).sum(-1) / distance**3
    quad = (torch.bmm(delta, b["theta"]) * delta).sum(-1) / distance**5
    omitted = penetration / distance + dip + quad

    def group(v):
        return v.new_zeros((len(b["n"]), v.size(1))).index_add(
            0, b["owner"], v * b["mask"][:, None]
        )

    def pair(q):
        dq = (q - b["q"])[:, None]
        err = group(dq / distance - omitted).square().mean(1).sqrt() * COULOMB
        d = group(dq * b["x"] - b["mu"]).norm(dim=1) * DEBYE
        return torch.stack([err, d], 1)

    return {k: pair(v) for k, v in charges.items()}


def verify_file(folder, ids):
    info = read_json(folder / "complete.json")
    file = folder / "predictions.pt"
    if info["scores_sha256"] != sha(file) or info["weights_sha256"] != sha(folder / "model.pt"):
        raise ValueError("Integrity failure")
    data = load_weights(file, "cpu")
    np.testing.assert_array_equal(ids, data["indices"].numpy())
    return data


@torch.no_grad()
def report(root, stage, arms):
    d = DensityDataset(stage, "cpu")
    ids = d.held
    prefix = root / "runs"
    controls = {k: verify_file(prefix / k, ids)["q"] for k in ("e1", "e2")}
    density = {k: verify_file(prefix / k, ids) for k in arms}
    slots, counts, used, cap = plan(d, ids)
    rows = []
    offset = 0
    for indices, n, (a, _) in zip(slots, counts, used, strict=True):
        b = d.batch(torch.tensor(indices), cap)

        def pad(x, fill=0.0):
            return torch.cat((x[offset : offset + a], x.new_full((cap[0] - a, *x.shape[1:]), fill)))

        charge = {"mbis": b["q"], **{k: pad(x) for k, x in controls.items()}}
        full = {}
        for k, item in density.items():
            p = {
                name: pad(x, 1.0 if name == "shell_inverse_width" else 0.0)
                for name, x in item["tables"].items()
            }
            full[k] = scores(b, p)[:n]
            charge[k + "_direct"] = p["charge"]
        rows.append({**full, **{k: v[:n] for k, v in monopoles(b, charge).items()}})
        offset += a
    if any(len(v) != offset for v in controls.values()):
        raise ValueError("Table and atom counts differ")
    vals = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    for k in arms:
        torch.testing.assert_close(vals[k], density[k]["scores"], atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(vals["mbis"][:, 1], d.baseline[ids, 1], atol=1e-9, rtol=1e-9)
    nets = d.data["net"][ids].numpy()
    groups = np.array(d.text["group"])[ids]
    out = compare({k: v[:, :2].numpy() for k, v in vals.items()}, groups, nets)
    out["heads"] = {k: summarize(vals[k].numpy()) for k in arms}
    out["columns"] = METRICS
    path = root / ("density-" + "-".join(arms))
    save_json(out, path.with_suffix(".json"))
    with gzip.open(path.with_suffix(".jsonl.gz"), "wt") as f:
        for j, i in enumerate(ids):
            print(
                json.dumps(
                    dict(
                        uid=d.text["uid"][i],
                        group=groups[j],
                        net=int(nets[j]),
                        scores={k: v[j].tolist() for k, v in vals.items()},
                    )
                ),
                file=f,
            )
    for k in ("all", "neutral", "positive", "negative"):
        print(k, {a: [round(x, 5) for x in s["mean"]] for a, s in out[k]["metrics"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arms", nargs="+")
    p.add_argument("--stage", type=Path)
    args = p.parse_args()
    torch.set_num_threads(6)
    report(args.root, args.stage or args.root, args.arms)
