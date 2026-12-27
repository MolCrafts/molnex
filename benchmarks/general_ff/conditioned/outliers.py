"""Post-freeze tail attribution. Do not modify the learning or evaluation sets."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from conditioned.registry import RELEASE
from conditioned.table import infer, load_model
from export_system import B8M
from medium.validate_reference import checked, digest, read
from packed import packed_graph
from reference import DEBYE, ELEMENTS
from train import save_json

QUESTION = "fef146d6a4fa073882dd239c6668e720414735b2b7df861666d893bd25feaeac"
FIELDS = (
    "sizes",
    "train",
    "held",
    "net",
    "x",
    "pairs",
    "q",
    "mu",
    "formal",
    "z",
    "node",
    "edge",
    "equivalent",
)


def staged(root):
    cfg = read(root / "calibration/b8mg/config.json")
    meta = read(checked(root / "resident/manifest.json", cfg["stage"]))
    data = {}
    for k in FIELDS:
        field = meta["fields"][k]
        path = checked(root / "resident" / (k + ".bin"), field["sha256"])
        data[k] = np.memmap(path, mode="r", shape=tuple(field["shape"]), dtype=field["dtype"])
        print("verified", k, flush=True)
    if (
        data["sizes"].min() <= 0
        or data["sizes"].shape != (2453170, 2)
        or len(data["train"]) != 2438720
        or not np.array_equal(
            np.sort(np.concatenate([data["train"], data["held"]])), np.arange(len(data["sizes"]))
        )
    ):
        raise ValueError("Unexpected stage or empty graph")
    return data, cfg["stage"]


def profile(data, offset):
    n = len(data["sizes"])
    results = []
    for i in range(0, n, 24576):
        j = min(i + 24576, n)
        a, e = offset[i]
        b, f = offset[j]
        x = data["x"][a:b]
        starts = offset[i:j, 1] - e
        counts = data["sizes"][i:j]
        pairs = data["pairs"][e:f]
        limits = np.repeat(counts[:, 0], counts[:, 1])
        if (pairs < 0).any() or (pairs >= limits[:, None]).any():
            raise ValueError("Unexpected bond indexing")
        u, v = (pairs + np.repeat(offset[i:j, 0] - a, counts[:, 1])[:, None]).T
        d = np.linalg.norm(x[u] - x[v], axis=1)
        full = data["q"][a:b, None] * x + data["mu"][a:b]
        dip = np.linalg.norm(np.add.reduceat(full, offset[i:j, 0] - a, axis=0), axis=1) * DEBYE
        results.append(
            np.column_stack([np.minimum.reduceat(d, starts), np.maximum.reduceat(d, starts), dip])
        )
    out = np.concatenate(results)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite distance or moment")
    return out


def problem(distance):
    return (distance[:, 0] < 0.4) | (distance[:, 1] > 4.0)


def report(x, net):
    mask = problem(x)
    by_net = {}
    for q in np.unique(net):
        ids = net == q
        by_net[str(int(q))] = dict(total=int(ids.sum()), flagged=int(mask[ids].sum()))
    return dict(
        total=len(net),
        flagged=int(mask.sum()),
        short=int((x[:, 0] < 0.4).sum()),
        long=int((x[:, 1] > 4).sum()),
        smallest=float(x[:, 0].min()),
        largest=float(x[:, 1].max()),
        by_charge=by_net,
    )


def graph(d, offset, i):
    a, e = offset[i]
    b, f = offset[i + 1]

    def get(k):
        return torch.from_numpy(d[k][a:b].copy())

    pairs = torch.from_numpy(d["pairs"][e:f].copy())
    edge = torch.from_numpy(d["edge"][e:f].copy()).double()
    v = packed_graph(get("node").double(), edge, pairs, get("formal"), get("equivalent"))
    return dict(v, x=get("x"), z=get("z"))


def case(d, offset, i, g, values):
    a = offset[i, 0]
    b = offset[i + 1, 0]
    x = g["x"]
    mu = torch.from_numpy(d["mu"][a:b].copy())
    mbis = torch.from_numpy(d["q"][a:b].copy())
    bonded = g["pairs"]
    distance = (x[bonded[:, 0]] - x[bonded[:, 1]]).norm(dim=1)
    pair = bonded[distance.argmax()]
    net = int(d["net"][i])
    target = (mbis @ x + mu.sum(0)) * DEBYE
    result = dict(
        index=int(i),
        net=net,
        n=len(x),
        min_bond=float(distance.min()),
        max_bond=float(distance.max()),
        elements=g["z"][pair].tolist(),
        source_norm=float(target.norm()),
        source_drift=float(abs(mbis.sum() - net)),
    )
    for method, q in zip(("b8mg", "b8m"), values, strict=True):
        if not torch.isfinite(q).all() or abs(float(q.sum()) - net) > 1e-10:
            raise ValueError("Invalid charge")
        moment = (q @ x) * DEBYE
        result[method] = dict(
            norm=float(moment.norm()),
            dipole=float((moment - target).norm()),
            q_max=float(abs(q).max()),
        )
    return result


@torch.inference_mode()
def run(root, weights):
    checked(root / "evidence/tails.md", QUESTION)
    f = read(root / "analysis/frozen.json")
    if (f["source"], f["key"], f["step"]) != RELEASE:
        raise ValueError("Unexpected release")
    d, manifest = staged(root)
    offset = np.vstack([np.zeros(2, dtype=int), d["sizes"].cumsum(0)])
    x = profile(d, offset)
    model, _ = load_model(weights, ELEMENTS, B8M, *RELEASE)
    result = {}
    for part in ("train", "held"):
        ids = d[part]
        v = x[ids]
        flags = problem(v)
        pick = ids[flags | (v[:, 2] >= 50)]
        print(part, "flagged", int(flags.sum()), "selected", len(pick), flush=True)
        block = report(v, d["net"][ids])
        block["source_D"] = np.quantile(v[:, 2], [0.5, 0.99, 0.999, 0.9999, 1]).tolist()
        block["source_ge50"] = int((v[:, 2] >= 50).sum())
        replay = []
        for i in range(0, len(pick), 96):
            selected = pick[i : i + 96]
            graphs = [graph(d, offset, k) for k in selected]
            scores, _ = infer(model, graphs)
            replay.extend(
                case(d, offset, k, g, y) for k, g, y in zip(selected, graphs, scores, strict=True)
            )
        block["checked"] = len(replay)
        block["max_by_model"] = {}
        if replay:
            for method, folder, index in (
                ("b8mg", root / "runs/b8mg", 1),
                ("b8m", root / "prior/runs/b8m2", 1),
            ):
                target = read(folder / "complete.json")[
                    "train" if part == "train" else "validation"
                ]["val_max"][index]
                worst = max(replay, key=lambda r: r[method]["dipole"])
                delta = abs(worst[method]["dipole"] - target)
                if worst[method]["dipole"] > target + 1e-8:
                    raise ValueError("Replay exceeds release maximum")
                block["max_by_model"][method] = dict(
                    worst=worst, maximum=target, reproduced=bool(delta < 1e-8)
                )
            block["elements"] = dict(
                Counter(
                    "-".join(map(str, sorted(r["elements"]))) for r in replay if r["max_bond"] > 4.0
                )
            )
            block["over10D"] = {
                k: sum(r[k]["dipole"] > 10 for r in replay) for k in ("b8m", "b8mg")
            }
        result[part] = block
        print(part, block["source_D"], block["max_by_model"], flush=True)
    save_json(
        dict(
            groups=result,
            model=f["source"],
            manifest=manifest,
            code=digest(Path(__file__)),
            question=QUESTION,
        ),
        root / "analysis/training-tail.json",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    run(a.root, a.weights)
