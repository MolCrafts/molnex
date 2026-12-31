"""Generate immutable per-molecule site tables, then request a separate physics audit."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from response_core import ARMS, CAP, EPOCHS, Data, compute, initialize, plan
from response_fit import STEPS, key, write
from response_gate import PARENT, SOURCE, require_go, verified
from tensor_source import digest, load


def load_arm(root, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    folder = root / "runs" / arm
    proof = root / "calibration" / arm
    cfg = load(proof / "config.json")
    require_go(cfg, proof)
    source = {name: digest(Path(__file__).with_name(name)) for name in SOURCE}
    summary = load(folder / "complete.json")
    model = folder / "model.pt"
    if (
        cfg["arm"] != arm
        or source != cfg["code"]
        or cfg["parent"] != PARENT
        or summary["model"] != digest(model)
        or summary["metrics"] != digest(folder / "metrics.json")
        or summary["epoch"] != EPOCHS
        or summary["step"] != STEPS
        or summary["key"] != key(cfg)
    ):
        raise ValueError("Unregistered or unfinished model")
    state = torch.load(model, map_location="cpu", weights_only=True)
    if (
        state["key"] != key(cfg)
        or state["parent"] != PARENT
        or state["arm"] != arm
        or state["epoch"] != EPOCHS
    ):
        raise ValueError("Incorrect parent or selection")
    net = initialize(arm, "cpu")
    net.load_state_dict(state["weights"], strict=True)
    net.eval().requires_grad_(False)
    return net, summary["model"]


@torch.inference_mode()
def predict(net, d):
    result = {}
    arm = net.arm
    for block in d.to_device(plan(d.sizes, range(len(d.uid)), CAP)):
        n, indices, used = block
        _, _, alpha, p, info = compute(net, d.batch(block, arm))
        if info.any() or not torch.isfinite(alpha).all() or not torch.isfinite(p).all():
            raise ValueError("Solver error")
        for row, idx in enumerate(indices[:used].tolist()):
            uid = d.uid[idx]
            if uid in result or n != int(d.sizes[idx]):
                raise ValueError("Repeated molecule or wrong atom count")
            result[uid] = dict(alpha=alpha[row].tolist(), tensor=p[row].tolist())
    if len(result) != len(d.uid):
        raise ValueError("Missing prediction")
    return result


def run(root):
    manifest, graphs = verified(root)
    models = {arm: load_arm(root, arm) for arm in ARMS}
    out = {k: {} for k in models}
    for stem in ("main", "extra"):
        path = root / "cache" / (stem + ".pt")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if raw["parent"] != PARENT or digest(path) != manifest[stem]["sha"]:
            raise ValueError("Unregistered cache")
        d = Data(raw, "cpu", set(raw["part"]))
        for arm, (net, _) in models.items():
            out[arm].update(predict(net, d))
    if any(len(v) != len(graphs["records"]) for v in out.values()):
        raise ValueError("Incomplete export")
    target = root / "analysis/response_tables.json"
    write(out, target)
    write(
        dict(
            parent=PARENT,
            models={a: m[1] for a, m in models.items()},
            count=len(graphs["records"]),
            graphs=manifest["graphs"],
            tables=digest(target),
            code=digest(Path(__file__)),
        ),
        root / "analysis/export.json",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    run(p.parse_args().root)
