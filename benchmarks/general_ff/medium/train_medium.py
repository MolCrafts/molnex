"""Single-card Medium entry. Full runs require signed matching GPU evidence."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from large_data import verified
from train_scale import settings

from medium.cache import COUNT, TRAINING, Staged
from medium.calibrate import calibrate, identify, recover, signed
from medium.fit import CLIP, EPOCHS, FROZEN, LR, WARMUP, Run, priors
from medium.model import DEPTH, GLOBAL, RANK, TILE, WIDTH
from medium.objective import METRICS, WEIGHTS
from packed import sha
from routed.diagnose import Sampling
from train import fingerprint, read_json, save_json

PANEL = "0a98edc4d3d88497e5da38c9e5bd3505c4cd3a1cf17201911e60518947d005c2"
SELECTION = "ea572ead1f93542d564e4b854930b67529eb301260dc7f4676825e390ea8945c"
FILES = (
    "cache.py",
    "calibrate.py",
    "fit.py",
    "model.py",
    "objective.py",
    "train_medium.py",
    "verify.py",
)
ROUTING = (
    "message.py",
    "effective_loss.py",
    "diagnose.py",
    "check_message.py",
    "train_routes.py",
    "fit_effective.py",
    "calibrate.py",
)


def inputs(root, device):
    config, _ = settings(root, device)
    stage = read_json(root / "resident/verified.json")
    manifest = read_json(verified(root / "resident", "manifest.json", stage["manifest"]))
    panel = read_json(verified(root / "probes", "panel.json", PANEL))
    selection = read_json(verified(root / "probes", "selection.json", SELECTION))
    if (
        config["training"] != TRAINING
        or manifest["training"] != TRAINING
        or stage["training"] != TRAINING
        or stage["verified_fields"] != len(manifest["fields"])
        or stage["verified_batches"] < 16
        or config["code"] != manifest["source_code"]
        or config["train_count"] != COUNT
        or panel["selection"] != SELECTION
        or selection["overlap"]
        or len({v["group"] for v in selection["records"]}) != 736
    ):
        raise ValueError("Training or independent data not authenticated")
    source = Path(__file__).parent
    verified(source, "cache.py", manifest["creator"])
    verified(source, "medium_panel.py", selection["program"])
    config["code"].update({"medium/" + name: sha(source / name) for name in FILES})
    config["code"].update(
        {"routed/" + name: sha(source.parent / "routed" / name) for name in ROUTING}
    )
    config["code"]["scaling/scale_report.py"] = sha(source.parent / "scaling/scale_report.py")
    cfg = dict(
        config,
        arm="b8m",
        experiment="Medium joint static electrostatics",
        panel18=PANEL,
        selection18=SELECTION,
        stage=stage["manifest"],
        verification=sha(root / "resident/verified.json"),
        epochs=EPOCHS,
        layers=DEPTH,
        width=WIDTH,
        element_rank=RANK,
        global_width=GLOBAL,
        tile=TILE,
        parents=FROZEN,
        lr=LR,
        clip=CLIP,
        warmup=WARMUP,
        validation_count=14450,
        optimizer="AdamW fused",
        schedule="5 percent warm start then cosine to 1 percent",
        parameters=37689356,
        trainable=36487430,
        weights=dict(zip(METRICS, WEIGHTS, strict=True)),
        device_bytes=torch.cuda.get_device_properties(0).total_memory,
    )
    if (
        cfg["accelerator"] != "NVIDIA A100 80GB PCIe"
        or torch.cuda.device_count() != 1
        or cfg["device_bytes"] < 78 * 2**30
        or torch.cuda.get_device_capability(0) != (8, 0)
        or any(v <= 0 or v & (v - 1) for v in (WIDTH, DEPTH, GLOBAL, RANK, TILE, WARMUP))
    ):
        raise ValueError("One A100 80GB PCIe is required for this exact calibration")
    return cfg


def load_config(root, base, folder):
    config = read_json(folder / "config.json")
    cap = config["batch"]["atom_cap"]
    predicted = identify(dict(base, resident_bytes=config["resident_bytes"]), root, cap)
    if fingerprint(predicted) != fingerprint(config):
        raise ValueError("Stale model, data, environment or code")
    return predicted


def run(args):
    root = args.root.resolve()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    base = inputs(root, device)
    parents = priors(root)
    folder = root / "calibration" / args.trial
    target = root / "runs" / args.trial
    if args.action != "calibrate":
        config = load_config(root, base, folder)
        if args.action in ("train", "resume"):
            signed(config, folder)
            reviewed = read_json(folder / "review.json")
            if (
                reviewed["decision"] != "GO"
                or reviewed["scope"] != args.trial
                or reviewed["key"] != fingerprint(config)
                or reviewed["signoff"] != sha(folder / "signoff.json")
                or reviewed["gpu"] != 1
                or not math.isfinite(reviewed["seconds_estimate"])
            ):
                raise ValueError("Review does not cover this run")
    elif folder.exists():
        raise FileExistsError(folder)
    path = root / "telemetry" / (args.trial + "-" + args.action + "-" + str(time.time_ns()))
    path.mkdir(exist_ok=False, parents=True)
    samples = Sampling(path)
    try:
        start = time.time()
        d = Staged(root, device, base["stage"])
        torch.cuda.synchronize()
        loaded = samples.report(start, time.time())
        resident = torch.cuda.memory_allocated()
        loaded["bytes"] = resident
        save_json(loaded, path / "load.json")
        print(
            "loaded",
            len(d.train),
            len(d.held),
            loaded["seconds"],
            resident,
            base["accelerator"],
            flush=True,
        )
        if args.action == "calibrate":
            base["resident_bytes"] = resident
            calibrate(root, d, parents, base, folder, samples)
        else:
            if resident != config["resident_bytes"]:
                raise ValueError("Different resident input size")
            if args.action == "recover":
                recover(d, parents, config, folder, samples)
            else:
                signed(config, folder)
                print(args.action, fingerprint(config), flush=True)
                Run(d, parents, config, target, samples).fit(resume=args.action == "resume")
    finally:
        samples.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("calibrate", "recover", "train", "resume"))
    p.add_argument("--trial", default="b8m")
    args = p.parse_args()
    if not args.trial.isidentifier() or not args.trial.startswith("b8m"):
        raise ValueError("Invalid trial directory")
    run(args)
