"""Run registered B7 comparisons only after per-arm checks on the actual device."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from large_data import COUNT, AllData, verified
from scale_report import frozen as parent_models
from train_scale import check_capacity
from train_scale import settings as parent_settings

from packed import sha
from routed.calibrate import EVIDENCE, calibrate, recover
from routed.effective_loss import METRICS, WEIGHTS
from routed.fit_effective import EPOCHS, LR, fit
from routed.message import ARMS, CORE, DEPTH, LATENT, LIMIT, PER_BLOCK, SCALE
from train import fingerprint, load_weights, read_json, require_go

PANEL = "2b0b2f50fce8c169e3ccd14c06a051ef6cae8ceb90fafc4e5f620bbfd28437f0"
SELECTION = "219efefdc6b3e869d19dd76fd5a5fab2db21c631a233f41617bde985cc96e278"
TRAINING = "f862f95b3f4e9d505c159fe7cb31fa2a924638d864e610c8fa58a925d756139c"
STEPS = [18517] * 8
SOURCES = (
    "message.py",
    "effective_loss.py",
    "check_message.py",
    "fit_effective.py",
    "calibrate.py",
    "train_routes.py",
    "routing_panel.py",
)


def inputs(root, device):
    cfg, manifest = parent_settings(root, device)
    if cfg["training"] != TRAINING or EPOCHS != len(STEPS) or cfg["train_count"] != COUNT:
        raise ValueError("Wrong parent data contract")
    panel = read_json(verified(root / "probes", "panel.json", PANEL))
    if panel["selection"] != SELECTION:
        raise ValueError("QM registration mismatch")
    book = read_json(verified(root / "probes", "selection.json", SELECTION))
    folder = Path(__file__).parent
    verified(folder, "routing_panel.py", book["code"])
    if book["split"] != cfg["split_all"] or book["overlap"]["previous_qm_scaffolds"]:
        raise ValueError("Incorrect QM group split")
    _, files = parent_models(root)
    parent = load_weights(root / "runs/b5all/model.pt", "cpu")
    pc = read_json(root / "calibration/b5all/config.json")
    if (
        parent["step"] != 592541
        or parent["key"] != fingerprint(pc)
        or pc["training"] != TRAINING
        or parent["arm"] != "b5"
    ):
        raise ValueError("Only the final, signed B5-all model is eligible")
    cfg.update(
        experiment="effective-charge",
        parent=files["b5all"],
        parent_key=parent["key"],
        route_panel=PANEL,
        epochs=EPOCHS,
        steps_by_epoch=STEPS,
        lr=LR,
        weights=dict(zip(METRICS, WEIGHTS, strict=True)),
        validation_count=14450,
        frozen_parameters=CORE,
        latent=LATENT,
        route_depth=DEPTH,
        bond_limit=LIMIT,
        residual_scale=SCALE,
        stored_target="effective charges",
    )
    cfg["code"].update({"routed/" + k: sha(folder / k) for k in SOURCES})
    cfg["code"]["scaling/scale_report.py"] = sha(folder.parent / "scaling/scale_report.py")
    return cfg, manifest, parent["weights"]


def experiment(cfg, arm):
    blocks = dict(b7s=1, b7e=12)[arm]
    return dict(cfg, arm=arm, element_blocks=blocks, trainable_parameters=blocks * PER_BLOCK)


def signed(cfg, folder):
    require_go(cfg, folder)
    check_capacity(folder)
    note = read_json(folder / "signoff.json")
    if (
        note["scope"] != cfg["arm"]
        or note["training"] != TRAINING
        or note["parent"] != cfg["parent"]
        or set(note["evidence"]) != set(EVIDENCE)
        or fingerprint(read_json(folder / "config.json")) != fingerprint(cfg)
        or note["device_bytes"] != torch.cuda.get_device_properties(0).total_memory
    ):
        raise ValueError("Incorrect or incomplete sign-off")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=("calibrate", "recover", "train", "resume"))
    cli.add_argument("arms", nargs="+", choices=ARMS)
    args = cli.parse_args()
    if len(args.arms) != len(set(args.arms)):
        raise ValueError("Repeated arm")
    root = args.root.resolve()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    common, manifest, parent = inputs(root, device)
    tasks = [(experiment(common, a), root / "calibration" / a) for a in args.arms]
    if args.action in ("train", "resume"):
        for cfg, folder in tasks:
            signed(cfg, folder)
    start = time.perf_counter()
    d = AllData(root, device, manifest)
    torch.cuda.synchronize()
    if (
        len(d.train) != COUNT
        or len(d.held) != 14450
        or d.sizes[d.train].sum(0).tolist() != [75527775, 78262433]
    ):
        raise ValueError("Unexpected training split or sizes")
    print(
        "loaded",
        len(d.train),
        len(d.held),
        time.perf_counter() - start,
        torch.cuda.memory_allocated(),
        common["accelerator"],
        flush=True,
    )
    for cfg, folder in tasks:
        print(args.action, cfg["arm"], fingerprint(cfg), flush=True)
        if args.action == "calibrate":
            calibrate(d, parent, cfg, folder)
        elif args.action == "recover":
            recover(root, d, parent, cfg, folder)
            signed(cfg, folder)
        else:
            signed(cfg, folder)
            fit(
                d,
                parent,
                cfg,
                fingerprint(cfg),
                root / "runs" / cfg["arm"],
                resume=args.action == "resume",
            )


if __name__ == "__main__":
    main()
