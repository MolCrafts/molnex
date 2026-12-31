"""Single-device B5-all. Bounded calibration and recovery precede any full run."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from large_data import PANEL_ALL, AllData, verified
from packed import sha
from train import fingerprint, read_json, require_go, save_json
from train_expanded import EXTRA, configuration
from train_permanent import calibrate, fit, recover

TRAINING = "67ba7b250538de5b2260c8a8ead5e1f215e6ed0923302730c7933e0279398972"


def settings(root, device):
    from audit_charges import NATIVE_SPLIT_ALL
    from native_split import COUNT

    if (root / "training.sha256").read_text().split() != [TRAINING, "training.json"]:
        raise ValueError("Unregistered training seal")
    register = verified(root, "training.json", TRAINING)
    manifest = read_json(register)
    folder = Path(__file__).parent
    verified(folder, "seal_training.py", manifest["code"])
    if (
        manifest["split"] != NATIVE_SPLIT_ALL
        or manifest["panel"] != PANEL_ALL
        or manifest["count"] != COUNT
        or manifest["parent"] != EXTRA
        or list(manifest["parts"]) != [str(i) for i in range(1, 8)]
    ):
        raise ValueError("Scale manifest failed validation")
    config = configuration(root, device)
    config.update(
        experiment="b5-all-molpy",
        train_count=COUNT,
        parent=EXTRA,
        training=sha(register),
        external=PANEL_ALL,
        split_all=NATIVE_SPLIT_ALL,
        storage="node and edge discrete lossless fp16, compute fp64",
    )
    for name in (
        "large_data.py",
        "audit_charges.py",
        "prepare_eligible.py",
        "train_scale.py",
        "seal_training.py",
        "native_split.py",
        "native_roles.json",
        "project_roles.py",
        "prepare_all.py",
        "census_all.py",
        "seal_splits.py",
    ):
        config["code"]["scaling/" + name] = sha(folder / name)
    return config, manifest


def check_capacity(folder, device="cuda"):
    perf = read_json(folder / "performance.json")
    cuda = torch.device(device).type == "cuda"
    total = torch.cuda.get_device_properties(0).total_memory if cuda else 0
    if [(r["group"], r["capacity"][0]) for r in perf] != [
        ("small", 4096),
        ("medium", 4096),
        ("large", 4096),
        ("mixed", 2048),
        ("mixed", 4096),
        ("mixed", 8192),
    ] or not all(
        (0 < r["peak_bytes"] < 0.8 * total if cuda else r["peak_bytes"] == 0)
        and r["molecules_per_second"] > 0
        for r in perf
    ):
        raise ValueError("Invalid scaling benchmark or insufficient free HBM")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("calibrate", "recover", "train", "resume"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    root = args.root.resolve()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    config, manifest = settings(root, device)
    folder = root / "calibration/b5all"
    key = fingerprint(config)
    if args.action in ("train", "resume"):
        require_go(config, folder)
        check_capacity(folder, device)
        report = read_json(folder / "signoff.json")
        if (
            report.get("scope") != "B5-all MolPy permanent electrostatics"
            or report["training"] != config["training"]
        ):
            raise ValueError("Invalid sign-off")
    start = time.perf_counter()
    d = AllData(root, device, manifest)
    if device.type == "cuda":
        torch.cuda.synchronize()
        mem = torch.cuda.memory_allocated()
    else:
        mem = sum(t.untyped_storage().nbytes() for t in d.data.values())
    print(
        "loaded",
        len(d.train),
        len(d.held),
        d.sizes.sum(0).tolist(),
        mem,
        time.perf_counter() - start,
        config["accelerator"],
        key,
        flush=True,
    )
    if args.action == "calibrate":
        calibrate(d, config, folder)
        check_capacity(folder, device)
    elif args.action == "recover":
        check_capacity(folder, device)
        recover(root, d, config, folder)
        path = folder / "signoff.json"
        report = read_json(path)
        report.update(
            scope="B5-all MolPy permanent electrostatics",
            training=config["training"],
            physical_max=manifest["physical_max"],
            resident_bytes=mem,
            device=device.type,
            device_bytes=torch.cuda.get_device_properties(0).total_memory
            if device.type == "cuda"
            else None,
        )
        save_json(report, path)
        require_go(config, folder)
    else:
        fit(d, key, root / "runs/b5all", resume=args.action == "resume")


if __name__ == "__main__":
    main()
