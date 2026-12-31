"""Single-card Medium reference-conformer adapter with an authenticated parent."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from large_data import verified

from conditioned.adapter import CHANNELS, LIMIT, WIDTH
from conditioned.calibration import calibrate, identify, recover, signed
from conditioned.learn import EPOCHS, FROZEN, LR, SCOPE, Run, parent_weights
from conditioned.loss import METRICS, WEIGHTS
from medium.cache import Staged
from medium.train_medium import inputs as prior_inputs
from packed import sha
from routed.diagnose import Sampling
from train import fingerprint, read_json, save_json

PANEL = "f240742e53288bd99a2b446a8b28dea0929e05fd5ee5e2cfdcc0e26079844aea"
SELECTION = "b5cf42c66381aa2c82ab6b9b3ae1310f1fd40293e853d64b1d372fd009461154"
FILES = (
    "adapter.py",
    "loss.py",
    "learn.py",
    "calibration.py",
    "validate.py",
    "train_adapter.py",
    "assignment.py",
    "sign.py",
)


def inputs(root, device):
    cfg = prior_inputs(root / "prior", device)
    source = Path(__file__).parent
    cfg["code"].update({"conditioned/" + k: sha(source / k) for k in FILES})
    for name in ("medium_panel.py", "validate_reference.py"):
        cfg["code"]["medium/" + name] = sha(source.parent / "medium" / name)
    picked = read_json(verified(root / "probes", "selection.json", SELECTION))
    panel = read_json(verified(root / "probes", "panel.json", PANEL))
    choices = {r["group"] for r in picked["records"]}
    if (
        panel["selection"] != SELECTION
        or len(choices) != 528
        or len(panel["records"]) != 528
        or picked["overlap"]
        or picked["medium"] != cfg["panel18"]
        or picked["program"] != cfg["code"]["conditioned/assignment.py"]
        or picked["strata"] != cfg["code"]["medium/medium_panel.py"]
        or sha(root / "resident/manifest.json") != cfg["stage"]
        or sha(root / "resident/verified.json") != cfg["verification"]
    ):
        raise ValueError("Invalid isolated panel or training cache")
    cfg.update(
        arm=SCOPE,
        experiment="Single-conformer static effective charges",
        parents=FROZEN,
        parameters=37404943,
        trainable=180495,
        panel19=PANEL,
        selection19=SELECTION,
        epochs=EPOCHS,
        lr=LR,
        max_atoms=LIMIT,
        adapter_width=WIDTH,
        field_channels=CHANNELS,
        weights=dict(zip(METRICS, WEIGHTS, strict=True)),
        protocol=sha(root / "initial-spec.md"),
    )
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
    parents = parent_weights(root)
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
                or reviewed["reviewer"] != config["code"]["conditioned/sign.py"]
                or reviewed["probe_sha"]
                != sha(root / "jobs" / (reviewed["launch"] + ".probe.json"))
                or reviewed["log_sha"] != sha(root / "jobs" / (reviewed["launch"] + ".log"))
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
    p.add_argument("--trial", default=SCOPE)
    args = p.parse_args()
    if not args.trial.isidentifier() or not args.trial.startswith(SCOPE):
        raise ValueError("Invalid trial directory")
    run(args)
