"""B5 with a larger training set and the same optimizer, holdout, priors and physics."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from packed import NATIVE_CACHE, offsets, sha
from permanent import DensityDataset
from reference import VERSION
from train import PANEL, fingerprint, read_json, require_go, training_inputs
from train_permanent import calibrate, fit, recover, spec

EXTRA = "734530d4d4e664a75f8eb5ffab073a5ce7ec865a3b29fa1da891f8be22368ca7"
TRAIN_COUNT = 303145
HELD_COUNT = 12707


class Expanded(DensityDataset):
    """Append only the active B5 columns. Preserve every original validation index."""

    def __init__(self, root, device):
        training_inputs(root)
        super().__init__(root, device)
        p = root / "extra"
        if sha(p / "manifest.json") != EXTRA:
            raise ValueError("Stale expansion")
        book = read_json(p / "manifest.json")
        if (
            book["parent"] != NATIVE_CACHE
            or book["extension"] != self.book["extension"]
            or book["registry"] != self.book["registry"]
            or book["version"] != VERSION
            or book["panel"] != PANEL
            or book["added"] != 253682
        ):
            raise ValueError("Wrong parent or split")
        for filename, digest in book["source"].items():
            if sha(Path(__file__).with_name(filename)) != digest:
                raise ValueError("Stale expansion code")
        # Point-charge Gram matrices, rhs and volumes never enter the permanent model.
        self.keys = tuple(k for k in self.keys if k not in ("volume", "rhs"))
        self.data.pop("volume")
        self.data.pop("rhs")
        fields = self.keys + ("edge", "pairs", "n", "e", "net", "probes")
        parts = {k: [] for k in fields}
        uids = []
        for name, digest in book["blocks"].items():
            if sha(p / name) != digest:
                raise ValueError(name)
            block = torch.load(p / name, map_location="cpu", weights_only=True)
            uids.extend(block["uid"])
            for k in parts:
                if (
                    block[k].dtype != self.data[k].dtype
                    or block[k].shape[1:] != self.data[k].shape[1:]
                ):
                    raise ValueError((name, k))
                parts[k].append(block[k])
        if (
            len(uids) != book["added"]
            or len(set(uids + self.text["uid"])) != len(uids) + self.sentinel
        ):
            raise ValueError("Bad sample IDs")
        extra = np.column_stack([torch.cat(parts[k]).numpy() for k in ("n", "e")])
        if tuple(extra.sum(0)) != (book["atoms"], book["edges"]):
            raise ValueError("Count mismatch")
        self.sizes = np.concatenate([self.sizes, extra])
        self.train = np.concatenate([self.train, np.arange(self.sentinel, len(self.sizes))])
        self.sentinel = len(self.sizes)
        self.text["uid"].extend(uids)
        for k in fields:
            old = self.data[k]
            tail = torch.cat(parts.pop(k)).to(self.device)
            self.data[k] = torch.cat([old[:-1], tail, old[-1:]])
        # The common packer gathers these two E-series fields. Neither is consumed in B5.
        # Give it broadcast views for shape only and remove them before returning a batch.
        for k in ("const", "dipole"):
            self.data[k] = self.data[k][-1:].expand(self.sentinel + 1, *self.data[k].shape[1:])
        self.start = {k: offsets(self.data[k]) for k in ("n", "e")}
        if (
            len(self.train) != TRAIN_COUNT
            or len(self.held) != HELD_COUNT
            or len(np.intersect1d(self.train, self.held))
        ):
            raise ValueError("Wrong final split")
        z = self.data["z"][:-1]
        if not torch.equal(
            self.data["shell_count"][:-1],
            self.data["shell_count"].new_tensor(
                [self.prior.get(str(i), {}).get("slots", 0) for i in range(54)]
            )[z],
        ):
            raise ValueError("Wrong shell counts")

    def batch(self, ids, cap):
        b = super().batch(ids, cap)
        for k in ("dipole", "const"):
            del b[k]
        return b


def configuration(root, device):
    config = spec(root, device)
    config.update(experiment="b5-expanded", extra=EXTRA, train_count=TRAIN_COUNT)
    config["code"][Path(__file__).name] = sha(Path(__file__))
    return config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("calibrate", "recover", "train", "resume"))
    p.add_argument("--stage", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(4)
    config = configuration(root, torch.device(args.device))
    folder = root / "calibration/b5x"
    if args.action in ("train", "resume"):
        require_go(config, folder)
        baseline = root / "runs/b5"
        if sha(baseline / "model.pt") != read_json(baseline / "complete.json")["weights_sha256"]:
            raise ValueError("Invalid control")
    start = time.perf_counter()
    d = Expanded(args.stage or root, args.device)
    print("load", time.perf_counter() - start, len(d.train), len(d.held), flush=True)
    if args.action == "calibrate":
        calibrate(d, config, folder)
    elif args.action == "recover":
        recover(root, d, config, folder)
    else:
        fit(d, fingerprint(config), root / "runs/b5x", resume=args.action == "resume")


if __name__ == "__main__":
    main()
