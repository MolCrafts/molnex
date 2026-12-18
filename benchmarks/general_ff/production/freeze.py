"""Lock B8-M and the authenticated train/monitor split before the R1 A100 jobs.

Only the training index is filtered. No validation or QM error enters eligibility.
Run in the new work directory with src, src/scaling and src/routed on PYTHONPATH.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from density_batches import epoch
from medium.cache import TRAINING
from medium.calibrate import CAPS
from medium.fit import FROZEN, fresh, frozen_signature, priors
from medium.model import DEPTH, GLOBAL, RANK, TILE, WIDTH
from medium.objective import METRICS, WEIGHTS
from packed import sha
from production.geometry import LIMITS, hash_array, mask_geometry
from reference import ELEMENTS, VERSION
from train import SEED, audit_dataset, fingerprint, read_json, save_json

BASE_CONFIG = "11afbc046278436a69156e9915d094e9cdf8110a1042353374cc3911998ee786"
ORIGINAL = "7d3c23ff063f3e698abfaafdf85b65029cdc57fcb1ec7af04050b9cb4ac9566c"
FAMILY = "B8-M"
TRIAL = "b8mr1"
EPOCHS = 24
HELD = 14450
TOTAL = 2438720
REJECTED = 400
ACTIVE = TOTAL - REJECTED
ARCH_FIELDS = (
    "network.py",
    "permanent.py",
    "reference.py",
    "routed/message.py",
    "medium/model.py",
)


def frozen_base(root):
    path = root / "evidence/parent-config.json"
    if sha(path) != BASE_CONFIG:
        raise ValueError("Unrecognized reference configuration")
    cfg = read_json(path)
    for name, h in cfg["code"].items():
        if sha(root / "src" / name) != h:
            raise ValueError("Frozen implementation has changed: " + name)
    if (
        cfg["parents"] != FROZEN
        or TRAINING != cfg["training"]
        or sha(root / "training.json") != TRAINING
        or sha(root / "resident/manifest.json") != cfg["stage"]
        or sha(root / "resident/verified.json") != cfg["verification"]
    ):
        raise ValueError("Changed priors or resident corpus")
    return cfg


def architecture(net, cfg):
    names = {k for k, v in net.named_parameters() if v.requires_grad}
    spec = {k: [list(v.shape), str(v.dtype), k in names] for k, v in net.state_dict().items()}
    count = sum(v.numel() for v in net.parameters())
    trained = sum(v.numel() for v in net.trainable())
    if (count, trained, WIDTH, DEPTH, RANK, GLOBAL, TILE) != (
        37689356,
        36487430,
        512,
        8,
        256,
        64,
        512,
    ):
        raise ValueError("B8-M tensor structure changed")
    return dict(
        family=FAMILY,
        profile="joint",
        elements=list(ELEMENTS),
        width=WIDTH,
        depth=DEPTH,
        element_rank=RANK,
        global_width=GLOBAL,
        tile=TILE,
        parameters=count,
        trainable=trained,
        frozen=count - trained,
        labels=VERSION,
        parents=FROZEN,
        model_files={k: cfg["code"][k] for k in ARCH_FIELDS},
        static=frozen_signature(net),
        state=spec,
        offline_only=True,
    )


def order_hash(slots, lengths):
    return dict(steps=len(slots), order=hash_array(slots), lengths=hash_array(lengths))


def layout(d, capacity, n):
    slots, lengths, used, cap = epoch(d, n, capacity)
    if int(lengths.sum()) != len(d.train) or not np.array_equal(
        used.sum(0), d.sizes[d.train].sum(0)
    ):
        raise ValueError("Incomplete molecular packing")
    if not np.all(used < np.asarray(cap)):
        raise ValueError("Sentinel space missing")
    return order_hash(slots, lengths)


def check_indices(train, held, indices, n):
    if (
        len(train) != TOTAL
        or len(held) != HELD
        or not np.array_equal(np.sort(np.concatenate((train, held))), np.arange(n))
    ):
        raise ValueError("Expected the complete disjoint partition")
    rejected = np.array(indices, dtype=np.int64)
    if (
        len(rejected) != REJECTED
        or np.unique(rejected).size != REJECTED
        or not np.isin(rejected, train).all()
    ):
        raise ValueError("Unrecognized exclusion")
    result = train[~np.isin(train, rejected)]
    if len(result) != ACTIVE:
        raise ValueError("Exclusion count mismatch")
    return result


def screened(d, plan):
    if (
        hash_array(d.held) != plan["held"]
        or hash_array(d.train) != plan["train"]
        or hash_array(d.sizes) != plan["sizes"]
        or plan["limits_angstrom"] != list(LIMITS)
    ):
        raise ValueError("Split has changed")
    active = check_indices(d.train, d.held, plan["excluded"], len(d.sizes))
    if (
        hash_array(active) != plan["active"]
        or d.sizes[active].sum(0).tolist() != plan["atoms_bonds"]
    ):
        raise ValueError("Training index failed replay")
    return active


def fields(folder, desc):
    def checked(k):
        ref = desc[k]
        p = folder / (k + ".bin")
        if p.stat().st_size != ref["bytes"] or sha(p) != ref["sha256"]:
            raise ValueError("Changed source field " + k)
        return k, np.memmap(p, mode="r", shape=tuple(ref["shape"]), dtype=ref["dtype"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(checked, ["x", "pairs", "sizes", "train", "held", "net"]))


def prepare(root):
    torch.set_num_threads(2)
    evidence = root / "evidence"
    cfg = frozen_base(root)
    protocol = sha(root / "initial-spec.md")
    net, _ = fresh(priors(root), "cpu")
    arch = architecture(net, cfg)
    if arch["static"] != read_json(evidence / "parent-complete.json")["frozen"]:
        raise ValueError("Initial frozen layers differ")
    print("B8-M architecture", fingerprint(arch), arch["parameters"], arch["trainable"], flush=True)
    save_json(arch, evidence / "architecture.json")
    data = audit_dataset(root)
    info = read_json(root / "resident/manifest.json")
    raw = fields(root / "resident", info["fields"])
    sizes = raw["sizes"]
    train, held = raw["train"], raw["held"]
    flagged, ext = mask_geometry(sizes, raw["x"], raw["pairs"])
    bad = train[flagged[train]]
    hv = held[flagged[held]]
    active = check_indices(train, held, bad, len(sizes))
    if len(hv) != 1 or (ext[flagged, 1] <= LIMITS[1]).any():
        raise ValueError("Suspect geometry set differs")
    print("checked", len(active), len(bad), len(held), len(hv), flush=True)
    records = [
        dict(
            index=int(k),
            charge=int(raw["net"][k]),
            bounds=ext[k].tolist(),
            split="monitor" if k in hv else "training",
        )
        for k in np.flatnonzero(flagged)
    ]
    save_json(records, evidence / "quarantine.json")
    data.update(
        dict(
            labels=VERSION,
            protocol=protocol,
            training=TRAINING,
            stage=cfg["stage"],
            structure=fingerprint(arch),
            original_model=ORIGINAL,
            limits_angstrom=list(LIMITS),
            excluded=bad.tolist(),
            flagged_monitor=hv.tolist(),
            train=hash_array(train),
            held=hash_array(held),
            active=hash_array(active),
            sizes=hash_array(sizes),
            train_count=len(active),
            held_count=len(held),
            atoms_bonds=sizes[active].sum(0).tolist(),
            charge_counts={
                str(k): int(v)
                for k, v in zip(*np.unique(raw["net"][active], return_counts=True), strict=True)
            },
            seed=SEED,
            weights=dict(zip(METRICS, WEIGHTS, strict=True)),
            quarantine=sha(evidence / "quarantine.json"),
            source=sha(Path(__file__)),
        )
    )
    d = SimpleNamespace(sizes=np.asarray(sizes), train=np.asarray(active), sentinel=len(sizes))
    plans = {}
    for cap in CAPS:
        plans[str(cap)] = [layout(d, cap, k) for k in range(EPOCHS)]
        print(cap, [p["steps"] for p in plans[str(cap)]], flush=True)
    data["plans"] = plans
    save_json(data, evidence / "dataset.json")
    print("prepared", sha(evidence / "dataset.json"), data["atoms_bonds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    prepare(p.parse_args().root.resolve())
