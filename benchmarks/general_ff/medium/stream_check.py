"""A CPU input-order and integrity check, not a model-training command."""

from __future__ import annotations

import argparse
import hashlib
import resource
import time
from pathlib import Path

import numpy as np
import torch

from density_batches import epoch
from medium.cache import Staged
from medium.host_stream import HostBatches
from packed import sha
from train import read_json, save_json

QUERIES = (0, 1, 2, 3, 5, 7, 11, 17, 29, 43, 101, 128, 201, 255, -2, -1)


def batch_hash(data):
    h = hashlib.sha256()
    for k, v in sorted(data.items()):
        h.update(repr((k, tuple(v.shape), str(v.dtype))).encode())
        h.update(memoryview(v.cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()


def verify_batches(d, cap):
    slots, lengths, used, caps = epoch(d, 0, cap)
    selected = slots[list(QUERIES)]
    stamps = []
    total = 0
    for i, output in d.stream(selected, caps):
        label = QUERIES[i]
        if int(output["mask"].sum()) != int(used[label, 0]) or int((output["n"] > 0).sum()) != int(
            lengths[label]
        ):
            raise ValueError("Wrong graph counts")
        row = batch_hash(output)
        if row != batch_hash(d.host.batch(torch.tensor(selected[i]), caps)):
            raise ValueError("Different tensors after transfer")
        stamps.append(row)
        total += sum(v.numel() * v.element_size() for v in output.values())
    if len(stamps) != len(QUERIES):
        raise ValueError("Missing comparisons")
    return dict(
        samples=stamps,
        staged_bytes_per_batch=total // len(stamps),
        capacity=cap,
        steps=len(slots),
        molecules=int(lengths.sum()),
        atoms=int(used[:, 0].sum()),
    )


def run(root, trial):
    cfg = read_json(root / "calibration" / trial / "config.json")
    out = root / "stream"
    out.mkdir(exist_ok=True)
    t = time.perf_counter()
    source = Staged(root, "cpu", cfg["stage"])
    transfer = time.perf_counter() - t
    data = HostBatches(source, "cpu")
    print("read", transfer, flush=True)
    cap = cfg["batch"]["atom_cap"]
    facts = verify_batches(data, cap)
    slots, lengths, _, caps = epoch(data, 0, cap)
    begin = time.perf_counter()
    processed = 0
    for i, values in data.stream(slots, caps, start=5, stop=261):
        processed += int((values["n"] > 0).sum())
    elapsed = time.perf_counter() - begin
    if i != 260 or processed != int(lengths[5:261].sum()):
        raise ValueError("Rows repeated, lost or reordered")
    result = dict(
        check=facts,
        source=cfg["stage"],
        code={k: sha(Path(__file__).with_name(k)) for k in ("host_stream.py", "stream_check.py")},
        seconds=transfer,
        packing_256=elapsed,
        milliseconds_per_batch=elapsed * 1000 / 256,
        molecules_per_second=processed / elapsed,
        peak_host_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    if not np.isfinite(result["molecules_per_second"]):
        raise ValueError("Invalid measurement")
    save_json(result, out / "host.json")
    print(
        len(facts["samples"]),
        facts["staged_bytes_per_batch"],
        result["milliseconds_per_batch"],
        result["peak_host_gib"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("trial")
    a = p.parse_args()
    torch.set_num_threads(3)
    run(a.root, a.trial)
