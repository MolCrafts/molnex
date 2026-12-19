"""Keep each native receipt paired to the exact tensor that produced it."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

import native_radial_roles as original
from cluster_transfer import data
from nonbonded.identity import digest, read, save
from radial_roles import check, export
from split_readout import predict
from split_readout.kernel import checked


def pool(a):
    doc, ids, pred, groups = original.readout(a)
    prior, idx, _ = predict.sealed(a.previous, check.LOCK, "dev")
    for k, v in ids.items():
        np.testing.assert_array_equal(v, idx[k])
    signed = read(a.previous / "eval/native-dev.json", a.native)
    # Check column 0 of the actual weight tensors for bitwise identity.
    export.inventory(a.root, a.previous, a.short, a.pin)
    drift = np.abs(pred["J"] - prior["j88"])
    checked(np.max(drift) < 1.0e-10, "Changed permanent predictions")
    deltas = []
    for i in range(original.archive.COUNT):
        label = f"J-{i:04d}"
        path = a.replay / (label + ".zip")
        checked(digest(path) == signed["archives"][label], "Mismatched J archive")
        with zipfile.ZipFile(path) as z:
            result = json.loads(z.read("result.json"))
        # Also require the original replay to agree with the *new* packed forecasts.
        deltas.append(original.runner.compare(result, pred["J"][3 * i : 3 * i + 3]))
    # Each immutable 88 receipt records native minus 88 prediction, down to the last bit.
    # Use the signed 88 prediction only to verify these receipts, never for the 99 S or P.
    original.gather(a, original.origin(a), doc, ids, dict(pred, J=prior["j88"]), groups)
    info = dict(
        replay=digest(a.root / "records/native-dev.json"),
        operator=digest(__file__),
        difference=np.max(drift, axis=0).tolist(),
        count=len(deltas),
        against_new=np.max(deltas, axis=0).tolist(),
        against_old=read(a.root / "records/native-dev.json")["maximum"]["J"],
    )
    print(info)
    print(save(a.root / "records/permanent-reuse.json", info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "short", "weights", "contacts", "work", "binary"):
        parser.add_argument(k, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--parts", type=int, default=3)
    parser.add_argument("--pilot")
    parser.add_argument("--part", type=int)
    parser.add_argument("--collect", nargs="+")
    parser.add_argument("--native")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checked(digest(args.binary) == data.ENGINE, "Invalid LAMMPS binary")
    pool(args)
