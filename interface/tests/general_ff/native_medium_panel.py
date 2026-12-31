"""Run fixed 60A/65A rigid scans via MolPy's native LAMMPS engine and verify coverage."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import native_transfer_panel as runner
from cluster_transfer import audit, data
from medium_contacts import panel
from medium_fit import geometry
from native_rank import selection
from native_rank.validation import LIMITS
from nonbonded.identity import digest, read, save

SIZES = {"dev": 320, "confirm": 384}


def fixtures(a):
    doc, _ = geometry.inputs(a.root, a.contacts)
    if a.release not in selection.READOUTS or digest(a.binary) != data.ENGINE:
        raise ValueError("Unregistered weights or engine")
    code = a.release[:2]
    branches = ("s" + code + "r2", "p" + code + "r2")
    roster = panel.selected(doc, a.split, SIZES[a.split])
    rows = [panel.pair_data(doc, i, num) for num, (i, _) in enumerate(roster)]
    pilot = set()
    for cat in ("P", "S", "halogen", "light"):
        for face in (True, False):
            pool = [r for r in rows if r["category"] == cat and r["face"] == face]
            pilot.add(max(pool, key=lambda r: r["basis"])["number"])
            pilot.add(max(pool, key=lambda r: r["diameter"])["number"])

    def farthest(r):
        x = r["x"][-1]
        return float(np.max(np.linalg.norm(x[:, None] - x[None, :], axis=-1)))

    pilot.add(max(rows, key=farthest)["number"])
    order = sorted(pilot) + [i for i in range(len(rows)) if i not in pilot]
    sign = dict(
        protocol=geometry.PROTOCOL,
        design=panel.DESIGN,
        weights=selection.READOUTS[a.release],
        code=digest(Path(__file__)),
        support=digest(Path(panel.__file__)),
        source=runner.source(),
        split=a.split,
        branches=list(branches),
        engine=data.ENGINE,
        pilot=sorted(pilot),
    )
    return rows, branches, pilot, order, sign


def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    rows, branches, pilot, order, sign = fixtures(a)
    if not 0 <= a.shard < a.count <= 8:
        raise ValueError("Bad partition")
    numbers = order[a.shard :: a.count]
    w = a.work / str(a.shard)
    w.mkdir(parents=True, exist_ok=True)
    if (w / "signature.json").exists():
        if read(w / "signature.json") != sign:
            raise ValueError("Stale engine code")
    else:
        save(w / "signature.json", sign)
    elements = sorted({z for r in rows for s in r["molecules"] for z in selection.parse(s)["z"]})
    records = {}
    for branch in branches:
        info = selection.plan(a.weights, data.setting(branch), elements)
        model = selection.load(a.weights, info)
        for i in numbers:
            name = f"{branch}-{i:04d}"
            d = w / name
            if (d / "result.json").exists():
                result = read(d / "result.json")
            else:
                result = runner.measure(a, rows[i], branch, d, model, info, None, repeat=i in pilot)
                save(d / "result.json", result)
            audit.check_case(d, result, rows[i], branch, i in pilot)
            if i not in pilot:
                for sub in ("first", "scan", "engine"):
                    (d / sub / "system.table").unlink(missing_ok=True)
            records[name] = result
            if len(records) % 16 == 0 or i in pilot or len(records) == 1:
                print(
                    "measured",
                    name,
                    len(records),
                    round(time.monotonic() - start, 1),
                    result["maximum"]["force"],
                    flush=True,
                )
        del model
    print(save(w / "index.json", dict(signature=sign, numbers=numbers, records=records)))


def verify(a):
    torch.set_num_threads(1)
    rows, branches, pilot, order, sign = fixtures(a)
    if len(a.verify) != a.count or len(set(a.verify)) != a.count:
        raise ValueError("Missing shard signatures")
    outputs = {b: {} for b in branches}
    errors = dict.fromkeys(LIMITS, 0.0)
    endpoint = 0.0
    for j, token in enumerate(a.verify):
        d = a.work / str(j)
        index = read(d / "index.json", token)
        numbers = order[j :: a.count]
        if (
            index["signature"] != sign
            or index["numbers"] != numbers
            or set(index["records"]) != {f"{b}-{i:04d}" for b in branches for i in numbers}
        ):
            raise ValueError("Coverage mismatch")
        for b in branches:
            for i in numbers:
                k = f"{b}-{i:04d}"
                item = index["records"][k]
                outputs[b][i] = audit.check_case(d / k, item, rows[i], b, i in pilot)
                for key in errors:
                    errors[key] = max(errors[key], item["maximum"][key])
                if i in pilot:
                    endpoint = max(endpoint, item["endpoint"])
        print("verified", j, len(outputs[branches[0]]), flush=True)
    n = len(rows)
    arrays = dict(
        keys=np.array([r["key"] for r in rows]), pairs=np.array([r["pair"] for r in rows])
    )
    for b, observations in outputs.items():
        for k, prefix in enumerate(("", "f_")):
            arrays[prefix + b] = np.stack([observations[j][k] for j in range(n)])
    out = a.root / "records" / (a.split + "-" + a.release + ".npz")
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, **arrays)
    print(
        errors,
        endpoint,
        save(
            out.with_suffix(".json"),
            dict(
                signature=sign,
                shards=a.verify,
                arrays=digest(out),
                cases=n * len(outputs),
                frames=3 * n * len(outputs),
                errors=errors,
                endpoint=endpoint,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "weights", "binary", "work"):
        p.add_argument(k, type=Path)
    p.add_argument("release", choices=("60A", "65A"))
    p.add_argument("split", choices=tuple(SIZES))
    p.add_argument("--count", type=int, default=4)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--shard", type=int)
    op.add_argument("--verify", nargs="+")
    a = p.parse_args()
    if a.verify:
        verify(a)
    else:
        run(a)
