"""Validate the complete 65A training join and CPU gate. No confirmation input."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit import launch, stage
from fixed_fit.contract import digest, files, read, require, save
from fixed_fit.parity import CHECKS
from medium_contacts import ledger
from medium_fit import cache, geometry, kernel, reference, training
from rank_fit import terms
from rigid_force import radial

BASELINE = "f1496339ddc1009cae1f9926920619dcdd461c6e97456bcd9787fbb33974cecd"
PLAN = "59a9c7dcd1f33b28e3fb6a63d3c326d30e588723f89258eaf7d6021fb2ff1097"


def initial(root, extra, stamp):
    """Match scalar axes, dense batch geometry and the native engine on 960 frames."""
    meta = read(root / "cache/geometry.json", cache.GEOMETRY)
    stats = meta["checks"]
    require(
        meta["terms"] == digest(Path(terms.__file__))
        and meta["radial"] == digest(Path(radial.__file__))
        and meta["protocol"] == geometry.PROTOCOL
        and meta["initial"] == geometry.BASE
        and len(meta["ids"]) == 384
        and stats["pivot"] > 0
        and stats["residual"] < 1e-9
        and len(stats["fd"]) == 38
        and max(stats["charge"]) < 1e-8
        and max(max(v.values()) for v in stats["fd"].values()) <= 2e-6,
        "Geometry derivative or provenance failure",
    )
    path = root / "records/baseline-dev.npz"
    proof = read(path.with_suffix(".json"), BASELINE)
    require(
        proof["program"] == digest(Path(reference.__file__))
        and proof["arrays"] == digest(path)
        and proof["indices"] == meta["indices"][-320:]
        and proof["pairs"] == meta["records"][-320:]
        and proof["protocol"] == geometry.PROTOCOL
        and proof["graphs"] == 64,
        "Changed development baseline",
    )
    with np.load(path, allow_pickle=False) as a:
        for k in ("cp", "cp_force", "pol", "pol_force"):
            np.testing.assert_allclose(a[k], extra[k][extra["dev"]], atol=1e-9, rtol=1e-13)
        errors = reference.native(
            root, "dev", "60A", stamp, a, proof, {"p60r2": "mutual", "s60r2": "static"}
        )
    return errors


def same(key, a, b):
    if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
        raise ValueError("Reconstructed input differs " + key)


def recompute(root, previous, contacts, header):
    a, b, records, doc = cache.arrays(root, contacts, previous)
    require(
        header["records"] == records
        and header["reference"] == PLAN
        and header["schema"] == kernel.NAME
        and header["protocol"] == geometry.PROTOCOL
        and header["prior"] == geometry.PARENT
        and header["geometry"] == cache.GEOMETRY
        and header["initial"] == geometry.BASE
        and header["source"] == digest(Path(cache.__file__))
        and set(header["labels"]) == {"fit", "dev"},
        "Wrong inputs, program, or coverage",
    )
    errors = initial(root, b, header["native"])
    ids, e, f = cache.labels(contacts, PLAN, **header["labels"])
    plan = read(contacts / "evidence/plan.json", PLAN)
    approved, _ = ledger.sources(doc, plan["counts"])
    require(
        ids.tolist() == approved["fit"] + approved["dev"]
        and not set(ids).intersection(approved["confirm"])
        and [doc["records"][i]["pair"] for i in ids] == records[6852:],
        "Unexpected graph or label overlap",
    )
    np.testing.assert_array_equal(b["original"], np.repeat(ids, 3))
    d = cache.assemble(a, b, e, f)
    del a, b
    metrics = header["controls"]["metrics"]
    start = []
    for j, mode in enumerate(kernel.MODES):
        item = metrics[kernel.ARMS[j]]
        require(all(item == metrics[k] for k in kernel.ARMS[j::2]), "Starts are inconsistent")
        values = np.asarray([item[k] for k in training.METRICS])
        require(
            item == training.report(values, values) and item["score"] == 1.0,
            "Inconsistent initial metrics",
        )
        start.append(values)
        check = header["controls"]["errors"][mode]
        require(
            max(check["graph"]) <= 1e-8 and np.all(np.asarray(check["native"]) <= [1e-5, 1e-4]),
            "Unverified optimizer start",
        )
    d["initial"] = np.stack(start)
    np.testing.assert_allclose(header["controls"]["units"], np.ones((2, 8)), rtol=0, atol=1e-12)
    path = root / "cache/fitting.npz"
    require(header["arrays"] == digest(path), "Changed input data")
    with np.load(path, allow_pickle=False) as packed:
        require(set(packed) == set(d), "Unexpected data arrays")
        for k, arr in d.items():
            same(k, arr, packed[k])
    return errors


def audit(root, previous, contacts, stamp):
    task = read(root / "evidence/task.json")
    header = read(root / "cache/fitting.json", stamp)
    code = Path(__file__).resolve().parents[1]
    require(
        len(stamp) == 64
        and task["inputs"] == stamp
        and task["module"] == "medium_fit"
        and task["protocol"] == geometry.PROTOCOL == digest(root / "evidence/training.md")
        and task["name"] == kernel.NAME
        and task["stage"] == digest(Path(stage.__file__))
        and task["files"] == files(root / "src")
        and all(digest(code / f) == h for f, h in task["files"].items()),
        "Different training program",
    )
    errors = recompute(root, previous, contacts, header)
    return dict(
        inputs=stamp,
        protocol=geometry.PROTOCOL,
        task=digest(root / "evidence/task.json"),
        source=digest(Path(__file__)),
        geometry=cache.GEOMETRY,
        baseline=BASELINE,
        reference=PLAN,
        native=header["native"],
        labels=header["labels"],
        errors=errors,
    )


def cpu(root, result):
    evidence = root / "evidence/cpu-fit.json"
    record = read(evidence)
    launch.verify_tiny(record["tiny"], kernel)
    require(
        record["task"]["inputs"] == result["inputs"]
        and record["task"]["profile"] == result["task"]
        and record["environment"]["device"] == "cpu"
        and set(record["explain"]) == {"step", "predict"}
        and all(x["graphs"] == 1 and x["breaks"] == 0 for x in record["explain"].values())
        and all(0 <= record["parity"][k] < kernel.TOL for k in CHECKS)
        and [r["caps"][0] for r in record["plans"]] == list(kernel.CAPS),
        "CPU capacity, compiler or numerical failure",
    )
    return dict(**result, host=digest(evidence))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "contacts"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    entry = audit(a.root, a.previous, a.contacts, a.stamp)
    if a.cpu:
        entry = cpu(a.root, entry)
        print(save(a.root / "evidence/readiness.json", entry))
    print(entry)
