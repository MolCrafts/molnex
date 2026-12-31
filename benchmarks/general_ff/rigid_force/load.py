"""Validate a complete rigid-force panel against the approved 27 SCF bundle."""

from __future__ import annotations

import numpy as np

from rigid_force.references import (
    GRAD,
    POSES,
    certify,
    digest,
    ordered,
    poses,
    read,
    settings,
    validate,
)


def load(root, base, name, stamp):
    if name not in ("fit", "dev", "confirm"):
        raise ValueError("Wrong split")
    parts = read(root / "qm" / (name + ".json"), stamp)
    ev = root / "evidence"
    plan = read(ev / "label-plan.json", parts["plan"])
    src = root / "src/rigid_force"
    if (
        parts["split"] != name
        or parts["input"] != POSES
        or plan["labeler"] != parts["source"]
        or plan["labeler"] != digest(src / "labels.py")
        or plan["references"] != digest(src / "references.py")
        or plan["protocol"] != digest(ev / "labels.md")
        or plan["limits"] != {"net": 0.002, "energy": 0.001}
    ):
        raise ValueError("Changed force recipe")
    gpu, checks = certify(root, plan["gpu"])
    speed = read(ev / "speed.json", plan["speed"])
    status = settings(base, plan["qm"])
    if (
        gpu["provenance"] != status["status"]
        or speed["validation"] != checks
        or speed["code"] != digest(src / "electronic.py")
        or speed["qm"] != plan["qm"]
    ):
        raise ValueError("Uncalibrated source")
    d = poses(base)
    ids = ordered(d["records"], name, plan["counts"][name])
    if (
        parts["indices"] != ids
        or plan["indices"][name] != ids
        or set(parts["records"]) != {str(i) for i in ids}
    ):
        raise ValueError("Incorrect sample")
    old = read(base / "qm" / (name + ".json"), status["partitions"][name])
    data = []
    original = []
    maxima = np.zeros(3)
    for i in ids:
        k = str(i)
        path = name + "/" + k + ".json"
        prior = old["records"][k]["file"]
        original_item = read(base / "qm" / path, prior)
        record = read(root / "qm" / path, parts["records"][k]["file"])
        p = d["records"][i]
        if (
            record["input"] != POSES
            or record["gradient"] != GRAD
            or record["source"] != prior
            or record["index"] != i
            or record["qm"] != plan["qm"]
            or record["pair"] != p["pair"]
            or record["split"] != name
            or original_item["pair"] != p["pair"]
            or original_item["partition"] != name
            or len(record["values"]) != 3
        ):
            raise ValueError("Wrong pose or parent")
        for q, row in zip(original_item["values"], record["values"], strict=True):
            delta, net = validate(q, row, p["basis"], plan["limits"])
            maxima = np.maximum(maxima, [delta, net, row["electron_error"]])
            original.append(i)
            data.append(row["force"])
    return dict(
        force=np.asarray(data),
        original=np.array(original, np.int32),
        maxima=maxima.tolist(),
        plan=parts["plan"],
        qm=plan["qm"],
        pairs=len(ids),
        unit="kcal/mol/angstrom",
    )
