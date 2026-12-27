"""Verify all reference subtractions and the one-to-one geometry join on 27.

This reader is intentionally independent of PySCF, the GPU worker and
the graph models. A caller must supply the exact partition digest.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from generalization.audit import POSES
from nonbonded.identity import read

PILOT = "6f41a77d3430f3488bf5b35b322944fbbe9428c53ad470f25b311e1e97065fc5"
ISOLATED = "c2e27f78e02f8e04b3a5d84a155db3e7019742da22b3d1fac453368bce741531"
WORKER = "5412276d5d7573282e21de699c486b012333d420f9000ac2a425f5ea7e17de36"
KCAL = 627.5094740631


def checked(src, stamp):
    if not isinstance(stamp, str) or len(stamp) != 64:
        raise ValueError("An explicit reference digest is required")
    item = read(src, stamp)
    if item["input"] != POSES or item["pilot"] != PILOT:
        raise ValueError("Changed method or geometry")
    return item


def valid(row):
    if (
        not np.isfinite([row[k] for k in ("energy", "electron_error", "seconds")]).all()
        or not (0 <= row["electron_error"] <= 1e-7)
        or min(row["nao"], row["grid"], row["nlc"]) < 1
        or not (1 <= row["cycles"] <= 80)
        or row["seconds"] <= 0
        or row["energy"] >= 0
    ):
        raise ValueError("Invalid monomer or dimer SCF output")


def extract(root, split, stamp):
    bundle = read(root / "data/poses.json", POSES)
    folder = root / "qm"
    mono = checked(folder / "isolated.json", ISOLATED)["records"]
    entries = checked(folder / (split + ".json"), stamp)["records"]
    group = {i: p for i, p in enumerate(bundle["records"]) if p["split"] == split}
    if (
        not group
        or set(entries) != {str(k) for k in group}
        or set(mono) != set(bundle["orientations"])
    ):
        raise ValueError("Missing or duplicate record")

    @lru_cache(maxsize=None)
    def single(name):
        item = checked(folder / "isolated" / (name + ".json"), mono[name]["file"])
        if item["name"] != name:
            raise ValueError("Monomer alias")
        valid(item["report"])
        return item["report"]

    records = []
    ids = []
    for i, p in group.items():
        value = checked(folder / split / (str(i) + ".json"), entries[str(i)]["file"])
        if value["partition"] != split or value["pair"] != p["pair"] or len(value["values"]) != 3:
            raise ValueError("Wrong partition or geometry")
        for pose, r in zip(p["poses"], value["values"], strict=True):
            valid(r)
            a, b = single(pose["a"]), single(pose["b"])
            total = KCAL * (r["energy"] - a["energy"] - b["energy"])
            if (
                r["nao"] != a["nao"] + b["nao"]
                or r["nao"] != p["basis"]
                or not 0 <= r["reciprocity"] <= 1e-6
                or len(r["response"]) != 3
                or abs(r["total"] - total) > 1e-10
                or r["initial"] not in {"fragment", "default"}
            ):
                raise ValueError("Invalid reference")
            records.append(r)
            ids.append(i)
    data = {
        k: np.asarray([r[k] for r in records])
        for k in ("total", "coulomb", "response", "cycles", "electron_error", "reciprocity")
    }
    data["original"] = np.array(ids, dtype=np.int32)
    data["retries"] = np.asarray([r["initial"] == "default" for r in records])
    if len(data["cycles"]) != 3 * len(group) or not all(
        np.isfinite(x).all() for x in data.values()
    ):
        raise ValueError("Nonfinite references")
    return data
