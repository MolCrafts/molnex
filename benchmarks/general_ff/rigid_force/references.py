"""Identity, quality checks and ordering for the independent relative-force labels.

No SCF or force field is imported. Each split is materialized separately and
each returned frame refers to the same original parent pair and pose.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

POSES = "6f70472e006c7cf78fe26f100002ceeb428de383ffa6b9ffa5d7fd405bc341ba"
MONO = "c2e27f78e02f8e04b3a5d84a155db3e7019742da22b3d1fac453368bce741531"
WORKER = "5412276d5d7573282e21de699c486b012333d420f9000ac2a425f5ea7e17de36"
PILOT = "6f41a77d3430f3488bf5b35b322944fbbe9428c53ad470f25b311e1e97065fc5"
CPU = "4e99eec799321825b9ce5b839afbce78b0ff118fed1857ed37bfd7e16460493c"
GRAD = "b21717a5f75cada831cbf68d68f77c0d926b4807f96959a30abbe710814e8a97"
PILOT_GRAD = "108378b54b9cbfea18cf6a1d479f43170c122812a0a0b7fdf54c59c43b070e9b"
CALIBRATION = "a874dabed35e6f82c38402616d1b466bfd5486b0fd2a3db3b1737cbb303acf6c"
SPEC = "7b945d70d6b51ea6d551faf0b744407855f9e54a8bc6110330d61bcba3ab1f9e"
KCAL = 627.5094740631
ELEMENTS = {"P": 4, "S": 3, "halogen": 3, "light": 6}
COUNTS = dict(confirm=512, dev=512, fit=4096)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, key):
    if len(key) != 64 or digest(path) != key:
        raise ValueError("Different file " + str(path))
    return json.loads(path.read_bytes())


def write(path, report):
    temp = path.with_suffix(".json.pending")
    temp.write_text(
        json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    temp.replace(path)
    return digest(path)


def rank(item):
    return hashlib.sha256(("general-ff-30|" + item["pair"]).encode()).hexdigest()


def ordered(records, part, count):
    if part not in COUNTS or count % 16 or not 16 <= count <= COUNTS[part]:
        raise ValueError("Invalid panel size")
    panel = [i for i, v in enumerate(records) if v["split"] == part]
    if len(panel) != COUNTS[part]:
        raise ValueError("Incomplete geometry list")
    result = []
    for cat, weight in ELEMENTS.items():
        candidates = [i for i in panel if records[i]["category"] == cat]
        if len(candidates) != len(panel) * weight // 16:
            raise ValueError("Wrong composition")
        result.extend(
            sorted(candidates, key=lambda i: rank(records[i]))[: count * weight // 16]
        )
    if len(result) != count or len({records[i]["pair"] for i in result}) != count:
        raise ValueError("Duplicate records")
    return sorted(result)


def poses(root):
    b = read(root / "data/poses.json", POSES)
    if (
        Counter(v["split"] for v in b["records"]) != COUNTS
        or len({p["pair"] for p in b["records"]}) != 5120
    ):
        raise ValueError("Wrong pair list")
    return b


def pilot_ids(records):
    # One early and one late rank per chemical category in the fixed 27
    # training list, covering the smaller and larger basis counts.
    ids = ordered(records, "fit", 4096)
    sample = []
    for cat in ELEMENTS:
        rows = sorted(
            (i for i in ids if records[i]["category"] == cat),
            key=lambda i: (records[i]["basis"], i),
        )
        sample.extend((rows[len(rows) // 4], rows[len(rows) * 7 // 8]))
    return sample


def settings(root, qm):
    status = read(root / "qm/manifest.json", qm)
    pilot = read(root / "evidence/dens1.json", PILOT)
    if (
        status["input"] != POSES
        or status["isolated"] != MONO
        or status["script"] != WORKER
        or status["config"] != pilot["config"]
        or status["status"] != pilot["status"]
        or status["pilot"] != PILOT
        or set(status["partitions"]) != set(COUNTS)
    ):
        raise ValueError("Unverified electronic structure manifest")
    return status


def validate(energy, row, basis, limits):
    if (
        not np.isfinite(
            [
                row["energy"],
                row["electron_error"],
                row["wall"],
                row["seconds"],
                energy["energy"],
            ]
        ).all()
        or not 0.0 <= row["electron_error"] <= 1.0e-7
        or min(row["grid"], row["nlc"]) < 1
        or not 0 < row["seconds"] <= row["wall"]
        or not 1 <= row["cycles"] <= 80
        or row["nao"] != basis
        or energy["nao"] != basis
        or energy["initial"] != row["initial"]
    ):
        raise ValueError("Invalid SCF certificate")
    for k in ("force", "net"):
        value = np.asarray(row[k])
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("Invalid force")
    net = float(np.linalg.norm(row["net"]))
    delta = abs(energy["energy"] - row["energy"]) * KCAL
    if net > limits["net"] or delta > limits["energy"]:
        raise ValueError(("Inconsistent translation or energy", net, delta))
    return delta, net


def check_inputs(root):
    if (
        digest(root / "evidence/acceptance.md") != SPEC
        or digest(root / "evidence/calibration.md") != CALIBRATION
    ):
        raise ValueError("Changed question or tolerances")


def certify(root, key):
    check_inputs(root)
    host = read(root / "evidence/cpu.json", CPU)
    gpu = read(root / "evidence/gpu.json", key)
    for name in ("input", "program", "settings", "unit_BOHR", "unit_KCAL"):
        if host[name] != gpu[name]:
            raise ValueError("Different protocol")
    status = gpu["provenance"]
    if (
        host["program"] != PILOT_GRAD
        or host["unit_KCAL"] != KCAL
        or status["cards"] != 1
        or "A100" not in status["model"]
        or status["memory"] < 76 * 2**30
        or status["pyscf"] != "2.15.1"
    ):
        raise ValueError("Incorrect gradient worker")
    idx = (0, 1, 3, 4, 12, 20)
    stats = []
    for a, b, i in zip(host["probes"], gpu["probes"], idx, strict=True):
        if a["index"] != i or b["index"] != i or a["nao"] != b["nao"]:
            raise ValueError("Wrong probe")
        for x in (a, b):
            grad = np.dot(x["axis"], x["force"])
            fd = -(x["plus"] - x["minus"]) * KCAL / (2 * x["step"])
            if (
                x["step"] != 0.001
                or not (0 <= x["electron_error"] <= 1.0e-7 and 1 <= x["cycles"] <= 80)
                or not np.isclose(grad - fd, x["delta"], atol=1.0e-10, rtol=0)
            ):
                raise ValueError("Pilot FD check")
        stats.append(
            (
                abs(a["energy"] - b["energy"]) * KCAL,
                np.linalg.norm(np.array(a["force"]) - b["force"]),
                np.linalg.norm(b["net"]),
                abs(b["delta"]),
            )
        )
    worst = np.max(stats, 0)
    if not np.all(worst <= [1.0e-3, 2.0e-3, 2.0e-3, 2.0e-3]):
        raise ValueError(("Failed force validation", worst))
    return gpu, worst.tolist()
