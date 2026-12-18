"""Supplement the unchanged 30A optimizer gate with physical and provenance checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit import launch
from fixed_fit.contract import digest, files, read, require, save
from fixed_fit.parity import CHECKS
from rank_fit import cache, data, replay, terms
from rigid_force import kernel, radial

INPUT = "f3512acf62769828f671d7d81384ec8d9ed251574334be1f8bbb3d0e0962ee75"
PROBE = "68bf3dcdeaa88e72945b54b11ee5d60a0ab44ec29c7b368252194eea01202db4"
NATIVE = "b0fea732905e98b7b5bc5cb50b06cb12ec7bdf6e939cceeaaf134b893e6586c7"


def changed(a, b):
    """A value in a feature, label, weight or split cannot be changed here."""
    if set(a) != set(b):
        raise ValueError("Changed tensor names")
    active = b["domain"]
    out = {}
    for k in a:
        before, after = a[k], b[k]
        if before.dtype != after.dtype or before.shape != after.shape:
            raise ValueError(("Schema drift", k))
        if k not in cache.FIELDS:
            if not np.array_equal(before, after):
                raise ValueError(("Modified training tensor", k))
            continue
        diff = after - before
        if (
            not np.isfinite(diff).all()
            or not diff.any()
            or (k.endswith("_force") and np.any(diff[~active]))
        ):
            raise ValueError(("Bad physical tensor", k))
        out[k] = dict(count=int(np.count_nonzero(diff)), maximum=float(abs(diff).max()))
    require(set(out) == set(cache.FIELDS), "Missing a physical channel")
    return out


def audit(root, previous):
    data.verify(root)
    header = read(root / "cache/fitting.json", INPUT)
    original = read(previous / "cache/fitting.json", data.PARENT)
    task = read(root / "evidence/task.json")
    ev = root / "evidence"
    code = Path(__file__).resolve().parents[1]
    require(
        header["protocol"] == data.PROTOCOL == task["protocol"]
        and header["rank"] == 2
        and task["inputs"] == INPUT
        and header["previous"] == data.PARENT
        and header["experiment"] == data.SCHEMA
        and task["module"] == "rigid_force"
        and task["files"] == files(root / "src")
        and all(digest(code / f) == h for f, h in task["files"].items())
        and all(
            original[k] == header[k]
            for k in ("records", "labels", "widths", "organic", "base", "geometry", "references")
        ),
        "Different gradient, layout or label version",
    )
    require(
        header["arrays"] == digest(root / "cache/fitting.npz")
        and original["arrays"] == digest(previous / "cache/fitting.npz"),
        "Changed archive",
    )
    with (
        np.load(previous / "cache/fitting.npz", allow_pickle=False) as a,
        np.load(root / "cache/fitting.npz", allow_pickle=False) as b,
    ):
        diff = changed(a, b)
    sample = read(ev / "probe.json", PROBE)
    info = header["audit"]
    require(
        info["source"] == digest(Path(cache.__file__))
        and info["sources"]
        == {p.stem: digest(p) for p in [Path(x.__file__) for x in (data, terms, radial)]}
        and info["source"] == sample["source"]
        and info["sources"] == sample["sources"]
        and info["fd"] == sample["fd"]
        and len(info["fd"]) == 37
        and info["graphs"] == 577
        and info["pivot"] > 0
        and info["residual"] <= 1.0e-10
        and max(info["peaks"].values()) <= 1.0e-8
        and all(max(v.values()) <= 2.0e-6 for v in info["fd"].values()),
        "Rank baseline failed",
    )
    init = read(ev / "initial.json")
    check = read(ev / "native.json", NATIVE)
    require(
        init["source"] == digest(Path(replay.__file__))
        and init["inputs"] == INPUT
        and init["arrays"] == digest(ev / "initial.npz")
        and check["step0"] == digest(ev / "initial.json")
        and check["protocol"] == data.PROTOCOL
        and set(check["errors"]) == {"static", "mutual"}
        and all(np.all(np.asarray(v) <= [1.0e-5, 1.0e-4]) for v in check["errors"].values())
        and check["frames"] == 42,
        "Unverified step-zero readout",
    )
    h = dict(
        physical=diff,
        protocol=data.PROTOCOL,
        inputs=INPUT,
        probe=PROBE,
        native=NATIVE,
        initial=digest(ev / "initial.json"),
        task=digest(ev / "task.json"),
        source=digest(Path(__file__)),
    )
    return h


def cpu(root, result):
    evidence = root / "evidence/cpu-fit.json"
    cert = read(evidence)
    launch.verify_tiny(cert["tiny"], kernel)
    require(
        cert["task"]["inputs"] == INPUT
        and cert["task"]["profile"] == result["task"]
        and cert["environment"]["device"] == "cpu"
        and set(cert["explain"]) == {"step", "predict"}
        and all(q["graphs"] == 1 and q["breaks"] == 0 for q in cert["explain"].values())
        and all(0 <= cert["parity"][k] < kernel.TOL for k in CHECKS),
        "Invalid CPU proof",
    )
    return dict(**result, host=digest(evidence))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    entry = audit(a.root, a.previous)
    if a.cpu:
        entry = cpu(a.root, entry)
        print(save(a.root / "evidence/readiness.json", entry))
    print(entry)
