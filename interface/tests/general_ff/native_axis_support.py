"""Check all atomic gradients with a real AMOEBA engine and graph-coordinate derivatives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_axis_compare as evaluator
from matched_delivery import exercise
from nonbonded.identity import digest, read, save
from split_readout.kernel import checked

LINE = "8d64e04f2452f73d2510a8a0af07926d57247db6770a3d976c2a45dfe2009ad1"
DRIVER = "b8e23d71d15e2c67b047734fbb9067b963aba5bbb20adbbdd867261c274aac91"
FORCE = ("force", "net", "torque", "system_force", "system_torque")


def run(a):
    inputs = read(a.suite / f"part{a.part}.json", a.pin)
    checked(
        inputs["kit"] == a.kit
        and inputs["code"] == digest(a.script)
        and inputs["part"] == a.part
        and inputs["source"] == exercise.FIXTURES
        and inputs["line"] == LINE,
        "Wrong slice",
    )
    root = a.work
    root.mkdir(parents=True)
    results = {}
    for tag, info in sorted(inputs["records"].items()):
        path = a.suite / info["path"]
        proof = read(path / "inference.json", info["inference"])
        deck = read(path / "deck.json", proof["deck"])
        parameters = read(path / "parameters.json", deck["parameters"])
        req = read(path.parent / "request.json", info["request"])
        audit = proof["axes"]
        checked(
            not audit["projected"]
            and audit["implementation"] == DRIVER
            and audit["reduced"] == info["reduced"]
            and parameters["axis_policy"] == audit
            and req["permanent_rank"] == parameters["settings"]["permanent_rank"] == 1
            and all(digest(path / name) == token for name, token in deck["files"].items()),
            "Unverified table",
        )
        got = evaluator.compare(path, root / tag, a.binary)
        for name, v in got["errors"].items():
            checked(v < (1.0e-4 if name in FORCE else 1.0e-5), (tag, name, v))
        checked(got["inference"] == info["inference"], "Changed export")
        results[tag] = got
        print(tag, got["errors"]["force"], flush=True)
    print(
        save(
            root / "checked.json",
            dict(
                part=a.part,
                kit=a.kit,
                pin=a.pin,
                source=digest(__file__),
                native=digest(evaluator.__file__),
                binary=digest(a.binary),
                records=results,
            ),
        )
    )


def pool(a):
    merged = {}
    for i, pin in enumerate(a.collect):
        record = read(a.work / f"part{i}/checked.json", pin)
        checked(
            record["part"] == i
            and record["kit"] == a.kit
            and record["source"] == digest(__file__)
            and record["native"] == digest(evaluator.__file__)
            and record["binary"] == digest(a.binary) == evaluator.BINARY
            and record["pin"] == a.sources[i]
            and not merged.keys() & record["records"].keys(),
            "Wrong native batch",
        )
        merged.update(record["records"])
    normal = [f"dev{i:02d}" for i in range(29)] + ["linear"]
    reduced = [s for tag in normal for s in merged[tag]["axes"]["reduced"]]
    checked(
        len(merged) == 33
        and len(reduced) == 18
        and sum(bool(merged[t]["axes"]["reduced"]) for t in normal) == 12,
        "Unexpected coverage",
    )
    worst = {k: max(z["errors"][k] for z in merged.values()) for k in merged["linear"]["errors"]}
    gaps = [
        np.abs(np.asarray(merged[k][key]) - merged[k + "-compact"][key]).max()
        for k in ("dev00", "dev12", "linear")
        for key in ("forces", "pe", "interaction", "terms")
    ]
    gap = float(max(gaps))
    checked(gap < 1.0e-8, "Different sliced inputs")
    summary = dict(count=len(merged), sets=29, reduced=len(reduced), maximum=worst, subset=gap)
    print(summary)
    destination = a.root / "records/rank1.json"
    checked(not destination.exists(), "Existing result")
    print(
        save(
            destination,
            dict(
                kit=a.kit,
                summary=summary,
                parts=a.collect,
                sources=a.sources,
                source=digest(__file__),
                binary=evaluator.BINARY,
                records=merged,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("root", "suite", "script", "work", "binary"):
        p.add_argument(x, type=Path)
    p.add_argument("kit")
    p.add_argument("--part", type=int, choices=range(3))
    p.add_argument("--pin")
    p.add_argument("--collect", nargs=3)
    p.add_argument("--sources", nargs=3)
    torch.set_num_threads(1)
    a = p.parse_args()
    (pool if a.collect else run)(a)
