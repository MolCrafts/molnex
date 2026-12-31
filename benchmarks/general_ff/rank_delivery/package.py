"""Collect verified rigid LAMMPS inputs only. No training or inference runtime is shipped."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path

from native_rank import selection
from nonbonded.identity import digest, read, save
from rank_delivery import stage

CONTROL = "7423e9397b047e7675dc19fe44c88db2e14188900799b43c33b9b7813ba140f9"
HERE = Path(__file__).resolve().parent
FIELDS = (
    "tag",
    "version",
    "polarized",
    "kind",
    "molecules",
    "atoms",
    "steps",
    "frames",
    "seconds",
    "max_site_error",
    "max_energy_error",
    "max_drift",
    "drift_basis",
)


def copy(src, dst, expected):
    dst.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dst)
    if digest(dst) != expected:
        raise ValueError(("Unexpected content", src))


def include(folder, inputs, work, tag, sig, obs, ver):
    src = inputs / tag / "isolated"
    report = read(src / "inference.json", sig["outputs"]["inference.json"])
    request = read(src / "request.json", report["request"])
    deck = read(src / "deck.json", report["deck"])
    params = read(src / "parameters.json", deck["parameters"])
    log = work / tag / "log.lammps"
    hashes = obs["outputs"]
    if (
        report["graph_calls_per_step"]
        or deck["network_calls_per_step"]
        or report != sig["report"]
        or digest(work / tag / "frames.dump") != hashes["dump"]
        or report["short_range"] != selection.READOUTS[ver]
        or request["short_range"] != ver
    ):
        raise ValueError(("Unverified model or engine outputs", tag))
    box = sig["target"] == "box"
    target = folder / ("box" if box else "cluster") / tag
    for name, h in deck["files"].items():
        copy(src / name, target / name, h)
    for k in ("request.json", "deck.json", "parameters.json", "inference.json", "charges.tsv"):
        if k in sig["outputs"]:
            copy(src / k, target / k, sig["outputs"][k])
    copy(log, target / "reference.log", hashes["log"])
    save(
        target / "report.json",
        dict(
            deck=report["deck"],
            log=hashes["log"],
            dump=hashes["dump"],
            export=sig["outputs"]["inference.json"],
            validation=obs["report"],
        ),
    )
    errors = obs["report"]["errors" if box else "maximum"]
    seconds = None
    if request["steps"]:
        (loop,) = re.findall(r"Loop time of (\S+) on 1 procs for 128 steps", log.read_text())
        seconds = float(loop)
        if not seconds > 0:
            raise ValueError("Unmeasured duration")
    if box:
        if not obs["report"]["passed"]:
            raise ValueError("Unvalidated periodic result")
        count = len(params["instances"])
    else:
        count = len(params["molecules"])
    return dict(
        tag=tag,
        version=ver,
        polarized=request["polarization"],
        kind="box" if box else "cluster",
        molecules=count,
        atoms=obs["atoms"],
        steps=request["steps"],
        frames=obs["samples"],
        seconds=seconds,
        max_site_error=errors["site" if box else "force"],
        max_energy_error=errors["total" if box else "energy"],
        max_drift=obs["drift"],
        drift_basis="per molecule" if box else "whole cluster",
    )


def build(root, src, engine, current, dest, output, evidence, stamp):
    if digest(root / "evidence/spec.md") != stage.SPEC:
        raise ValueError("Protocol changed")
    dest.mkdir()
    rows = []
    checks = {}
    for name, folder, work, key in (
        ("30A", src / "control1", src / "controlMD", CONTROL),
        ("60A", src / current, src / engine, stamp),
    ):
        ref = read(work / "index.json", key)
        book = read(folder / "index.json", ref["check"])
        if (
            ref["version"] != selection.READOUTS[name]
            or ref["spec"] != stage.SPEC
            or len(ref["records"]) != 12
            or set(ref["records"]) != set(book["records"])
        ):
            raise ValueError("Incomplete rank-specific release")
        for tag, case in ref["records"].items():
            rows.append(include(dest, folder, work, tag, book["records"][tag], case, name))
        checks[name] = dict(
            check=key,
            inputs=ref["check"],
            symmetry=ref["symmetry"],
            engines=ref["engines"],
            release=ref["version"],
            driver=ref["source"],
        )
    if len(rows) != 24 or sum(q["steps"] for q in rows) != 1536:
        raise ValueError("Missing trajectories")
    runner = HERE.parents[2] / "interface/tests/general_ff/run_with_molpy.py"
    shutil.copyfile(runner, dest / "run_with_molpy.py")
    shutil.copyfile(HERE / "NATIVE.md", dest / "README.md")
    shutil.copyfile(HERE.parents[2] / "LICENSE", dest / "LICENSE")
    save(dest / "measurements.json", dict(spec=stage.SPEC, sources=checks, rows=rows))
    with (dest / "measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    bundle = stage.archive(dest, output)
    print(save(evidence, dict(**bundle, checks=checks, code=digest(Path(__file__)))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "src", "engine", "current", "dest", "output", "evidence"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    build(**vars(p.parse_args()))
