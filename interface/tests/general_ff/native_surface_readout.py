"""Gauge both surface heads against native J single points with all atom derivatives."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import native_bounded_readout as driver
from nonbonded.identity import digest, read, save
from split_readout.kernel import checked
from surface_readout import delivery, linear


def run(root, work, out, binary, pin):
    task = read(work / "inputs.json", pin)
    checked(
        set(task["jobs"]) == set(linear.MODES)
        and task["writer"] == digest(delivery.earlier.__file__)
        and task["producer"] == digest(delivery.old.__file__),
        "Invalid job plan",
    )
    out.mkdir()
    reports = {}
    for mode, job in task["jobs"].items():
        checked(
            job["program"] == digest(delivery.__file__)
            and job["pin"] == delivery.PIN
            and job["lock"] == delivery.LOCK
            and all(r["metadata"]["variant"] == mode for r in job["cases"].values()),
            "Unverified static head",
        )
        reports[mode] = driver.verify(work / mode, out / mode, binary, job)
        print(mode, reports[mode]["summary"])
    path = root / "records/native.json"
    checked(not path.exists(), "Prior outputs")
    print(save(path, dict(origin=pin, program=digest(__file__), variants=reports)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "out", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("pin")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
