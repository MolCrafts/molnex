"""Use MolPy and LAMMPS for atomic derivatives and isolated-energy-corrected interactions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_axis_compare as native
from nonbonded.identity import digest, read, save
from offline.outputs import readback
from rank_cluster.export import reference_zero
from rank_coulomb.selection import settings
from split_readout.kernel import checked
from symmetry_filter import delivery as candidate


def case(source, out, binary, record):
    checked(digest(source / "inference.json") == record["inference"], "Modified case")
    info, deck = readback(source)
    params = read(source / "parameters.json", deck["parameters"])
    checked(
        info["variant"] == record["metadata"]
        and not info["md_enabled"]
        and not info["variant"]["release"]
        and not info["axes"]["projected"]
        and not deck["steps"]
        and not deck["network_calls_per_step"]
        and params["interaction"] == reference_zero(params)
        and info["settings"] == params["settings"] == settings(2),
        "Wrong active physics",
    )
    sites = read(source / "sites.json", info["sites"])
    for i, entry in zip(sites["index"], params["molecules"].values(), strict=True):
        data = sites["molecules"][i - 1]
        for name in ("q", "coeff", "grid", "recipe", "core", "smiles", "z"):
            checked(entry[name] == data[name], "Incorrect site table")
    result = native.compare(source, out, binary)
    f = np.asarray(result["forces"])
    n = record["left"]
    net = 0.5 * (f[n:].sum(0) - f[:n].sum(0))
    d = abs(np.r_[result["interaction"], net] - record["expected"])
    result["errors"].update(locked_energy=float(d[0]), locked_force=float(d[1:].max()))
    for key, err in result["errors"].items():
        checked(
            err < (1.0e-5 if key in ("energy", "terms", "locked_energy") else 1.0e-4),
            (source, key, err),
        )
    return result


def verify(work, out, binary, job):
    checked(len(job["cases"]) >= 8, "Missing geometries")
    results = {}
    out.mkdir()
    for k, record in sorted(job["cases"].items()):
        d = record["metadata"]
        checked(
            d["operator"] == job["pin"]
            and d["program"] == job["program"]
            and d["lock"] == job["lock"],
            "Different candidate",
        )
        results[k] = case(work / k, out / k, binary, record)
        print(k, results[k]["errors"]["force"], flush=True)
    peaks = {
        k: max(r["errors"][k] for r in results.values())
        for k in next(iter(results.values()))["errors"]
    }
    symmetry = {}
    for phase in ("dev", "confirm"):
        a, b = results[phase + "0"], results[phase + "perm"]
        diff = {
            k: float(abs(np.asarray(a[k])[::-1] - np.asarray(b[k])).max())
            for k in ("coordinates", "original", "forces")
        }
        diff["energy"] = abs(a["interaction"] - b["interaction"])
        checked(max(diff.values()) < 1.0e-7, ("Remapping error", diff))
        symmetry[phase] = diff
    summary = dict(
        native=peaks,
        symmetry=symmetry,
        graphs=job["graphs"],
        replay=job["replay"],
        cases=len(results),
    )
    return dict(
        driver=digest(__file__),
        reader=digest(native.__file__),
        binary=digest(binary),
        summary=summary,
        results=results,
    )


def run(root, work, out, binary, pin):
    job = read(work / "inputs.json", pin)
    checked(
        job["program"] == digest(candidate.__file__)
        and job["pin"] == candidate.evaluate.STABLE
        and job["lock"] == candidate.LOCK,
        "Wrong readout",
    )
    report = verify(work, out, binary, job)
    print(report["summary"])
    target = root / "records/native.json"
    checked(not target.exists(), "Repeated run")
    print(save(target, dict(origin=pin, **report)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "out", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("pin")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
