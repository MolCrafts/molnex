"""Verify the constrained quadrupole variant against its own derivatives and its parents."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_axis_compare as native
from native_matched_delivery import identical
from native_quadrupole import delivery
from nonbonded.identity import digest, read, save
from offline.outputs import readback
from rank_cluster.export import reference_zero
from split_readout.kernel import checked


def run(a):
    base = read(a.prior / "records/native.json", delivery.RELEASE)
    job = read(a.work / "inputs.json", a.pin)
    checked(
        job["pin"] == delivery.MODEL
        and job["program"] == digest(delivery.__file__)
        and job["release"] == delivery.RELEASE
        and len(job["cases"]) == 36,
        "Invalid release",
    )
    cases = {}
    templates = {}
    share = 0.0
    force = energy = 0.0
    maximum = {}
    a.output.mkdir()
    for tag, token in sorted(job["cases"].items()):
        folder = a.work / tag
        checked(digest(folder / "inference.json") == token, "Changed output")
        info, deck = readback(folder)
        params = read(folder / "parameters.json", deck["parameters"])
        checked(
            info["variant"] == params["variant"]
            and info["variant"]["changed_potential"]
            and not info["variant"]["release"]
            and not info["md_enabled"]
            and not info["axes"]["projected"]
            and params["interaction"] == info["interaction"] == reference_zero(params),
            "Invalid static graph declaration",
        )
        key, mode = tag.split("-")
        if key not in templates:
            templates[key] = params["molecules"]
        for name, row in params["molecules"].items():
            share = max(share, identical(templates[key][name], row))
        if "sites" in info:
            sites = read(folder / "sites.json", info["sites"])
            for idx, row in zip(sites["index"], params["molecules"].values(), strict=True):
                checked(row["coeff"] == sites["molecules"][idx - 1]["coeff"], "Stale site table")
        got = native.compare(folder, a.output / tag, a.binary)
        for label, val in got["errors"].items():
            checked(val < (1.0e-5 if label in ("energy", "terms") else 1.0e-4), (tag, label, val))
            maximum[label] = max(maximum.get(label, 0.0), val)
        if key != "permutation":
            before = base["results"][tag]
            np.testing.assert_allclose(
                got["coordinates"], before["coordinates"], atol=1.0e-10, rtol=0
            )
            gap = float(np.abs(np.asarray(got["original"]) - before["original"]).max())
            e = abs(got["interaction"] - before["interaction"])
            got["changed_energy"] = e
            got["changed_force"] = gap
            energy = max(energy, e)
            force = max(force, gap)
        cases[tag] = got
        print(tag, got["errors"]["force"], flush=True)
    symmetry = {}
    for branch in ("J", "S", "P"):
        first = cases[delivery.REMAP + "-" + branch]
        reordered = cases["permutation-" + branch]
        delta = {
            k: float(abs(np.asarray(first[k])[::-1] - reordered[k]).max())
            for k in ("coordinates", "forces", "original")
        }
        delta["energy"] = abs(first["interaction"] - reordered["interaction"])
        checked(max(delta.values()) < 1.0e-8, ("Non-equivalent permutation", delta))
        symmetry[branch] = delta
    summary = dict(
        native=maximum,
        symmetry=symmetry,
        shared=share,
        cases=len(cases),
        difference_parent_force=force,
        difference_parent_energy=energy,
    )
    target = a.root / "records/native.json"
    checked(not target.exists(), "Prior record")
    print(summary)
    print(
        save(
            target,
            dict(
                origin=a.pin,
                binary=digest(a.binary),
                driver=digest(__file__),
                reader=digest(native.__file__),
                summary=summary,
                results=cases,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "work", "output", "binary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin")
    torch.set_num_threads(1)
    run(parser.parse_args())
