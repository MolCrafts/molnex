"""Validate the paired 78A offline delivery using independent native calculations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import native_axis_compare as native
from matched_delivery import exercise
from nonbonded.identity import digest, read, save
from split_readout.kernel import checked

SHARED = ("z", "bonds", "recipe", "q", "core", "grid", "coeff")
FORCES = ("force", "net", "torque", "system_force", "system_torque")


def identical(x, y):
    delta = 0.0
    for k in SHARED:
        a, b = (np.asarray(t[k]) for t in (x, y))
        np.testing.assert_allclose(a, b, rtol=0, atol=1.0e-9)
        if a.size:
            delta = max(delta, float(abs(a - b).max()))
    return delta


def single(a, target, bundle, spec, row):
    folder = a.suite / bundle["folder"]
    info = read(folder / "inference.json", bundle["output"])
    layout = read(folder / "deck.json", info["deck"])
    params = read(folder / "parameters.json", layout["parameters"])
    raw = read(folder.parent / "request.json", bundle["request"])
    label = spec.split("-")[1]
    checked(
        raw == exercise.case(row, label)
        and exercise.audit(info, row, label, raw, folder) == bundle["difference"],
        "Different input or short range",
    )
    output = native.compare(folder, target / spec, a.binary)
    rigid = bool(info["axes"]["projected"])
    checked(rigid == bundle["rigid"], "Inconsistent axis record")
    errors = output["errors"]
    for k, v in errors.items():
        if rigid and k == "force":
            continue
        limit = 1.0e-4 if k in FORCES else 1.0e-5
        checked(v < limit, ("Native validation", spec, k, v))
    delta = None
    if "expected" in row:
        n = len(row["molecules"][0]["xyz"])
        f = np.asarray(output["forces"])
        measured = np.r_[output["interaction"], 0.5 * (f[n:].sum(0) - f[:n].sum(0))]
        delta = abs(measured - row["expected"][label])
        checked(
            delta[0] < 1.0e-5 and max(delta[1:]) < 1.0e-4, ("Unmatched predictions", spec, delta)
        )
        delta = delta.tolist()
    return dict(output, delta=delta, rigid=rigid, parameters=bundle["difference"]), params[
        "molecules"
    ]


def run(a):
    data = read(a.root / "records/fixtures.json", exercise.FIXTURES)["cases"]
    batches = {}
    for i, pin in enumerate(a.sources):
        part = read(a.suite / f"part{i}.json", pin)
        checked(
            part["part"] == i
            and part["kit"] == a.kit
            and part["source"] == exercise.FIXTURES
            and part["program"] == digest(exercise.__file__)
            and not batches.keys() & part["records"].keys(),
            "Unpaired source",
        )
        batches.update(part["records"])
    expected = {
        tag + "-" + key + tail
        for tag in data
        for key in exercise.MODELS
        for tail in (("", "-compact") if tag in ("abc", "bw", "www") else ("",))
    }
    checked(set(batches) == expected and len(expected) == 108, "Missing coverage")
    target = a.output
    target.mkdir(parents=True)
    destination = a.root / "records/native.json"
    checked(not destination.exists(), "Previous decision")
    cases = {}
    basis = {}
    variation = 0.0
    maximum = {}
    parity = np.zeros(4)
    subset = 0.0
    for name in sorted(batches):
        tag = name.split("-")[0]
        result, sites = single(a, target, batches[name], name, data[tag])
        cases[name] = result
        if tag in basis:
            for k, v in sites.items():
                variation = max(variation, identical(basis[tag][k], v))
        else:
            basis[tag] = sites
        if name.endswith("-compact"):
            original = cases[name.removesuffix("-compact")]
            for field in ("pe", "terms", "interaction", "forces"):
                subset = max(
                    subset,
                    float(abs(np.asarray(original[field]) - np.asarray(result[field])).max()),
                )
        for k, v in result["errors"].items():
            field = k if not (result["rigid"] and k == "force") else "projection_gap"
            maximum[field] = max(maximum.get(field, 0.0), v)
        if result["delta"] is not None:
            parity = np.maximum(parity, result["delta"])
        print(name, result["rigid"], result["errors"]["force"], result["delta"], flush=True)
    remap = {
        k: native.reorder({t: cases[t + "-" + k] for t in ("abc", "remap")})
        for k in exercise.MODELS
    }
    checked(
        max(max(r.values()) for r in remap.values()) < 1.0e-8 and subset < 1.0e-8,
        "Mismatch after remapping or compacting",
    )
    rigid = sum(int(x["rigid"]) for x in cases.values())
    summary = dict(
        cases=len(cases),
        rigid=rigid,
        exact=len(cases) - rigid,
        sets=29,
        force=parity[1:].max(),
        energy=parity[0],
        maximum=maximum,
        remap=remap,
        parameters=max(r["parameters"] for r in cases.values()),
        subset=subset,
        shared=variation,
    )
    print(summary)
    print(
        save(
            destination,
            dict(
                driver=digest(__file__),
                supervision=exercise.FIXTURES,
                reader=digest(native.__file__),
                binary=digest(a.binary),
                kit=a.kit,
                parts=a.sources,
                summary=summary,
                results=cases,
                passed=True,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "suite", "output", "binary"):
        parser.add_argument(key, type=Path)
    parser.add_argument("kit")
    parser.add_argument("sources", nargs=4)
    run(parser.parse_args())
