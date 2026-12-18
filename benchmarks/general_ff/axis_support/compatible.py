"""Bind the 108 unmodified rank-two engine jobs to the rank-aware distribution."""

from __future__ import annotations

import argparse
from pathlib import Path

from matched_delivery import exercise
from nonbonded.identity import digest, read, save
from split_readout.kernel import checked

NATIVE = "6ef54ae04b8b8aae45e41c089c4ce239fb1f70cfeca120fd76efb23322d60afb"
MODEL = "b8e23d71d15e2c67b047734fbb9067b963aba5bbb20adbbdd867261c274aac91"
PACK = "7a0c02337dcdb1bc04be9949245a683be03883abbb05f16f0eb7d707b207524b"
OLD = "9d283a7e0bb0aaef389d0ffcf155d7cd194b9018af49f49a01ff113464b377c3"
CURRENT = [
    "7b4828b984954c7f84652fa7be1a0ca856619f3f9adee212250c547304b8be63",
    "97e6d67a25c13ab19aaac4eeccc3a3b4e2d08a892e68f5d134606d3a830fd28b",
    "d7e52ccec97c2c6b8465f9c8144430573806698583bf7b199f20b0005ab57728",
    "3b3e0f2b27735d18d2a76380590dab8cb3ea416d7ca0d031d17a46bec01479f1",
]


def tables(work, item):
    path = work / item["folder"]
    meta = read(path / "inference.json", item["output"])
    deck = read(path / "deck.json", meta["deck"])
    params = read(path / "parameters.json", deck["parameters"])
    checked(
        digest(path.parent / "request.json") == item["request"]
        and all(digest(path / file) == pin for file, pin in deck["files"].items()),
        "Engine files changed",
    )
    axes = meta.pop("axes")
    checked(params.pop("axis_policy") == axes, "Unpaired axis metadata")
    meta.pop("deck")
    if "sections" in deck:
        receipt = read(path / "sections.json", deck.pop("sections"))
        sibling = read(path.parent / "deck/deck.json", receipt.pop("parent"))
        checked(
            sibling["files"] == receipt["original"]
            and sibling["parameters"] == deck["parameters"]
            and deck["files"] == receipt["files"],
            "Unverified split curves",
        )
        deck["sections"] = receipt
    deck.pop("parameters")
    return (params, meta, deck), axes


def run(root, previous, work, prior, negative):
    old = read(previous / "records/native.json", NATIVE)
    checked(old["kit"] == OLD and old["passed"], "Wrong baseline")
    seen = {}
    files = 0
    for i, (pin, token) in enumerate(zip(old["parts"], CURRENT, strict=True)):
        before = read(prior / f"part{i}.json", pin)
        now = read(work / f"part{i}.json", token)
        checked(
            now["kit"] == PACK
            and before["kit"] == OLD
            and now["part"] == before["part"] == i
            and now["program"] == before["program"] == digest(exercise.__file__)
            and now["source"] == before["source"] == exercise.FIXTURES
            and now["records"].keys() == before["records"].keys(),
            "Different application",
        )
        for tag, item in now["records"].items():
            previous_item = before["records"][tag]
            checked(
                tag not in seen
                and previous_item["output"] == old["results"][tag]["inference"]
                and previous_item["request"] == item["request"],
                "Changed request",
            )
            a, orig = tables(prior, previous_item)
            b, active = tables(work, item)
            checked(
                a == b and active.pop("reduced") == [] and active.pop("implementation") == MODEL,
                "Numerical table or engine input changed",
            )
            orig.pop("implementation")
            checked(active == orig, "Different axes")
            files += len(b[2]["files"])
            seen[tag] = item["output"]
    checked(len(seen) == 108 and seen.keys() == old["results"].keys(), "Missing rank-two inputs")
    err = read(negative, "a297fca9400388a1e6766529c49fb99ca6e4467fa858e88495412f5cfcaea0fc")
    # Missing-element exceptions include the absolute location of the source.
    # Compare the full error text with just the directory prefix remapped.
    expected = read(
        previous / "records/rejected.json",
        "c0a26717c972d593ac7945abc919c80bdbadfd5d6044fd83e0faa89a0923463b",
    )["failures"]
    remapped = {k: v.replace(str(prior) + "/", str(work) + "/") for k, v in expected.items()}
    checked(
        err["kit"] == PACK and len(err["failures"]) == 18 and err["failures"] == remapped,
        "Different rejections",
    )
    result = root / "records/compatible.json"
    checked(not result.exists(), "Untracked output")
    print(len(seen), files)
    print(
        save(
            result,
            dict(
                kit=PACK,
                prior=NATIVE,
                parts=CURRENT,
                native_files=files,
                inputs=seen,
                program=digest(__file__),
                rejected=digest(negative),
                passed=True,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "work", "prior", "negative"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
