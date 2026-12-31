"""Deterministic archive with the portable, offline training-distance lookup."""

from __future__ import annotations

import argparse
from pathlib import Path

from contact_coverage import report, screen
from medium.bundle import Bundle
from nonbonded.identity import read

SUMMARY = "bc9d6e0a1d354a134cfaa26f9b263835e2f63a0dbe4c3e45dcc715c1fcdfcca7"
EXAMPLE = "c6affee6368c6e3014330854c0916bf04a102812e126a0d5580a7c7b1946f39b"


def run(root, example, output):
    here = Path(__file__).resolve().parent
    info = read(root / "evidence/report.json", SUMMARY)
    index = read(root / "evidence/index.json", report.INDEX)
    deck = read(example / "deck.json")
    if (
        deck["parameters"] != EXAMPLE
        or info["index"] != report.INDEX
        or index["lookup"] != screen.REFERENCE
    ):
        raise ValueError("Inputs differ")
    bundle = Bundle()
    bundle.add("LICENSE", here.parents[2] / "LICENSE")
    bundle.add("screen.py", here / "screen.py")
    bundle.add("README.md", here / "README.md")
    bundle.add("distances.py", here / "distances.py", index["query"])
    bundle.add("distances.json", root / "records/distances.json", screen.REFERENCE)
    bundle.add("index.json", root / "evidence/index.json", report.INDEX)
    bundle.add("report.json", root / "evidence/report.json", SUMMARY)
    bundle.add("coverage.csv", root / "records/coverage.csv", info["csv"])
    bundle.add("example/parameters.json", example / "parameters.json", EXAMPLE)
    bundle.add("example/deck.json", example / "deck.json")
    bundle.write(output / "general-ff-49-coverage.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "example", "output"):
        p.add_argument(n, type=Path)
    run(**vars(p.parse_args()))
