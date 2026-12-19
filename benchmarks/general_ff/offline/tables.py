"""Build the portable CPU exporter only from the checked source tree."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medium.bundle import Bundle, digest

STAGE = "b0d2d866fea32d72762db50b2f0c304df22b06bf843107de8c8a5ee80df2bbe9"
PREVIOUS = "93b6d890c84192ff6c9270967e720be8fbb7d51a0f7f43ac705e86a272ed819a"
CHECK = "4fd3b9ca61b8fe664eb9b8ca9fbdb2a4feb2c564f7cd506189cb9a7de3098bfb"


def checked(p, sha):
    if digest(p) != sha:
        raise ValueError(("Changed release material", p))
    return json.loads(p.read_bytes())


def build(tree, record, first, check, out):
    source = checked(record, STAGE)
    old = checked(first, PREVIOUS)
    tests = checked(check, CHECK)
    delta = {
        n
        for n in set(old["files"]) | set(source["files"])
        if old["files"].get(n) != source["files"].get(n)
    }
    if (
        delta != {"run_with_molpy.py"}
        or tests["source"] != PREVIOUS
        or len(tests["records"]) != 15
        or old["archives"] != source["archives"]
    ):
        raise ValueError("Exporter or sources changed after testing")
    book = Bundle()
    for name, h in source["files"].items():
        book.add(name, tree / name, h)
    book.add("README.md", Path(__file__).with_name("README.md"))
    book.add("sources.json", record, STAGE)
    if out.exists():
        raise FileExistsError(out)
    book.write(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tree", "record", "first", "check", "out"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
