"""Check that an extracted standalone diagnostic gives the same 514 contacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

INDEX = "d770467764cbe09c4e5f93a21191857967bd693a272905cac04d46473790cc89"
CSV = "3a36c5964f0910714223e92e138adce33c878793e72cabd977d9dd176ddacb73"


def load_screen(folder):
    spec = importlib.util.spec_from_file_location("portable_screen", folder / "screen.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(sys.modules["distances"].__file__).resolve() != folder.resolve() / "distances.py":
        raise ValueError("Used external imports")
    return module


def run(folder, path, index, out):
    if hashlib.sha256((path / "index.json").read_bytes()).hexdigest() != index:
        raise ValueError("Changed input inventory")
    portable = load_screen(folder)
    book = portable.read(folder / "distances.json", portable.REFERENCE)
    reference = portable.read(folder / "index.json", INDEX)
    file = folder / "coverage.csv"
    if (
        hashlib.sha256(file.read_bytes()).hexdigest() != CSV
        or reference["lookup"] != portable.REFERENCE
    ):
        raise ValueError("Wrong archive")
    with file.open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    maximum = 0.0
    count = 0
    for row in data:
        name = row["number"] + "-p2"
        bodies = portable.load(path / name / "input/parameters.json")
        (observed,) = portable.screen(book, bodies)
        delta = abs(float(row["nearest"]) - observed["distance_A"])
        maximum = max(maximum, delta)
        if delta > 1.0e-10 or observed["maps"] != [int(row[k + "_map"]) for k in ("left", "right")]:
            raise ValueError("Wrong contact")
        if observed["elements"] != [
            portable.SYMBOLS[int(row[k + "_z"])] for k in ("left", "right")
        ]:
            raise ValueError("Wrong elements")
        if len(observed["counts"]) != 3:
            raise ValueError("Missing category")
        for level, item in observed["counts"].items():
            for k, v in item.items():
                target = row[f"{level}_all_{k}"]
                if isinstance(v, float):
                    if not math.isclose(v, float(target), rel_tol=0, abs_tol=1.0e-10):
                        raise ValueError((name, k, v, target))
                elif (str(v) if v is not None else "") != target:
                    raise ValueError((name, k, v, target))
                count += 1
    if len(data) != 514 or count != 514 * 3 * 7:
        raise ValueError("Missing rows")
    info = dict(
        records=len(data),
        distance_maximum=maximum,
        comparisons=count,
        coverage=INDEX,
        source=index,
        screen=hashlib.sha256((folder / "screen.py").read_bytes()).hexdigest(),
    )
    with out.open("x", encoding="utf8") as f:
        json.dump(info, f, sort_keys=True)
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("index")
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
