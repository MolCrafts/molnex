"""Pack the two stock-input finite difference checks without shipping the engine."""

from __future__ import annotations

import argparse
from pathlib import Path

from angle_native.inspect_output import check
from medium.bundle import Bundle
from nonbonded.identity import digest, read

SECOND = "5e24e4bd0d1a22f470dae04c3d714326490d5cdd713f51e594063e686d591424"
FIRST = "3acf35f65f70de6f0ef4d9c992a6c78737492c8770fca006e309e5757958aee4"


def package(store, out):
    here = Path(__file__).resolve().parent
    second = read(store / "new1/report.json", SECOND)
    first = read(store / "sweep2/check.json", FIRST)
    if second["reference"] != FIRST:
        raise ValueError("Changed experiment")
    b = Bundle()
    b.add("LICENSE", here.parents[2] / "LICENSE")
    for name in ("inspect_output.py", "README.md"):
        b.add(name, here / name)
    b.add("evidence/original.json", store / "sweep2/check.json", FIRST)
    b.add("evidence/repeat.json", store / "new1/report.json", SECOND)
    for tag, t in second["controls"].items():
        for k, v in t["inputs"].items():
            if digest(store / "sweep2" / tag / "input" / k) != v:
                raise ValueError("Different native input")
            b.add(f"{tag}/{k}", store / "new1" / tag / k, v)
        for year, src in (
            ("2025", store / "sweep2" / tag / "output"),
            ("2026", store / "new1" / tag),
        ):
            result = check(src)
            item = first["results"][tag] if year == "2025" else t
            if result["within_1e-5"] != (year == "2026" or tag == "flat"):
                raise ValueError("Unexpected difference")
            for f, key in (("log.lammps", "log"), ("frames.dump", "dump")):
                b.add(f"reference/{year}/{tag}/{f}", src / f, item.get("outputs", item)[key])
    b.write(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("out", type=Path)
    package(**vars(p.parse_args()))
