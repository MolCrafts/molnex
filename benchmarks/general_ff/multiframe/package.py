"""Deliver a reproducible 24A charge-only compiler and independent native engine fixtures."""

from __future__ import annotations

import argparse
from pathlib import Path

from medium.bundle import Bundle
from multiframe import export
from nonbonded.identity import digest, read

SUMS = "54e7fc48fec20cf16287e73699b0c3da763f137cd3a19d9b68f3dff95260620d"
TEST = "6e5ea38840d5bc6ea5b9cb2d82d4923520c24740edf01d79f822452d72521603"
DUAL = "4faf2832d071f27d25f53d678cf985c95e23f94b0cb5283d69b248f5717c3eea"
DUAL_INPUT = "812d1865c7503054bdbdf7111f6c9498f7900dacd6a6ca65d02495a9af0b3e1c"


def run(root, base, stage, output):
    here = Path(__file__).resolve().parent
    top = here.parents[2]
    check = read(stage / "prep/verified.json", TEST)
    head = read(root / "release/manifest.json", export.REVISION)
    registry = read(base / "weights/b8m/manifest.json", export.BASE)
    if (
        check["release"] != export.REVISION
        or check["records"] != 767
        or check["coverage"] != registry["elements"]
        or check["max_diff"] >= 1e-11
        or check["net"] >= 1e-11
        or check["source"] != digest(here / "portable_check.py")
        or digest(here / "export.py") != digest(stage / "prep/charges24.py")
        or digest(base / "SHA256SUMS") != SUMS
        or head["origin"]["manifest"] != export.BASE
    ):
        raise ValueError("Changed deployment or incomplete parity")
    book = {}
    for t in (base / "SHA256SUMS").read_text().splitlines():
        h, n = t.split("  ", 1)
        if n in book or Path(n).is_absolute() or ".." in Path(n).parts:
            raise ValueError("Unknown archive")
        book[n] = h
    b = Bundle()
    b.add("LICENSE", top / "LICENSE", book["LICENSE"])
    b.add("README.md", here / "EXPORT.md")
    b.add("RESULTS.md", here / "RESULTS.md")
    b.add("charges24.py", here / "export.py", digest(stage / "prep/charges24.py"))
    b.add("evidence/verified.json", stage / "prep/verified.json", TEST)
    b.add("evidence/selection.json", stage / "prep/small/selection.json")
    b.add("weights/24A/manifest.json", root / "release/manifest.json", export.REVISION)
    for k, t in head["tables"].items():
        b.add(f"weights/24A/{k}.npy", root / "release" / (k + ".npy"), t["sha256"])
    shards = {
        "effective.pt",
        "shared.pt",
        "manifest.json",
        "manifest.sha256",
        *(f"z{z}.pt" for z in registry["elements"]),
    }
    for k in sorted(shards):
        path = "weights/b8m/" + k
        b.add(path, base / path, book[path])
    for name, h in book.items():
        if (
            name.startswith("src/")
            and name.endswith(".py")
            and name not in ("src/export_system.py", "src/slice_medium.py")
        ):
            if name == "src/medium/charge_table.py":
                b.add(name, here.parent / "medium/charge_table.py", digest(stage / "prep" / name))
            else:
                b.add(name, base / name, h)
        elif name in (
            "examples/table.json",
            "examples/box-table.json",
            "examples/box-types.json",
            "examples/box/system.data",
        ):
            b.add(name, stage / "example" / name, h)
    eng = stage / "engines"
    test = read(eng / "reference/check64.json", DUAL)
    if not test["passed"]:
        raise ValueError("Unverified MD fixture")
    s = Bundle()
    s.add("LICENSE", top / "LICENSE", book["LICENSE"])
    s.add("README.md", here / "NATIVE.md")
    s.add(
        "compare.py",
        eng / "compare.py",
        "5e186d75a270298bc751705f1463c05e26abaae92749e63215be6a15b2c93242",
    )
    s.add(
        "run_inside_molpy.py",
        eng / "run_inside_molpy.py",
        "94a51a34ce143f3828af01dce39334fd7ab428f5913d5bd17a203e987b98cfe0",
    )
    s.add("reference/check64.json", eng / "reference/check64.json", DUAL)
    for name, h in (
        ("system.data", DUAL_INPUT),
        ("system.in", "7da023d11d495a631a40e979d498302058dfa41f4f4e50dfe4fce5393251575f"),
        ("system.in.settings", book["examples/box/system.in.settings"]),
    ):
        s.add("inputs/" + name, eng / "inputs" / name, h)
        if digest(eng / "reference/lmp64" / name) != h:
            raise ValueError("Different MD inputs")
    for sub in ("mp0", "mp64"):
        s.tree(eng / "reference" / sub, "reference/" + sub, extensions=(".json", ".npy"))
    for n in ("system.in", "log.lammps", "states.dump"):
        s.add(f"reference/lmp64/{n}", eng / "reference/lmp64" / n)
    s.write(output / "general-ff-24-native.zip")
    b.write(output / "general-ff-24-charges.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "stage", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
