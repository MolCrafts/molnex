"""Collect a single copy of signed R1 weights and the tested native export paths."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

from nonbonded.identity import digest
from offline import cli

RELEASES = {
    "22-medium": "54e7fc48fec20cf16287e73699b0c3da763f137cd3a19d9b68f3dff95260620d",
    "24-charges": "4dd59f428211b3b2c0e075483353c416cf6e1de197755c52fd9bd5da732bba49",
    "36-tables": "038552b753a8451495e3ead0874515dee1d8f1fbd747cecf2f86d040bd9f57e8",
    "37-compiler": "3f4c682b8cf29fd7fd719343f02c119ec2fdb31813e1a7e3352f8670e250b9aa",
    "43-tables": "61bf2ff3a6dea003e2ef53a06bbd63ca933b34f7e63093cf7d5e7a3e50cb142b",
    "44-compiler": "6e3205a059175521fac8d6c197b6c29c00e0255d76f62fedd727ec8f5c8680d9",
    "46-compiler": "991a75e533cdec25edf791cbd74cf00889b1fde1463bbab3c8cbc0216f59af39",
    "47-tables": "6293e7645d10d03746c21a09d9f5f623d8e05cf384b4df42c1721f81859bf673",
}
LOCAL = Path(__file__).resolve().parent
MODULES = (
    "native_release.export",
    "native_release.pins",
    "native_release.weights",
    "native_release.finite",
    "native_tables.schema",
    "native_tables.inference",
    "native_rank.frames",
    "native_rank.selection",
    "native_rank.export",
    "nonbonded.pair_export",
    "rank_cluster.export",
    "rank_box.export",
    "polar_box.pins",
)
TARGETS = {
    "22-medium": {
        "examples/table.json": "requests/charges.json",
        "examples/box-table.json": "requests/box-charges.json",
        "examples/box-types.json": "examples/types.json",
        "examples/box/system.data": "examples/system.data",
    },
    "24-charges": {"charges24.py": "src/charges24.py"},
    "46-compiler": {
        "requests/butane-r0-S.json": "requests/cluster-charge.json",
        "requests/butane-r2-P-cp-27.json": "requests/cluster-27A.json",
    },
    "44-compiler": {
        "requests/mix-r2-P.json": "requests/box-27A.json",
        "requests/water-r1-S.json": "requests/water-27A.json",
    },
    "47-tables": {
        "requests/graphs.json": "requests/cloud.json",
        "requests/butane.json": "requests/cloud-energy.json",
    },
}


def asset(buf):
    return hashlib.sha256(buf).hexdigest()


def hash_tree(root):
    return {
        p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def stage(source, tree, report):
    tree.mkdir()
    hashes = {}
    for pkg, lock in RELEASES.items():
        with ZipFile(source / f"general-ff-{pkg}.zip") as z:
            manifest = z.read("SHA256SUMS")
            if asset(manifest) != lock:
                raise ValueError(("Different release", pkg))
            expected = {
                k: h for h, k in (line.split(maxsplit=1) for line in manifest.decode().splitlines())
            }
            entry = TARGETS.get(pkg, {})
            if not set(entry) <= expected.keys():
                raise ValueError((pkg, "Missing sample"))
            for name, h in expected.items():
                if name in entry:
                    key = entry[name]
                elif name.startswith("src/") and name.endswith(".py"):
                    key = name
                elif name.startswith(
                    ("weights/b8m/", "weights/24A/", "weights/27A/", "weights/30A/", "weights/31B/")
                ):
                    key = name
                else:
                    continue
                if key in hashes:
                    if hashes[key] == h:
                        continue
                    if key != "src/medium/charge_table.py" and key not in {
                        "src/" + m.replace(".", "/") + ".py" for m in MODULES
                    }:
                        raise ValueError(("Release conflict", pkg, key))
                raw = z.read(name)
                if asset(raw) != h:
                    raise ValueError((pkg, name))
                p = tree / key
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(raw)
                hashes[key] = h
    for name in MODULES:
        path = Path(importlib.util.find_spec(name).origin)
        key = "src/" + name.replace(".", "/") + ".py"
        if key not in hashes:
            raise ValueError(("Unrecognized source file", key))
        (tree / key).write_bytes(path.read_bytes())
    if digest(tree / "weights/b8m/manifest.json") != cli.BASE:
        raise ValueError("R1 version")
    (tree / "ff.py").write_bytes((LOCAL / "cli.py").read_bytes())
    (tree / "LICENSE").write_bytes((LOCAL.parents[2] / "LICENSE").read_bytes())
    (tree / "run_with_molpy.py").write_bytes(
        (LOCAL.parents[2] / "interface/tests/general_ff/run_with_molpy.py").read_bytes()
    )
    for k in ["cluster", "box", "water"]:
        ref = json.loads((tree / f"requests/{k}-27A.json").read_bytes())
        for label, options in [
            ("30A", dict(short_range="30A")),
            ("30A-static", dict(short_range="30A", permanent_rank=0, polarization=False)),
        ]:
            req = dict(ref, **options)
            (tree / f"requests/{k}-{label}.json").write_text(
                json.dumps(req, indent=2, ensure_ascii=False) + "\n"
            )
    source_index = hash_tree(tree)
    report.write_text(
        json.dumps(dict(archives=RELEASES, files=source_index), sort_keys=True, indent=2) + "\n"
    )
    print(len(source_index), digest(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "tree", "report"):
        p.add_argument(key, type=Path)
    stage(**vars(p.parse_args()))
