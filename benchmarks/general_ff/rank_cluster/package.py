"""Publish portable long-graph native examples and a thin extension for verified R1 tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medium.bundle import Bundle
from nonbonded.identity import digest, read
from rank_cluster import export, review

REPORT = "d6174a0de9dc76efc04ca2513b1abf6c99790253ffa436ef5013679148aa60f1"
LOCAL = Path(__file__).parent


def package(root, trial, out):
    idx = read(trial / "index.json", review.PILOT)
    stats = read(root / "evidence/pilot1.json", REPORT)
    if (
        idx["spec"] != export.SPEC
        or stats["index"] != review.PILOT
        or stats["program"] != digest(Path(review.__file__))
        or stats["runs"] != 126
        or not all(s["passed"] for s in idx["records"].values())
    ):
        raise ValueError("Changed pilot or compiler")
    native = Bundle()
    compiler = Bundle()
    for bundle in (native, compiler):
        bundle.add("LICENSE", LOCAL.parents[2] / "LICENSE")
        bundle.add("README.md", LOCAL / "README.md")
        bundle.add("protocol.md", root / "evidence/protocol.md", export.SPEC)
        bundle.add("pilot.json", root / "evidence/pilot1.json", REPORT)
        bundle.add("index.json", trial / "index.json", review.PILOT)
    compiler.add("cluster.py", LOCAL / "standalone.py")
    for mod, file in (
        ("rank_cluster.export", LOCAL / "export.py"),
        ("native_rank.reference", LOCAL.parent / "native_rank/reference.py"),
        ("native_tables.oracle", LOCAL.parent / "native_tables/oracle.py"),
        (
            "molpot.potentials.elec.slater",
            LOCAL.parents[2] / "src/molpot/potentials/elec/slater.py",
        ),
    ):
        compiler.add("src/" + mod.replace(".", "/") + ".py", file, idx["sources"].get(mod))
    count = 0
    for name, observed in idx["records"].items():
        if not name.startswith("butane-") and name not in {
            "1325-p0",
            "1325-p1",
            "1325-p2",
            "158-p2",
        }:
            continue
        count += 1
        src = trial / name / "input"
        meta = read(src / "inference.json", observed["source"])
        deck = read(src / "deck.json", meta["deck"])
        if (
            meta["cluster_spec"] != export.SPEC
            or meta["graph_calls_per_step"]
            or deck["network_calls_per_step"]
        ):
            raise ValueError("Unexpected network evaluation")
        compiler.add("requests/" + name + ".json", src / "request.json", meta["request"])
        files = dict(deck["files"])
        files.update(
            {
                "request.json": meta["request"],
                "deck.json": meta["deck"],
                "parameters.json": deck["parameters"],
                "inference.json": observed["source"],
            }
        )
        for f, expected in files.items():
            native.add(name + "/" + f, src / f, expected)
        native.add(name + "/reference.log", trial / name / "engine/log.lammps", observed["log"])
        report = dict(
            deck=meta["deck"],
            log=observed["log"],
            trajectory=observed["dump"],
            interaction=observed["energy"],
            final=observed["final"],
        )
        native.add(name + "/report.json", (json.dumps(report, sort_keys=True) + "\n").encode())
    if count != 22:
        raise ValueError("Example count")
    native.write(out / "general-ff-46-lammps.zip")
    compiler.write(out / "general-ff-46-compiler.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "trial", "out"):
        p.add_argument(name, type=Path)
    package(**vars(p.parse_args()))
