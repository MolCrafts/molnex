"""Build a self-contained 31B compiler without higher-rank or total-energy weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medium.bundle import Bundle
from nonbonded.identity import digest, read
from nonbonded.pair_export import MASS
from static_cloud import audit, lookup

TABLES = "61bf2ff3a6dea003e2ef53a06bbd63ca933b34f7e63093cf7d5e7a3e50cb142b"
PILOT = "01cc4fd13e68900e2f843ff0ccd99c20158c5947efb617fef8f91941f04f59db"
REVIEW = "7cfd954f70a3387fd220b2e97d76b945835192771278a92cdb583dde08780cd1"
LOCAL = Path(__file__).resolve().parent


def compiler_sources(bundle, origin):
    if digest(origin / "SHA256SUMS") != TABLES:
        raise ValueError("Unexpected base")
    for line in (origin / "SHA256SUMS").read_text().splitlines():
        k, rel = line[:64], line[66:]
        if rel.startswith("src/"):
            bundle.add(rel, origin / rel, k)
    for mod in ("export", "lookup"):
        bundle.add(f"src/static_cloud/{mod}.py", LOCAL / (mod + ".py"))
    bundle.add("src/cloud_fit/sites.py", LOCAL.parent / "cloud_fit/sites.py")
    bundle.add("cloud.py", LOCAL / "standalone.py")


def package(root, trial, origin, out):
    report = read(root / "evidence/pilot2.json", REVIEW)
    book = read(trial / "index.json", PILOT)
    if (
        report["index"] != PILOT
        or report["program"] != digest(Path(audit.__file__))
        or report["runs"] != 18
        or report["unique_graphs"] != 24
        or book["spec"] != lookup.SPEC
        or not all(r["passed"] for r in book["records"].values())
    ):
        raise ValueError("Unexpected pilot")
    native, offline = Bundle(), Bundle()
    for target in (native, offline):
        target.add("README.md", LOCAL / "README.md")
        target.add("LICENSE", LOCAL.parents[2] / "LICENSE")
        target.add("protocol.md", root / "evidence/spec.md", lookup.SPEC)
        target.add("evidence/index.json", trial / "index.json", PILOT)
        target.add("evidence/pilot.json", root / "evidence/pilot2.json", REVIEW)
        target.add("evidence/development.json", root / "evidence/reproduce.json", audit.PARITY)
    compiler_sources(offline, origin)
    selection = lookup.plan(root / "weights", sorted(MASS))
    for name, h in selection["files"].items():
        if "dipole" in name or "quadrupole" in name or "27A" in name:
            raise ValueError("Unexpected extra head")
        offline.add("weights/" + name, root / "weights" / name, h)
    meta = read(trial / "graphs/inference.json", book["graphs"])
    table = read(trial / "graphs/sites.json", meta["table"])
    offline.add("requests/graphs.json", trial / "graphs/input.json", meta["source"])
    offline.add("example/sites.tsv", trial / "graphs/sites.tsv", table["sites"])
    offline.add("example/sites.json", trial / "graphs/sites.json", meta["table"])
    offline.add("example/inference.json", trial / "graphs/inference.json", book["graphs"])
    offline.add("example/input.json", trial / "graphs/input.json", meta["source"])
    for tag, sample in book["records"].items():
        src = trial / tag / "input"
        info = read(src / "inference.json", sample["source"])
        deck = read(src / "deck.json", info["deck"])
        sites = read(src / "sites.json", info["table"])
        if info["cloud_spec"] != lookup.SPEC or info["graph_calls_per_step"] or deck["steps"]:
            raise ValueError("Unexpected switches")
        offline.add("requests/" + tag + ".json", src / "input.json", info["source"])
        files = deck["files"] | {
            "inference.json": sample["source"],
            "request.json": info["request"],
            "input.json": info["source"],
            "parameters.json": deck["parameters"],
            "deck.json": info["deck"],
            "sites.json": info["table"],
            "sites.tsv": sites["sites"],
        }
        for key, h in files.items():
            native.add(tag + "/" + key, src / key, h)
        native.add(tag + "/reference.log", trial / tag / "engine/log.lammps", sample["log"])
        record = dict(
            deck=info["deck"], log=sample["log"], trajectory=sample["dump"], energy=sample["energy"]
        )
        native.add(tag + "/report.json", (json.dumps(record, sort_keys=True) + "\n").encode())
    native.write(out / "general-ff-47-lammps.zip")
    offline.write(out / "general-ff-47-tables.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "trial", "origin", "out"):
        p.add_argument(name, type=Path)
    package(**vars(p.parse_args()))
