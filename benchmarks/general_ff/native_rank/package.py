"""Package the verified LAMMPS examples and the separate offline R1 rank selector."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from medium.bundle import Bundle
from native_rank import selection
from native_release.package import EXTRA
from native_tables.package import NEW, R1
from nonbonded.identity import digest, read

LOCAL = Path(__file__).resolve().parent
SOURCES = "976443ce3d026f667d3ccab20f6653863de7c319c068ebfee3a772bf8eb7bc12"
PROOF = {
    "fftw4": "6af9fcea1e7252e9bf12ee2bd9f0bdbaab53df9d4c3bc12c068b1dc25f643e23",
    "direct4": "240b131649cbbc5d1229a5c737649888b0a26fe48e5b4a235e3799b5ec10f5ad",
}
PARITY = "b01f003b924747405edfe14ca040eb7eb0816964a2eb395c72b5bb124b28258e"
PARENT = "1668abd0fb026cd5c39d7cdc988ced5059263949068d836d943fd6a07cf56e33"
DIAGNOSTIC = "c520ac7558d46f9bee192233ecf5798018d1c5d1f9d3b1ea622f467f7baeb5f9"


EDGE = "9536a6602e951d686da3bd9df546eb9be63ccc350b45903296f0c74b8620d256"
WINDOW = "8c9b9570395a72c04d56495f83bd1c3e650a9bfc6f854f2566d07486a3cf64eb"
PARENT_INDEX = "3ce5226710065cca65fbf413fa28b6ba4c11b5215d614761ea3439e523987401"


def verify(root, weights, engine, tables):
    examples = root / "examples/matrix4"
    idx = read(examples / "index.json", SOURCES)
    parity = read(root / "evidence/matrix4-parity.json", PARITY)
    if (
        idx["spec"] != selection.SPEC
        or idx["base"] != selection.R1
        or idx["release"] != selection.READOUT
        or parity["index"] != SOURCES
        or len(idx["files"]) != 64
    ):
        raise ValueError("Invalid origin or coverage")
    old = read(root / "examples/matrix1/index.json", PARENT_INDEX)
    if idx["files"] != old["files"]:
        raise ValueError("Changed defaults")
    edge = read(root / "trial/edge1/index.json", EDGE)
    if len(edge["records"]) != 18 or edge["spec"] != WINDOW:
        raise ValueError("Unverified profile")
    for tag, record in edge["records"].items():
        folder = root / "trial/edge1" / tag
        export = read(folder / "inference.json", record["source"])
        tables.add(f"requests/gas14-{tag}.json", folder / "request.json", export["request"])
    for b in (engine, tables):
        b.add("proof/window.md", root / "evidence/window.md", WINDOW)
        b.add("proof/gas14.json", root / "trial/edge1/index.json", EDGE)
        b.add("LICENSE", LOCAL.parents[2] / "LICENSE")
        b.add("RESULTS.md", LOCAL / "RESULTS.md")
        b.add("proof/spec.md", root / "evidence/protocol.md", selection.SPEC)
        b.add("proof/parity.json", root / "evidence/matrix4-parity.json", PARITY)
        b.add("proof/inputs.json", examples / "index.json", SOURCES)
        b.add("proof/diagnostic.json", root / "evidence/shef.json", DIAGNOSTIC)
    trials = {}
    for tag, proof in PROOF.items():
        path = root / "evidence" / (tag + ".json")
        r = read(path, proof)
        trials[tag] = read(root / "trial" / tag / "index.json", r["index"])
        if (
            r["source"] != SOURCES
            or r["parity"] != PARITY
            or r["frames"] != 1600
            or r["checked"] != 256
            or set(r["cases"]) != set(idx["files"])
            or any(not 0 <= v <= r["bounds"][k] for k, v in r["maximum"].items())
        ):
            raise ValueError(("Different results", tag))
        for b in (engine, tables):
            b.add(f"proof/{tag}.json", path, proof)
            b.add(f"proof/{tag}-index.json", root / "trial" / tag / "index.json", r["index"])
    files = {}
    seen = set()
    for label, sha in idx["files"].items():
        folder = examples / label
        info = read(folder / "inference.json", sha)
        deck = read(folder / "deck.json", info["deck"])
        req = read(folder / "request.json", info["request"])
        cfg, items, elements = selection.decode(req)
        plan = selection.plan(weights, cfg, elements)
        if (
            any(info[k] != v for k, v in plan.items())
            or deck["network_calls_per_step"]
            or info["graph_calls_per_step"]
            or info["graphs"] != len({g for g, _ in items.values()})
        ):
            raise ValueError(("Different selection", label))
        for k, v in plan["files"].items():
            if files.setdefault(k, v) != v:
                raise ValueError("Ambiguous weight")
        seen.add(tuple(sorted(cfg.items())))
        observations = []
        for trial, index in trials.items():
            record = index["records"][label]
            path = root / "trial" / trial / label
            if (
                not record["passed"]
                or record["source"] != sha
                or digest(path / "observed.npz") != record["arrays"]
                or digest(path / "log.lammps") != record["log"]
                or digest(path / "frames.dump") != record["dump"]
            ):
                raise ValueError(("Incomplete trace", label))
            with np.load(path / "observed.npz", allow_pickle=False) as obs:
                observations.append([obs[k] for k in ("x", "f", "thermo")])
        original = root / "trial/direct1" / label / "observed.npz"
        with np.load(original, allow_pickle=False) as obs:
            observations.append([obs[k] for k in ("x", "f", "thermo")])
        for a, b, previous in zip(*observations, strict=True):
            if not np.array_equal(a, previous):
                raise ValueError(("Window regression", label))
            if not np.isfinite(a).all() or not np.array_equal(a, b):
                raise ValueError(("Different builds", label))
        tables.add(f"requests/{label}.json", folder / "request.json", info["request"])
        prefix = label + "/"
        for name, key in deck["files"].items():
            engine.add(prefix + name, folder / name, key)
        for name, key in (
            ("inference", sha),
            ("deck", info["deck"]),
            ("parameters", deck["parameters"]),
            ("request", info["request"]),
        ):
            engine.add(prefix + name + ".json", folder / (name + ".json"), key)
        obs = trials["direct4"]["records"][label]
        engine.add(
            prefix + "reference.log", root / "trial/direct4" / label / "log.lammps", obs["log"]
        )
        engine.add(
            prefix + "report.json",
            (
                json.dumps(
                    dict(deck=info["deck"], log=obs["log"], trajectory=obs["dump"]), sort_keys=True
                )
                + "\n"
            ).encode(),
        )
    if len(seen) != 18:
        raise ValueError("Missing readouts")
    return idx["modules"], files


def package(root, weights, parent, output):
    native, tables = Bundle(), Bundle()
    modules, parts = verify(root, weights, native, tables)
    tables.add("ranks.py", LOCAL / "standalone.py")
    if digest(parent / "SHA256SUMS") != PARENT:
        raise ValueError("Unexpected parent")
    ref = {line[66:]: line[:64] for line in (parent / "SHA256SUMS").read_text().splitlines()}
    for item in R1:
        path = "src/" + item + ".py"
        tables.add(path, parent / path, ref[path])
    sources = NEW | EXTRA | {"native_rank": ("selection", "frames", "export")}
    for key, names in sources.items():
        for fname in names:
            module = key + "." + fname
            path = Path(importlib.util.find_spec(module).origin)
            tables.add("src/" + key + "/" + fname + ".py", path, modules.get(module))
    for name, key in parts.items():
        tables.add("weights/" + name, weights / name, key)
    native.add("README.md", LOCAL / "NATIVE.md")
    native.add(
        "run_with_molpy.py", LOCAL.parents[2] / "interface/tests/general_ff/run_with_molpy.py"
    )
    tables.add("README.md", LOCAL / "README.md")
    tables.add("NATIVE.md", LOCAL / "NATIVE.md")
    for b, name in ((native, "lammps"), (tables, "tables")):
        b.write(output / f"general-ff-43-{name}.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "weights", "parent", "output"):
        p.add_argument(k, type=Path)
    package(**vars(p.parse_args()))
