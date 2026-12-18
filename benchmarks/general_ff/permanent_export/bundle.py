"""Collect checked inference sources and one frozen readout, without any training input."""

from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path

from field_response import common as c
from permanent_export import examples, topology, weights

KIT = "7a0c02337dcdb1bc04be9949245a683be03883abbb05f16f0eb7d707b207524b"
ENCODE = "7916588497c10fdc2eb1af8651cfc643a04dcdb64bdacb590e8ee9391c217308"
RIGID = "c6cc4d8bd396d9d5805861e1d5f863c6aca96404e066c32532de7709b0588480"
GUARD = "3fb14890f9a55928f2613f17fe057f1d54763a3edf2fa6df68bd7d5263c76c2d"
BASE = Path(__file__).resolve().parent.parent
SOURCE_FILES = (
    "permanent_export/infer.py",
    "permanent_export/topology.py",
    "permanent_export/coordinates.py",
    "permanent_export/render.py",
    "permanent_export/tables.py",
    "pyramidal/geometry.py",
    "pyramidal/chemistry_n.py",
    "pyramidal/atoms.py",
    "graph_frame/convert.py",
    "graph_frame/build.py",
    "graph_frame/mnx_frame.h",
    "nitrogen_axis/overlay.py",
    "nitrogen_axis/mnx_nh2.h",
    "field_response/common.py",
)


def copy(src, dest):
    c.require(src.is_file() and not dest.exists(), "Missing or conflicting module")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    c.require(c.digest(src) == c.digest(dest), "Source not copied")


def extract(path, stamp, keep):
    # Copy definitions verbatim, dropping dependencies on training records.
    c.require(c.digest(path) == stamp, "Changed source for standalone module")
    text = path.read_text()
    tree = ast.parse(text)
    nodes = [v for v in tree.body if isinstance(v, ast.FunctionDef) and v.name in keep]
    c.require(
        [v.name for v in nodes] == list(keep) and not any(v.decorator_list for v in nodes),
        "Changed inference definitions",
    )
    return "\n\n\n".join(ast.get_source_segment(text, v) for v in nodes) + "\n"


def standalone(src):
    code = """from __future__ import annotations

import molpy as mp
import numpy as np
import torch

from field_response import common as c
from native_rank import frames
from pyramidal import geometry


"""
    (src / "pyramidal/rigid.py").write_text(
        code + extract(BASE / "pyramidal/rigid.py", RIGID, ["lab", "place"])
    )
    path = BASE / "nitrogen_axis/encode.py"
    code = path.read_text().split("PROBE =")[0].replace("from pyramidal import rigid\n", "")
    (src / "nitrogen_axis/encode.py").write_text(
        code + "\n\n" + extract(path, ENCODE, ["mark", "records", "convert_prm"])
    )


def stage(a):
    dest = a.dest
    src = dest / "src"
    sums = a.kit / "SHA256SUMS"
    c.require(
        c.digest(sums) == KIT and c.digest(BASE / "permanent_export/coordinates.py") == GUARD,
        "Unrecognized v3 source or geometry screen",
    )
    dest.mkdir()
    for line in sums.read_text().splitlines():
        stamp, path = line.split("  ", 1)
        if path.startswith("src/") or path == "LICENSE":
            copy(a.kit / path, dest / path)
            c.require(c.digest(dest / path) == stamp, "Incorrect kit source")
    for name in SOURCE_FILES:
        copy(BASE / name, src / name)
    standalone(src)
    copy(BASE / "permanent_export/permanent_ff.py", dest / "permanent_ff.py")
    c.require(
        weights.extract(a.study, dest / "weights") == topology.GAMMA, "Changed coefficient file"
    )
    examples.write(dest / "examples")
    return {
        str(p.relative_to(dest)): c.digest(p) for p in sorted(dest.rglob("*")) if p.is_file()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "study", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    spec = stage(a)
    print(len(spec))
    print(
        c.save(
            a.dest / "sources.json",
            dict(
                files=spec,
                kit=KIT,
                head=weights.LOCK,
                spec=topology.SPEC,
                program=c.digest(__file__),
            ),
        )
    )
