"""Split exact curves before gas16 scans and compare the raw and split engine logs."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import molpy as mp
import numpy as np

import native_angle_release
import native_rerun
from cluster_transfer import data
from fixed_fit.contract import require
from native_sections import tables
from native_tables import frames
from nonbonded.identity import digest, read, save


def compiled(source, dst, plan):
    files = plan["files"]
    require(
        set(files)
        == {
            "system.in",
            "system.table",
            "system.data",
            "poses.dump",
            "system.prm",
            "system.key",
        }
        and all(digest(source / k) == v for k, v in files.items())
        and plan["frames"] == 3
        and plan["amoeba"]
        and not plan["network_calls_per_frame"],
        "Different scan inputs",
    )
    dst.mkdir()
    frame = mp.io.read_lammps_data(source / "system.data", atom_style="amoeba")
    n = frames.counts(frame)["atom_types"]
    header, parts = tables.curves(source / "system.table")
    names = {k: f"curve_{i:04d}.table" for i, k in enumerate(parts)}
    code, count, lines = tables.convert((source / "system.in").read_text(), n, names, "both")
    (dst / "system.in").write_text(code)
    for k, v in parts.items():
        (dst / names[k]).write_bytes(header + v)
    require(
        tables.reconstruct(dst, names, header) == files["system.table"], "Lossy table split"
    )
    for k in files.keys() - {"system.in", "system.table"}:
        shutil.copyfile(source / k, dst / k)
    copied = {p.name: digest(p) for p in dst.iterdir()}
    require(
        all(copied[k] == files[k] for k in files.keys() - {"system.in", "system.table"}),
        "A non-table file changed",
    )
    return dict(
        inputs=copied,
        source=files,
        pairs=count,
        sections=len(parts),
        commands=lines,
        converter=digest(Path(tables.__file__)),
        network_calls_per_frame=0,
    )


def engine(binary, source, work, plan):
    t = perf_counter()
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        tmp = Path(tmp) / "sections"
        info = compiled(source, tmp, plan)
        converted = perf_counter()
        text, receipt = native_angle_release.engine_case(
            binary, tmp, work, info["inputs"], plan["frames"]
        )
        finished = perf_counter()
    info.update(conversion=converted - t, elapsed=finished - converted)
    return text, receipt, save(work / "sections.json", info)


def verify(work, plan, stamp):
    proof = read(work / "sections.json", stamp)
    require(
        proof["source"] == plan["files"]
        and proof["converter"] == digest(Path(tables.__file__))
        and all(digest(work / k) == v for k, v in proof["inputs"].items())
        and proof["sections"] == sum(k.endswith(".table") for k in proof["inputs"])
        and proof["commands"] <= proof["pairs"]
        and not proof["network_calls_per_frame"],
        "Split or per-engine inputs changed",
    )
    return proof


def compare(binary, source, dest):
    require(digest(binary) == data.ENGINE, "Unexpected native binary")
    item = read(source / "result.json")
    old = source / "engine"
    require(
        item["engine"]
        == dict(log=digest(old / "log.lammps"), dump=digest(old / "frames.dump")),
        "Different direct rerun",
    )
    plan = read(source / "scan/scan.json", item["scan"])
    params, x, f, thermo, en = native_rerun.reload(
        source, plan, (old / "log.lammps").read_text()
    )
    dest.mkdir(parents=True)
    shutil.copytree(source / "first", dest / "first")
    work = dest / "engine"
    text, meta, h = engine(binary, source / "scan", work, plan)
    verify(work, plan, h)
    new, *measured = native_rerun.reload(dest, plan, text)
    require(new == params and meta["dump"] == item["engine"]["dump"], "Atom dump changed")
    for a, b in zip((x, f, thermo, en), measured, strict=True):
        np.testing.assert_array_equal(a, b)
    proof = dict(
        parent=digest(source / "result.json"),
        engine=meta,
        sections=h,
        binary=data.ENGINE,
        program=digest(Path(__file__)),
        frames=len(x),
    )
    print(source.name, save(dest / "parity.json", proof), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    for name in args.names:
        compare(args.binary, args.source / name, args.dest / name)
