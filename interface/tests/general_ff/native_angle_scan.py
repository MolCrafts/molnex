"""Compare a native directional term with independent forces on the 52 pilot geometries."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from angle_native import morse, triplet
from native_rerun import reload
from native_scans import table
from native_shef import SERIAL
from native_switches import run_engine
from nonbonded.identity import digest, read, save

BASE = "c95d3075b72780e1ff15bc3bb581bea2450756919297a39a8f79fc9ac168c619"
TEST = "3acf35f65f70de6f0ef4d9c992a6c78737492c8770fca006e309e5757958aee4"


def inputs(source, record, entry):
    if (
        entry["pair"] != record["key"]
        or entry["identity"] != record["identity"]
        or not entry["passed"]
    ):
        raise ValueError("Mismatched input")
    plan = read(source / "scan/scan.json", entry["scan"])
    info = read(source / "first/inference.json", plan["source"])
    deck = read(source / "first/deck.json", info["deck"])
    params = read(source / "first/parameters.json", deck["parameters"])
    if (
        any(digest(source / "scan" / k) != v for k, v in plan["files"].items())
        or plan["network_calls_per_frame"]
        or deck["steps"]
        or plan["frames"] != 10
        or deck["taper"] != 14
    ):
        raise ValueError("Unexpected base")
    if digest(source / "observed.npz") != entry["arrays"]:
        raise ValueError("Changed native reference")
    with np.load(source / "observed.npz") as f:
        base = dict(f)
    indices = triplet.find(record, *[params["molecules"][k] for k in ("left", "right")])
    np.testing.assert_allclose(base["x"], [p["x"] for p in record["poses"]], atol=1e-10, rtol=0)
    return plan, indices, base


def verify(path, engine, plan, base, delta, forces):
    work = path / "engine"
    work.mkdir()
    text = run_engine(path / "scan", work, list(plan["files"]), engine, "")
    _, x, g, t, e = reload(path, plan, text)
    np.testing.assert_array_equal(x, base["x"])
    diff = e - base["energy"] - delta
    err = g - base["f"] - forces

    def maximum(a):
        return float(np.max(np.abs(a)))

    if t.shape != base["thermo"].shape:
        raise ValueError("Different components")
    check = dict(
        energy=maximum(diff),
        force=maximum(err),
        net=maximum(err.sum(1)),
        torque=maximum(np.cross(x, err).sum(1)),
        electrostatic=maximum(t[:, 2] - base["thermo"][:, 2]),
        overlay=maximum(t[:, 3] - base["thermo"][:, 3] - delta),
    )
    if t.shape[-1] == 9:
        check["amoeba"] = maximum(t[:, 7:] - base["thermo"][:, 7:])
    if not np.isfinite(list(check.values())).all() or max(check.values()) >= 1.0e-6:
        raise ValueError(check)
    return dict(
        files={k: digest(work / k) for k in [*plan["files"], "log.lammps", "frames.dump"]},
        maximum=check,
        energy=e.tolist(),
    )


def run(root, engine, books, old, source, sweep, out):
    gate = read(sweep / "check.json", TEST)
    parent = read(old / "evidence/development.json", BASE)
    idx = read(source / "index.json", parent["index"])
    records = read(books / "records/design.json", table.DESIGN)["records"]
    if (
        digest(engine) != SERIAL
        or digest(root / "evidence/spec.md") != morse.SPEC
        or gate["terms"] != digest(Path(morse.__file__))
        or not gate["results"]["flat"]["consistent"]
        or not parent["passed"]
        or parent["design"] != table.DESIGN
    ):
        raise ValueError("Missing verification")
    out.mkdir()
    results = {}
    for r in records:
        if not r["pilot"] or r["role"] != "fit":
            continue
        for mode in ("s0", "p2"):
            key = r["key"] + "-" + mode
            original = source / key
            ent = idx["records"][key]
            plan, indices, base = inputs(original, r, ent)
            case = out / key
            case.mkdir()
            shutil.copytree(original / "scan", case / "scan")
            shutil.copytree(original / "first", case / "first")
            file = case / "scan/system.in"
            file.write_text(
                morse.attach(file.read_text(), tuple(k + 1 for k in indices), base["x"])
            )
            delta, f, missing = morse.evaluate(base["x"][:, indices])
            if np.count_nonzero(missing):
                raise ValueError("Reached transition")
            expected = np.zeros_like(base["f"])
            expected[:, indices] = f
            results[key] = dict(
                indices=indices, **verify(case, engine, plan, base, delta, expected)
            )
            print(key, results[key]["maximum"], flush=True)
    if len(results) != 8:
        raise ValueError("Incomplete subset")
    print(
        save(
            out / "overlay.json",
            dict(
                trials=results,
                spec=morse.SPEC,
                baseline=BASE,
                test=TEST,
                binary=SERIAL,
                code=digest(Path(__file__)),
                sites=digest(Path(triplet.__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "engine", "books", "old", "source", "sweep", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
