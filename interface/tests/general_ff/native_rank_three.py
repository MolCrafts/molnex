"""Replay rigid 3B-69 subsets through MolPy and unmodified LAMMPS."""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import native_angle_release as engine
import native_short_range as reader
from fixed_fit.contract import digest, read, save, signature
from native_rank import selection
from rank_cluster import export, validation
from rank_three import audit, design


def places(params):
    start = 0
    results = []
    for t in params["molecules"].values():
        n = len(t["z"])
        site = {
            k: t[k]
            for k in ("z", "q", "alpha", "thole", "coeff", "recipe", "smiles", "core", "grid")
            if k in t
        }
        results.append(signature(dict(**site, x=params["initial"][start : start + n])))
        start += n
    return results


def inspect(path, req, names, info):
    src = path / "input"
    dest = path / "engine"
    params, deck = design.verify_input(src, req, names, info)
    text = (dest / "log.lammps").read_text()
    if (
        not text.startswith("LAMMPS (30 Sep 2026)")
        or "WARNING:" in text
        or "ERROR:" in text
        or "Total wall time:" not in text
        or "Dangerous builds = 0" not in text
        or "run 0" not in text
        or not deck["files"]
    ):
        raise ValueError("Invalid engine output")
    for k, h in deck["files"].items():
        for folder in (src, dest):
            p = folder / k
            if k == "system.table" and not p.exists():
                continue
            if digest(p) != h:
                raise ValueError("Changed engine input")
    x, f, t = reader.frames(dest / "frames.dump", text, len(params["initial"]), 0, True)
    np.testing.assert_allclose(x[0], params["initial"], rtol=0, atol=1e-10)
    check = validation.compare(params, x, f, t, 0)
    (observed,) = re.findall(r"^Rigid interaction kcal/mol (\S+)$", text, re.M)
    zero = export.reference_zero(params)
    if zero != params["interaction"]:
        raise ValueError("Invalid isolated offset")
    energy = float(observed)
    np.testing.assert_allclose(energy, t[0, 1] - zero["reference_pe"], atol=1e-8, rtol=0)
    terms = [float(t[0, 7] - zero["reference_pe"]), float(t[0, 8]), float(t[0, 3])]
    np.testing.assert_allclose(sum(terms), energy, atol=1e-8, rtol=0)
    return dict(
        names=names,
        monomers=places(params),
        terms=terms,
        interaction=energy,
        isolated=zero["reference_pe"],
        maximum=check["maximum"],
        numerics=check["details"],
        curve_count=deck["curves"],
        curve_bytes=(src / "system.table").stat().st_size
        if (src / "system.table").exists()
        else None,
        inference=digest(src / "inference.json"),
        log=digest(dest / "log.lammps"),
        frames=digest(dest / "frames.dump"),
    )


def unit(a, path, req, names, items, info, model, keep):
    src = path / "input"
    dest = path / "engine"
    proof = path / "result.json"
    if proof.exists():
        record = read(proof)
        actual = inspect(path, req, names, info)
        if record["curve_bytes"] is not None and not keep and actual["curve_bytes"] is None:
            actual["curve_bytes"] = record["curve_bytes"]
        if record != actual:
            raise ValueError("Subset validation changed")
        return actual
    path.mkdir(parents=True)
    export.render(src, req, items, model, info)
    _, deck = design.verify_input(src, req, names, info)
    _, outputs = engine.engine_case(a.binary, src, dest, deck["files"], 1)
    record = inspect(path, req, names, info)
    if (
        record["log"] != outputs["log"]
        or record["frames"] != outputs["dump"]
        or (record["curve_bytes"] is None) != ("system.table" not in deck["files"])
    ):
        raise ValueError("Incomplete reproduction")
    save(proof, record)
    for sub in (dest,) if keep else (src, dest):
        (sub / "system.table").unlink(missing_ok=True)
    return record


def branch(a, name):
    torch.set_num_threads(1)
    rows, catalog = design.inputs(a.root, a.source)
    pilot = design.pilot(rows, catalog)
    info = selection.plan(a.weights, design.settings(name), [1, 6, 7, 8])
    meta = design.provenance(name, info)
    stamp = dict(
        **meta,
        program=digest(Path(__file__)),
        checks=digest(Path(audit.__file__)),
        verification=digest(Path(validation.__file__)),
        launcher=digest(Path(engine.__file__)),
        io=digest(Path(reader.__file__)),
        wrapper=mp.__version__,
        pilot=pilot,
    )
    if digest(a.binary) != meta["engine"]:
        raise ValueError("Unknown binary")
    base = a.dest / name
    book = base / "signature.json"
    if a.stage == "pilot" and not book.exists():
        save(book, stamp)
    if read(book) != stamp:
        raise ValueError("Changed engine or profile")
    if a.stage == "pilot":
        order = pilot
    else:
        if not a.proof:
            raise ValueError("Check pilot outputs before continuing")
        before = read(a.root / "records" / (name + "-pilot.json"), a.proof)
        if before["signature"] != stamp or before["order"] != pilot:
            raise ValueError("Unexpected pilot results")
        order = pilot + [i for i in range(len(rows)) if i not in pilot]
    model = selection.load(a.weights, info)
    cases = {}
    start = time.monotonic()
    for i in order:
        row = rows[i]
        tag = row["tag"]
        results = {}
        for key, names, req, items in design.requests(row, catalog, name):
            folder = base / tag / key
            # Retain the compact mixed case for portable replay.
            keep = tag == "03b"
            results[key] = unit(a, folder, req, names, items, info, model, keep)
        summary = audit.parity(results, name)
        cases[tag] = dict(parts=results, summary=summary)
        if a.stage != "pilot" and i in pilot and cases[tag] != before["cases"][tag]:
            raise ValueError("Pilot records changed")
        print(
            name,
            len(cases),
            tag,
            round(time.monotonic() - start, 2),
            summary["nonadditive"],
            flush=True,
        )
    target = a.root / "records" / (name + "-" + a.stage + ".json")
    if target.exists():
        raise FileExistsError(target)
    print(save(target, dict(signature=stamp, order=order, cases=cases, parent=a.proof)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest", "weights", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=("pilot", "full"))
    p.add_argument("name", choices=(*design.PURE, *design.FULL["60A"], *design.FULL["65A"]))
    p.add_argument("--proof")
    args = p.parse_args()
    branch(args, args.name)
