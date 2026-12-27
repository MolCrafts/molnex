"""Prepare a rank-two physical channel while pinning the rest of the 30A experiment."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from nonbonded.identity import digest, save
from rank_fit import data, terms
from rigid_force import radial

FIELDS = ("cp", "pol", "cp_force", "pol_force")


def maximum(x):
    return float(np.max(abs(x)))


def evaluate(row, tables):
    live, g, x, left, right = row
    a, b = tables[left["smiles"]], tables[right["smiles"]]
    entries = []
    pivot, residual = 1.0e6, 0.0
    for i in range(0, len(x), 128):
        result, quality = terms.fixed(a, b, x[i : i + 128], force=live)
        pivot = min(pivot, quality["minimum_eigenvalue"])
        residual = max(residual, quality["residual"])
        entries.append(result)
    out = {k: np.concatenate([part[k] for part in entries]) for k in entries[0]}
    return out, pivot, residual


def checks_and_update(d, sl, contact, j, row, buf):
    live, g, x, a, b = row
    if not (
        g["split"] in ("fit", "dev")
        and np.all(d["dev"][sl] == (g["split"] == "dev"))
        and np.all(d["pair"][sl] == j)
        and np.all(d["domain"][sl] == live)
        and np.all(d["n"][sl] == len(a["z"]) * len(b["z"]))
        and np.all(d["atoms"][sl] == x.shape[1])
    ):
        raise ValueError(("Invalid frame order", j))
    v, r = radial.displacement(x, len(a["z"]))
    errors = {
        "distance": maximum(r.ravel() - d["r"][contact : contact + r.size]),
        "pol": maximum(buf["original"] - d["pol"][sl]),
    }
    if live:
        cp, cf = radial.charge(a, b, v, r)
        errors.update(
            cp=maximum(cp - d["cp"][sl]),
            cp_force=maximum(cf - d["cp_force"][sl]),
            pol_force=maximum(buf["original_force"] - d["pol_force"][sl]),
        )
        d["cp_force"][sl] += buf["delta_force"]
        d["pol_force"][sl] = buf["polar_force"]
    d["cp"][sl] += buf["delta"]
    d["pol"][sl] = buf["polar"]
    if (
        not np.isfinite(list(errors.values())).all()
        or max(errors.values()) > 1.0e-8
        or errors["distance"] > 1.0e-12
    ):
        raise ValueError((j, errors))
    return errors, r.size


def build(root, des, base, previous, weights, *, probe=False):
    data.verify(root)
    torch.set_num_threads(1)
    start = time.perf_counter()
    rows, meta, d = data.incoming(des, base, previous)
    tables, header = data.moments(weights, rows)
    first = contact = 0
    peaks = {}
    residual = 0.0
    pivot = 1.0e6
    fd = {}
    test = {0, 2243, 2244, len(rows) - 1}
    test.update(j for j, item in enumerate(rows) if j % 251 == 0)
    test.update(
        [j for j, item in enumerate(rows) if item[1]["split"] == "dev" and item[0]][k]
        for k in data.pilot(data.development(base))
    )
    print("preflight", header["graphs"], len(test), flush=True)
    for j, row in enumerate(rows):
        live, g, x, left, right = row
        sl = slice(first, first + len(x))
        first += len(x)
        if probe and j not in test:
            contact += len(x) * len(left["z"]) * len(right["z"])
            continue
        buf, lo, res = evaluate(row, tables)
        if j in test:
            fd[j] = terms.check(tables[left["smiles"]], tables[right["smiles"]], x)
        pivot = min(pivot, lo)
        residual = max(residual, res)
        errors, n = checks_and_update(d, sl, contact, j, row, buf)
        contact += n
        for k, v in errors.items():
            peaks[k] = max(v, peaks.get(k, 0.0))
        if (j + 1) % 256 == 0 or probe or j == 0:
            print(
                j + 1,
                first,
                round(time.perf_counter() - start, 2),
                peaks,
                pivot,
                residual,
                flush=True,
            )
    if first != 226882 or contact != 15954730 or not all(np.isfinite(d[k]).all() for k in FIELDS):
        raise ValueError("Coverage error")
    report = dict(
        **header,
        pivot=pivot,
        residual=residual,
        fd=fd,
        peaks=peaks,
        sources={p.stem: digest(p) for p in (Path(t.__file__) for t in (data, terms, radial))},
        source=digest(Path(__file__)),
        protocol=data.PROTOCOL,
        parent=data.PARENT,
    )
    if probe:
        print(save(root / "evidence/probe.json", report))
        return
    dst = root / "cache/fitting.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or (root / "evidence/task.json").exists():
        raise ValueError("Cache already present")
    np.savez(dst, **d)
    manifest = dict(
        meta,
        protocol=data.PROTOCOL,
        experiment=data.SCHEMA,
        source=digest(Path(__file__)),
        previous=data.PARENT,
        arrays=digest(dst),
        rank=2,
        audit=report,
    )
    print("sealed", peaks, pivot, residual, save(dst.with_suffix(".json"), manifest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "des", "base", "previous", "weights"):
        p.add_argument(name, type=Path)
    p.add_argument("--probe", action="store_true")
    build(**vars(p.parse_args()))
