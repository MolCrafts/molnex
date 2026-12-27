"""Lock every surface and switch prediction on a historical or new paired side."""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from charge_projection import bridge
from compact_response import export, readout, subset
from compression import measure
from deformation import response
from deformation_check import supplement
from field_response.common import require
from nonbonded.identity import digest, read, save
from permanent_export import coordinates, topology
from reference import ELEMENTS
from surface_profiles import profiles as p

SPEC = "d575f0e04a330b56ca104a62a46bf67a2456e1df1034a9f0f45550a41f3eb4e5"
HISTORICAL = "d1ff5028fd9f7caa3306052025b731d438d8d14bb1ffe8294b16c21702e7cf8c"
SMALL = "67a614a1855bd2b654a0216246cb1ae4d822747045b6bd5239ae63c445f87e1b"


def histories(old, student):
    items, poses = measure.study(old)
    rows = [dict(r, bonds=r["graph"]["pairs"]) for r in items]
    tables = {}
    for k, study, stamp, sub in (
        ("full", old, HISTORICAL, "measured"),
        ("prior", student, SMALL, "review"),
    ):
        h = read(study / "records" / (sub + ".json"), stamp)["results"][k]
        path = study / "records" / ("tables-" + k + ".npy")
        require(digest(path) == h["tables"], "Changed control table")
        values = np.load(path, allow_pickle=False)
        # Study 126 appended a disjoint calibration-check panel after the PBE0 rows.
        count = sum(len(r["z"]) for r in items)
        tail = sum(len(g["z"]) for g in measure.act.graphs(old, False)) if k == "full" else 0
        require(values.shape == (count + tail, 17), "Unexpected panel extension")
        tables["r1" if k == "full" else k] = values[:count]
    with np.load(old / "records/panel.npz", allow_pickle=False) as f:
        grids = {k: f[k][:, :3] for k in p.RADII}

    def data(i):
        frames = [poses[j] for j in rows[i]["poses"]]
        x = np.asarray([r["x"] for r in frames])
        points = [{k: grids[k][slice(*r[k])] for k in p.RADII} for r in frames]
        return x, points

    return rows, tables, data


def challenge(root):
    panel = supplement.load(root)

    def data(i):
        rows = panel.records[2 * i : 2 * i + 2]
        x = np.array([r["x"] for r in rows])
        points = [{k: panel.points[r["uid"] + "_base_" + k] for k in p.RADII} for r in rows]
        return x, points

    return panel.cases, {k: panel.static[k] for k in ("r1", "prior")}, data


def subnetworks(a):
    result = {}
    with tempfile.TemporaryDirectory() as folder:
        for v in ("shared", "physical"):
            for rank in (0, 1, 2):
                if not rank and v == "shared":
                    continue
                mode = "all" if rank else "off"
                net, c = subset.select(a.student, a.compact, ELEMENTS, rank, v, mode)
                path = Path(folder) / f"{v}-{rank}.pt"
                stamp = subset.write(path, net, c, mode)
                result[v, rank] = subset.load(path, stamp)
    return result


def topology_for(r, rank):
    top = topology.decode(
        dict(
            templates={"probe": r["smiles"]},
            nh2=False,
            permanent_rank=rank,
            polarization=False,
            penetration=False,
            short_range="off",
        )
    )
    export.supported(top)
    return top


def supported(r, x):
    if r["net"]:
        return "charged"
    try:
        t = topology_for(r, 2)
        item = next(iter(t.templates.values()))
        for v in x:
            rows = [
                [j, int(z), *s.tolist()] for j, (z, s) in enumerate(zip(r["z"], v, strict=True), 1)
            ]
            coordinates.molecule(item, rows, "probe")
    except ValueError as exc:
        if "neutral closed-shell" in str(exc):
            return "formal_or_isotope"
        if "axis extension" in str(exc):
            return "axis"
        return "geometry"
    return "eligible"


def check_subnets(r, x, cases, tables, extra):
    peak = 0.0
    for (key, rank), args in cases.items():
        book = export.generate(topology_for(r, rank), *args)
        h, row = next(iter(book["permanent"].items()))
        cols = 1 + (0, 2, 5)[rank]
        data = np.column_stack([row["q"]] + ([row["coeff"]] if rank else []))
        peak = max(peak, float(abs(data - tables["prior"][:, 1 : 1 + cols]).max()))
        if rank:
            terms = export.validate(topology_for(r, rank), book)
            real = response.corrections(terms[h], x)
            peak = max(peak, float(abs(real - extra[key]).max()))
    require(peak < 1e-9, "Different compact export")
    return peak


@torch.inference_mode()
def run(a):
    require(digest(a.root / "evidence/spec.md") == SPEC, "Changed experiment")
    current = a.side == "new"
    rows, tables, data = challenge(a.panel) if current else histories(a.history, a.student)
    models = bridge.load(a)
    models[2]["physical"] = readout.restore(a.compact)["physical"]
    subs = subnetworks(a)
    buckets = Counter()
    dips = []
    grids = {k: [] for k in p.RADII}
    cases = []
    peaks = np.zeros(3)
    start = 0
    audits = 0
    before = perf_counter()
    for i, states in bridge.sections(models, rows):
        r = rows[i]
        x, points = data(i)
        status = supported(r, x)
        buckets[status] += 1
        n = len(r["z"])
        sl = slice(start, start + n)
        sub = {k: v[sl] for k, v in tables.items()}
        g = states["shared"]
        states["physical"] = replace(g, state=g.state[:, :262])
        gap = max(
            float(abs(states[k].state[:, :6] - sub[z][:, 1:7]).max())
            for k, z in (("r1", "r1"), ("shared", "prior"))
        )
        require(gap < 1.0e-9, "Static state mismatch")
        peaks[0] = max(peaks[0], gap)
        extra = {k: p.geometry(x, states[k], models[2][k]) for k in ("r1", "shared", "physical")}
        audit = status == "eligible" and audits < 12
        if audit:
            peaks[1] = max(peaks[1], check_subnets(r, x, subs, sub, extra))
            audits += 1
        cases.append(
            dict(
                index=i,
                net=r["net"],
                group=r["group"],
                status=status,
                first=len(dips),
                frames=len(x),
            )
        )
        for j, coords in enumerate(x):
            m = p.moments(coords, g.axes, sub, {k: v[j] for k, v in extra.items()})
            dips.append(p.dipole(coords, m))
            for radius in p.RADII:
                grid = points[j][radius]
                grids[radius].append(p.potential(coords, grid, m))
                if audit or i % 80 == 0:
                    peaks[2] = max(peaks[2], p.crosscheck(coords, grid, g.z, m))
        start += n
        if i % 128 == 0:
            print(i, len(dips), peaks, dict(buckets), round(perf_counter() - before, 1), flush=True)
    require(
        start == len(tables["r1"]) == len(tables["prior"])
        and audits >= 1
        and len(dips) == (306 if current else 1440)
        and np.isfinite(dips).all(),
        "Incomplete profiles",
    )
    arrays = {"moments_D": np.stack(dips)}
    for radius, parts in grids.items():
        arrays[radius] = np.concatenate(parts)
        arrays["index" + radius] = np.cumsum([0, *map(len, parts)])
    path = a.root / "records" / (a.side + ".npz")
    require(not path.exists(), "Forecast already locked")
    np.savez(path, **arrays)
    print(
        save(
            path.with_suffix(".json"),
            dict(
                program=digest(__file__),
                profiles=digest(p.__file__),
                spec=SPEC,
                side=a.side,
                source=supplement.PARENT if current else measure.PANEL,
                methods=p.METHODS,
                arrays=digest(path),
                cases=cases,
                operators=digest(bridge.__file__),
                counts=buckets,
                peak=peaks.tolist(),
                audits=audits,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "dev", "student", "compact", "history", "panel"):
        parser.add_argument(k, type=Path)
    parser.add_argument("side", choices=("new", "historical"))
    run(parser.parse_args())
