"""Validate paired precomputed tables via MolPy and stock LAMMPS rerun (zero MD steps)."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import molpy as mp
import numpy as np
import torch

import native_angle_release
import native_rerun
import paired_replay
from cluster_transfer import data
from coupled_fit import deck, fields, profiles
from fixed_fit.contract import require
from medium_contacts import panel
from medium_fit import kernel, reference
from native_rank.validation import LIMITS, bodies, peak
from nonbonded.identity import digest, read, save
from rank_cluster import validation


def roster(a):
    require(
        digest(a.binary) == data.ENGINE
        and digest(a.root / "evidence/training.md") == fields.SPEC
        and (
            (a.split == "dev" and a.fitted is None)
            or (a.split == "confirm" and a.mode == "joint" and a.fitted is not None)
        ),
        "Unknown engine, protocol, split or weights",
    )
    doc, pairs, ids = reference.roster(a.large, a.contacts, a.split)
    rows = [panel.pair_data(doc, i, num) for num, (i, _) in enumerate(pairs)]
    labels = doc["monomers"]
    pilot = set()
    for k in ("P", "S", "halogen", "light"):
        for face in (True, False):
            group = [r for r in rows if r["category"] == k and r["face"] == face]
            for f in ("diameter", "basis"):
                pilot.add(max(group, key=lambda r: r[f])["number"])
    universe = {z for k in ids for z in labels[k]["z"]}

    def atoms(row):
        return {z for k in ("left", "right") for z in labels[row[k]]["z"]}

    for z in sorted(universe):
        if not any(z in atoms(rows[i]) for i in pilot):
            pilot.add(next(i for i, r in enumerate(rows) if z in atoms(r)))
    if a.split == "dev":
        rows = [rows[i] for i in sorted(pilot)]
    elements = sorted({z for r in rows for z in atoms(r)})
    require(
        elements == [1, 6, 7, 8, 9, 15, 16, 17]
        and len(rows) == (len(pilot) if a.split == "dev" else 384),
        "Insufficient elements or number of cases",
    )
    return rows, pilot, elements


def measure(a, path, row, gen, mode):
    plan = deck.prepare(path, row, gen, mode)
    sections = None
    if a.mode == "joint":
        text, receipt, sections = paired_replay.engine(
            a.binary, path / "scan", path / "engine", plan
        )
    else:
        text, receipt = native_angle_release.engine_case(
            a.binary, path / "scan", path / "engine", plan["files"], 3
        )
    params, x, f, t, en = native_rerun.reload(path, plan, text)
    require(
        params["interaction"] == deck.cluster.reference_zero(params)
        and params["paired"] == gen.info,
        "Wrong rigid reference or readouts",
    )
    np.testing.assert_allclose(x, row["x"], atol=1e-10, rtol=0.0)
    checks = [
        validation.compare(params, x[i : i + 1], f[i : i + 1], t[i : i + 1], 0) for i in range(3)
    ]
    errors = {k: max(z["maximum"][k] for z in checks) for k in LIMITS}
    net, _ = bodies(params, x, f)
    force = (net[:, 1] - net[:, 0]) * 0.5
    return dict(
        energy=en.tolist(),
        force=force.tolist(),
        maximum=errors,
        scan=digest(path / "scan/scan.json"),
        first=plan["source"],
        engine=receipt,
        sections=sections,
        mode=mode,
        pair=row["pair"],
        number=row["number"],
    )


def check(path, row, gen, mode, ref):
    item = read(path / "result.json")
    info = read(path / "first/inference.json", item["first"])
    layout = read(path / "first/deck.json", info["deck"])
    params = read(path / "first/parameters.json", layout["parameters"])
    plan = read(path / "scan/scan.json", item["scan"])
    require(
        item["mode"] == info["mode"] == mode
        and item["pair"] == info["pair"] == row["pair"]
        and item["number"] == row["number"]
        and info["paired"] == params["paired"] == gen.info
        and info["settings"]
        == params["settings"]
        == dict(
            permanent_rank=2, penetration=True, polarization=mode == "mutual", short_range=gen.model
        )
        and not info["graph_calls_per_step"]
        and plan["frames"] == 3
        and not layout["network_calls_per_step"]
        and not plan["network_calls_per_frame"]
        and layout["files"] == plan["files"]
        and plan["source"] == item["first"]
        and plan["interaction"] == params["interaction"]
        and layout["steps"] == 0
        and item["engine"]
        == dict(log=digest(path / "engine/log.lammps"), dump=digest(path / "engine/frames.dump"))
        and all(0 <= item["maximum"][k] <= v for k, v in LIMITS.items()),
        "Invalid scan result",
    )
    accelerated = gen.info["static"]["branch"] == fields.BRANCH
    require(accelerated == bool(item.get("sections")), "Unexpected table layout")
    if accelerated:
        paired_replay.verify(path / "engine", plan, item["sections"])
    for folder in ("scan",) if accelerated else ("engine", "scan"):
        for name, h in plan["files"].items():
            f = path / folder / name
            if name != "system.table" or f.exists():
                require(digest(f) == h, "Changed LAMMPS deck")
    raw = np.asarray(item["energy"])
    force = np.asarray(item["force"])
    e = peak(raw - ref[mode])
    f = peak(force - ref["f_" + mode])
    require(
        raw.shape == (3,) and force.shape == (3, 3) and e < 1e-5 and f < 1e-4,
        ("Scalar and engine mismatch", row["number"], mode, e, f),
    )
    return raw, force, dict(**item["maximum"], interaction=e, body_force=f)


def run(a):
    torch.set_num_threads(1)
    start = perf_counter()
    rows, pilot, elements = roster(a)
    generator = profiles.Generator(a, elements)
    sign = dict(
        engine=data.ENGINE,
        molpy=mp.__version__,
        sections=digest(Path(paired_replay.__file__)) if a.mode == "joint" else None,
        profile=generator.info,
        mode=a.mode,
        split=a.split,
        program=digest(Path(__file__)),
        render=digest(Path(deck.__file__)),
        spec=fields.SPEC,
        panel=panel.DESIGN,
        reference=digest(Path(reference.__file__)),
        numbers=[r["number"] for r in rows],
    )
    a.work.mkdir(parents=True, exist_ok=True)
    if (a.work / "signature.json").exists():
        require(read(a.work / "signature.json") == sign, "Changed source during replay")
    else:
        save(a.work / "signature.json", sign)
    scalar = {s: generator.scalar(s) for s in sorted({s for r in rows for s in r["molecules"]})}
    require(len(scalar) == len(generator.cache), "Extra graph pass")
    errors = {}
    results = {}
    heads = {k: [] for mode in kernel.MODES for k in (mode, "f_" + mode)}
    for j, row in enumerate(rows):
        left, right = [scalar[s] for s in row["molecules"]]
        ref, _ = reference.pair(left, right, row["x"])
        for mode in kernel.MODES:
            name = f"{mode}-{row['number']:04d}"
            p = a.work / name
            if not (p / "result.json").exists():
                item = measure(a, p, row, generator, mode)
                save(p / "result.json", item)
            en, f, bounds = check(p, row, generator, mode, ref)
            results[name] = digest(p / "result.json")
            for k, v in bounds.items():
                errors[k] = max(errors.get(k, 0.0), v)
            heads[mode].append(en)
            heads["f_" + mode].append(f)
            if row["number"] not in pilot:
                for sub in ("engine", "scan"):
                    (p / sub / "system.table").unlink(missing_ok=True)
        if (j + 1) % 16 == 0 or j == 0:
            print(a.split, j + 1, round(perf_counter() - start, 2), errors["force"], flush=True)
    require(
        len(generator.cache) == len(scalar) and len(results) == len(rows) * 2,
        "Extra inference or missing cases",
    )
    out = a.root / "records" / f"native-{a.split}-{a.mode}.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, **{k: np.concatenate(v) for k, v in heads.items()})
    print(errors)
    print(
        save(
            out.with_suffix(".json"),
            dict(
                signature=sign,
                results=results,
                graphs=len(scalar),
                network_calls_per_step=0,
                errors=errors,
                arrays=digest(out),
                frames=6 * len(rows),
                pairs=[r["pair"] for r in rows],
                keys=[r["key"] for r in rows],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "large", "contacts", "static", "weights", "binary", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("mode", choices=("original", "diagnostic", "joint"))
    p.add_argument("split", choices=("dev", "confirm"))
    p.add_argument("--release")
    p.add_argument("--fitted")
    run(p.parse_args())
