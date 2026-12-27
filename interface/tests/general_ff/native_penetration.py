"""Export and replay all isolated dimer scans with the pinned, unmodified engine."""

from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from frozen_coulomb import PANEL
from pair_panel import digest, read, write
from penetration_eval import poses
from penetration_forces import check
from spherical import SITES

from native_switches import run_engine
from native_tables import frames as codec

NAMES = ("point", "cloud")


def labels(one):
    for i in [90] if one else range(91):
        for fmt in NAMES:
            for rev in ("forward", "reverse"):
                yield f"pair-{i:02d}/{fmt}/{rev}"


def prepare(root, checkpoint, out, one):
    from native_spherical import PARENT, predict_sites

    from predict import load_model

    panel = read(root / "probes/panel.json", PANEL)
    table = read(root / "analysis/sites.json", SITES)["tables"]["scan"]
    if digest(checkpoint) != PARENT:
        raise ValueError("Wrong frozen weight")
    net, arm = load_model(checkpoint)
    if arm != "b5":
        raise ValueError("Need a physical density model")
    templates = {}
    for name, t in panel["monomers"].items():
        for on in (False, True):
            site = predict_sites(t["smiles"], net, on)
            match = table[name]
            if site["z"] != match["z"] or site["diameter"] != match["diameter"]:
                raise ValueError("Changed atom order or connectivity")
            np.testing.assert_allclose(site["q_e"], match["q"], rtol=0, atol=1e-12)
            if on:
                np.testing.assert_allclose(site["core_e"], match["core"], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(site["exponent_inv_A"], match["grid"])
                if site["q_e"] != templates[name, False]["q_e"]:
                    raise ValueError("Inconsistent point charge")
            templates[name, on] = site
    write_scans(panel, templates, out, one, PARENT, SITES)


def write_scans(panel, templates, out, one, parent, sites):
    from native_spherical import PROFILE, store

    items = []
    for label in labels(one):
        key, kind, direction = label.split("/")
        on = kind == "cloud"
        pair = panel["cases"][int(key[-2:])]
        names = [pair["left"], pair["right"]]
        a, b = names
        xyz = poses(panel["monomers"], pair)
        n = len(templates[a, on]["z"])
        chunks = [[x[:n], x[n:]] for x in xyz]
        if direction == "reverse":
            names.reverse()
            chunks = [c[::-1] for c in chunks]
        start = [
            dict(species=k, smiles=templates[k, on]["smiles"], xyz_A=pos.tolist())
            for k, pos in zip(names, chunks[0], strict=True)
        ]
        req = dict(
            profile=PROFILE,
            electrostatics=dict(permanent_rank=0, polarization=False, penetration=on),
            components=start,
        )
        spec = store(
            req,
            {k: templates[k, on] for k in names},
            out / label,
            frames=chunks[1:],
            parent_hash=parent,
        )
        if spec["frames"] != 18:
            raise ValueError("Wrong scan length")
        items.append(dict(label=label, hash=digest(out / label / "manifest.json")))
    write(
        out / "catalogue.json",
        dict(trial=one, parent=parent, panel=PANEL, sites=sites, cases=items),
    )
    print(len(items), "scripts", flush=True)


def parse(path, log, n, on):
    data = []
    for j in range(18):
        f = path / f"frame.{j}"
        table = codec.single_dump(f, ("id",) + codec.POSITION + codec.FORCE, n, step=0)
        data.append(table[:, 1:])
    frames = np.asarray(data)
    lines = log.splitlines()
    head = "Step PotEng E_coul E_vdwl E_mol KinEng TotEng".split()
    if on:
        head += ["c_parts[4]", "c_parts[5]"]
    rows = [
        list(map(float, lines[k + 1].split()))
        for k, row in enumerate(lines)
        if row.split() == head
    ]
    t = np.array(rows)
    if t.shape != (18, len(head)) or not np.isfinite(t).all() or not np.isfinite(frames).all():
        raise ValueError("Unexpected energy output")
    np.testing.assert_array_equal(t[:, [0, 3, 4, 5]], np.zeros((18, 4)))
    np.testing.assert_allclose(t[:, 1], t[:, 2], rtol=0, atol=1e-10)
    if on:
        np.testing.assert_allclose(t[:, 7], t[:, 1], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(t[:, 8], np.zeros(18))
    return frames, t[:, 1]


def evaluate(task):
    root, panel, case, exe, lib = task
    label = case["label"]
    folder = root / label
    key, kind, direction = label.split("/")
    active = kind == "cloud"
    pair = panel["cases"][int(key[-2:])]
    names = [pair["left"], pair["right"]]
    xyz = poses(panel["monomers"], pair)
    if direction == "reverse":
        xyz = np.roll(xyz, -len(panel["monomers"][names[0]]["z"]), axis=1)
        names.reverse()
    spec = read(folder / "manifest.json", case["hash"])
    files = ["system.in", "system.data"]
    if active:
        files += ["system.key", "system.prm"]
    if sorted(files) != spec["engine_files"] or spec["penetration"] != active:
        raise ValueError("Unexpected static dependency")
    if set(spec["files"]) != set(files + ["sites.json", "request.json"]):
        raise ValueError("Unexpected file set")
    for f, h in spec["files"].items():
        if digest(folder / f) != h:
            raise ValueError("Changed file")
    t = read(folder / "sites.json")
    if any(t[k]["smiles"] != panel["monomers"][k]["smiles"] for k in names):
        raise ValueError("Wrong species")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        log = run_engine(folder, path, files, exe, lib)
        results, pe = parse(path, log, xyz.shape[1], active)
    np.testing.assert_allclose(results[:, :, :3], xyz, rtol=0, atol=1e-12)
    force = results[:, :, 3:]
    metrics = check(xyz, t[names[0]], t[names[1]], active, pe, force)
    if direction == "reverse":
        force = np.roll(force, -len(t[names[0]]["z"]), axis=1)
    return label, dict(errors=metrics, energy=pe.tolist(), force=force.tolist())


def replay(src, engine, lib, dest, one, workers, *, sites=SITES):
    catalogue = read(src / "catalogue.json")
    if (
        catalogue["panel"] != PANEL
        or catalogue["sites"] != sites
        or catalogue["trial"] != one
        or [v["label"] for v in catalogue["cases"]] != list(labels(one))
    ):
        raise ValueError("Inconsistent replay catalogue")
    panel = read(src.parent / "probes/panel.json", PANEL)
    jobs = [(src, panel, case, engine, lib) for case in catalogue["cases"]]
    record = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, v in pool.map(evaluate, jobs):
            record[k] = v
            if one or len(record) % 20 == 0:
                print(len(record), k, v["errors"], flush=True)
    maxima = {
        k: max(v["errors"][k] for v in record.values())
        for k in next(iter(record.values()))["errors"]
    }
    for key, limit in [("energy", 1e-5), ("force", 1e-4)]:
        worst = 0.0
        for name, v in record.items():
            if name.endswith("/forward"):
                gap = np.max(
                    abs(np.array(v[key]) - record[name.replace("/forward", "/reverse")][key])
                )
                worst = max(worst, float(gap))
        if not worst < limit:
            raise ValueError(("Inconsistent orientation", key, worst))
        maxima[key + "_order"] = worst
    write(
        dest,
        dict(
            engine=digest(engine),
            catalogue=digest(src / "catalogue.json"),
            decks=len(record),
            calls=len(record) * 18,
            maxima=maxima,
            records=record,
        ),
    )
    print(len(record), maxima, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    create = sub.add_parser("export")
    run = sub.add_parser("replay")
    for item, order in (
        (create, ("root", "checkpoint", "out")),
        (run, ("src", "engine", "dest")),
    ):
        for tag in order:
            item.add_argument(tag, type=Path)
        item.add_argument("--trial", action="store_true")
    run.add_argument("--library-path", default="")
    run.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "export":
        prepare(args.root, args.checkpoint, args.out, args.trial)
    else:
        replay(args.src, args.engine, args.library_path, args.dest, args.trial, args.workers)
