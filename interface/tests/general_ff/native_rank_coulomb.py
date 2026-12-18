"""Feed frozen site tables to the MolPy LAMMPS launcher and validate native rigid energies."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

import native_angle_release as release
import native_rerun
from cluster_transfer import data
from fixed_fit.contract import require
from medium_contacts import panel
from native_rank.validation import LIMITS
from native_scans import table
from native_sections import tables
from native_tables import inference
from nonbonded.identity import digest, read, save
from rank_cluster import export as cluster
from rank_cluster import validation
from rank_coulomb import control, export, selection
from train import load_weights


def spread(source, destination):
    """Split exact curve sections before LAMMPS reads the rerun deck."""
    receipt = tables.compile_deck(source, destination)
    info = read(source / "inference.json")
    deck = read(source / "deck.json", info["deck"])
    require(
        receipt["parent"] == info["deck"] and receipt["original"] == deck["files"],
        "Wrong deck for acceleration",
    )
    for k in ("input", "request", "sites", "parameters"):
        name = k + ".json"
        shutil.copyfile(source / name, destination / name)
        stamp = deck[k] if k == "parameters" else info[k]
        require(digest(destination / name) == stamp, "Changed parameters")
    shutil.copyfile(source / "sites.tsv", destination / "sites.tsv")
    deck["files"] = receipt["files"]
    deck["sections"] = digest(destination / "sections.json")
    info.update(
        original=digest(source / "inference.json"), deck=save(destination / "deck.json", deck)
    )
    save(destination / "inference.json", info)
    return receipt["commands"]


def measure(folder, binary, row, info, loaded, *, direct=False):
    folder.mkdir(parents=True)
    xyz = row["x"]
    rank = info["settings"]["permanent_rank"]
    inputs = data.request(row, "s60r2")
    req = {k: inputs[k] for k in ("molecules", "profile", "steps")}
    req.update(permanent_rank=rank)
    first = folder / "first"
    source = first if direct else folder / "serial"
    meta = export.render(source, req, info, loaded)
    require(
        meta["graphs"] == len(set(row["molecules"]))
        and meta["graph_calls_per_step"] == 0
        and meta["settings"] == selection.settings(rank)
        and meta["static_readout"] == info["static_readout"],
        "Wrong static graph selection",
    )
    commands = None if direct else spread(source, first)
    scan = folder / "scan"
    sha = table.prepare(first, scan, xyz)
    plan = read(scan / "scan.json", sha)
    text, out = release.engine_case(binary, scan, folder / "engine", plan["files"], len(xyz))
    params, x, f, t, en = native_rerun.reload(folder, plan, text)
    require(
        params["settings"] == info["settings"]
        and params["interaction"] == cluster.reference_zero(params)
        and params["short_range_release"] is None
        and params["static_readout"] == info["static_readout"]
        and plan["network_calls_per_frame"] == 0
        and len(en) == 3,
        "Wrong rigid zero or extra terms",
    )
    np.testing.assert_allclose(x, xyz, rtol=0.0, atol=1.0e-10)
    maxima = {k: 0.0 for k in LIMITS}
    checks = []
    for j in range(len(x)):
        r = validation.compare(params, x[j : j + 1], f[j : j + 1], t[j : j + 1], 0)
        checks.append(r)
        for k in maxima:
            maxima[k] = max(maxima[k], r["maximum"][k])
    e = control.energy(*params["molecules"].values(), xyz)
    diff = float(abs(e - en).max())
    require(
        diff < 1.0e-5 and all(np.isfinite(v).all() for v in (x, f, t, en)),
        "Incorrect native electrostatics",
    )
    path = folder / "observed.npz"
    np.savez_compressed(path, energy=en, thermo=t, force=f, x=x)
    return dict(
        number=row["number"],
        pair=row["pair"],
        key=row["key"],
        arm=info["arm"],
        rank=rank,
        native=en.tolist(),
        independent=e.tolist(),
        deviation=diff,
        maximum=maxima,
        out=out,
        observation=digest(path),
        scan=sha,
        commands=commands,
        source=digest(source / "inference.json"),
        validation=save(folder / "checked.json", checks),
    )


def baseline(root, rank, elements):
    info = selection.base.plan(root, selection.settings(rank), elements)
    book = read(root / "b8m/manifest.json", selection.base.R1)
    item = book["files"]["effective.pt"]
    info["files"]["b8m/effective.pt"] = item["sha256"]
    info["files"]["31B/projection.npz"] = selection.PROJECTION
    info["retained_r1_parameters"] += item["parameters"]
    info["retained_r1_tensor_files_bytes"] += item["bytes"]
    info.update(static_readout=None, arm=f"initial_r{rank}", spec=selection.SPEC)
    fragments = {
        p.name: load_weights(p, "cpu")
        for p, name, _ in inference.checked_files(root, info)
        if name.endswith(".pt")
    }
    model = selection.models(root, elements, rank, fragments)
    with np.load(root / "31B/projection.npz", allow_pickle=False) as f:
        transform = dict(f)
    return info, (model, np.zeros((256, 2)), transform, rank)


def probe(root, contacts, weights, binary, work):
    torch.set_num_threads(1)
    require(
        digest(binary) == data.ENGINE and digest(root / "evidence/training.md") == selection.SPEC,
        "Different engine or spec",
    )
    doc = panel.inputs(contacts)
    rows = panel.selected(doc, "dev", 320)
    i, d = max(rows, key=lambda t: t[1]["basis"])
    row = panel.pair_data(doc, i, [k for k, _ in rows].index(i))
    elements = sorted({z for k in ("left", "right") for z in doc["monomers"][d[k]]["z"]})
    records = {}
    for rank in range(3):
        meta, loaded = baseline(weights, rank, elements)
        for fast in (True, False):
            mode = "fast" if fast else "direct"
            path = work / f"{rank}-{mode}"
            result = measure(path, binary, row, meta, loaded, direct=not fast)
            records[path.name] = result
            print(path.name, result["deviation"], result["maximum"], result["commands"], flush=True)
        left, right = (records[f"{rank}-{key}"] for key in ("fast", "direct"))
        require(
            left["out"]["dump"] == right["out"]["dump"] and left["native"] == right["native"],
            "Different outputs for identical tables",
        )
    print(
        save(
            root / "records/probe.json",
            dict(
                engine=data.ENGINE,
                program=digest(Path(__file__)),
                panels=records,
                source=panel.DESIGN,
                code=digest(Path(export.__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "weights", "binary", "work"):
        p.add_argument(k, type=Path)
    probe(**vars(p.parse_args()))
