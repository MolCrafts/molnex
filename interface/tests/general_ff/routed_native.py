"""Build reproducible graph-only native fixtures from a full and two partial networks."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from bulk_input import COPIES, COUNT, atoms
from native_tables.frames import patch
from packed import sha
from parameterize import build
from routed.message import ARMS
from routed.shards import materialize, split
from specialize import requested_elements
from train import read_json, save_json

NATIVE = ("system.in", "system.in.init", "system.in.settings", "system.data")
OPTIONS = dict(permanent_rank=0, penetration=False, polarization=False)


def stage(parent, root):
    mixture = parent / "examples/b5x/mixture"
    for family, path, config in (
        ("examples", mixture, "direct-catalogue.json"),
        ("bulk", parent / "bulk", "templates.json"),
    ):
        dest = root / family
        (dest / "original").mkdir(parents=True, exist_ok=True)
        for name in NATIVE:
            source = path / "original" / name
            target = dest / "original" / name
            if not target.exists():
                shutil.copyfile(source, target)
            if sha(source) != sha(target):
                raise ValueError("Reference system mismatch")
        req = dict(
            read_json(path / config),
            mode="direct",
            interactions=["electrostatics"],
            electrostatics=OPTIONS,
        )
        if sorted(requested_elements(req)) != [1, 6, 7, 8]:
            raise ValueError("Unexpected mixture")
        request = dest / "templates.json"
        if request.exists():
            if read_json(request) != req:
                raise ValueError("Staged request changed")
        else:
            save_json(req, request)
    for name in ("direct.json", "direct-catalogue.json"):
        to = root / "examples" / name
        if not to.exists():
            shutil.copyfile(mixture / name, to)
        if sha(mixture / name) != sha(to):
            raise ValueError("Benchmark request mismatch")


def verify_table(original, folder, n):
    before = (original / "system.data").read_text()
    after = (folder / "system.data").read_text()
    old = atoms(before, n)
    new = atoms(after, n)
    np.testing.assert_array_equal(np.delete(new, 3, axis=1), np.delete(old, 3, axis=1))
    table = np.loadtxt(folder / "charges.tsv", skiprows=1)
    np.testing.assert_array_equal(table, np.column_stack([old[:, 0], old[:, 3], new[:, 3]]))

    # Also protect types, box, comments, connectivity and all remaining tokens.
    by_id = {int(row[0]): float(row[3]) for row in new}
    if (
        patch((original / "system.data").read_bytes(), by_id)
        != (folder / "system.data").read_bytes()
    ):
        raise ValueError("Change outside fixed charges")
    for name in NATIVE[:-1]:
        if sha(folder / name) != sha(original / name):
            raise ValueError("Unexpected script change")
    q = new[:, 3]
    by_molecule = np.bincount(new[:, 1].astype(int), weights=q)[1:]
    expected = np.tile([0, 0, 1, -1, 0], n // 39)
    np.testing.assert_allclose(by_molecule, expected, rtol=0, atol=1e-10)
    if not np.isfinite(q).all() or abs(q.sum()) > 1e-9:
        raise ValueError("Non-finite or charged box")
    return q


def export(source, model, dest, n, arm):
    manifest = build(source / "original", source / "templates.json", model, dest)
    if (
        manifest["arm"] != arm
        or manifest["mode"] != "direct"
        or manifest["charge_target"] != "effective"
        or manifest["offline_multipoles"]
        or manifest["interactions"] != ["electrostatics"]
        or manifest["electrostatics"] != OPTIONS
        or manifest["inferences"] != 4
        or manifest["molecules"] != 5 * (n // 39)
    ):
        raise ValueError("Wrong static charge profile")
    q = verify_table(source / "original", dest, n)
    return q, manifest


def prepare(root, arm):
    model = root / "runs" / arm / "model.pt"
    parts = root / "shards" / arm
    if not parts.exists():
        split(model, parts)
    marker = read_json(parts / "manifest.json")
    if marker["source"] != sha(model) or marker["arm"] != arm:
        raise ValueError("Stale weight shards")
    selected = root / "specialized" / arm
    elements = requested_elements(read_json(root / "examples/templates.json"))
    if not selected.exists():
        materialize(parts, elements, selected)
    if read_json(selected / "complete.json")["subset"]["source"] != sha(model):
        raise ValueError("Stale selected model")
    return model, parts, selected / "model.pt"


def generate(root, arm):
    src = root / "examples"
    model, parts, saved = prepare(root, arm)
    baseline, _ = export(src, model, src / arm / "full", 39, arm)
    ref, report = export(src, parts, src / arm / "shards", 39, arm)
    compact, _ = export(src, saved, src / arm / "saved", 39, arm)
    subset = report["subnetwork"]
    used = set(subset["used"])
    if used != {"shared.pt", "z1.pt", "z6.pt", "z7.pt", "z8.pt"}:
        raise ValueError("Unexpected file access")
    with tempfile.TemporaryDirectory() as tmp:
        partial = Path(tmp) / "hcno"
        partial.mkdir()
        for name in used | {"manifest.json", "manifest.sha256"}:
            shutil.copyfile(parts / name, partial / name)
        missing, _ = export(src, partial, Path(tmp) / "out", 39, arm)
    bulk = root / "bulk"
    repeated, meta = export(bulk, parts, bulk / arm, COUNT, arm)
    if meta["subnetwork"] != subset:
        raise ValueError("Different active parameters")
    checks = {}
    for key, q in (
        ("shards", ref),
        ("saved", compact),
        ("files_absent", missing),
        ("bulk", repeated),
    ):
        err = float(abs(q.reshape(-1, 39) - baseline).max())
        if err > 1e-10:
            raise ValueError("Partial load or reuse failure")
        checks[key] = err
    result = dict(
        weights=sha(model),
        subset=subset,
        only_charge_changed=True,
        max_error=checks,
        copies=COPIES,
        unique=4,
        instances=meta["molecules"],
        atoms=COUNT,
        bulk_charge=float(repeated.sum()),
        bulk_input=meta["inputs"]["source"],
        bulk_table=meta["files"]["system.data"],
        compact_bytes=saved.stat().st_size,
    )
    save_json(result, root / "analysis" / ("native-" + arm + ".json"))
    print(arm, subset["retained"], checks, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--stage", type=Path, help="Parent experiment with the original decks")
    cli.add_argument("--arm", choices=ARMS, action="append")
    cli.add_argument("--weights-only", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.stage:
        stage(args.stage, args.root)
    for name in args.arm or []:
        if args.weights_only:
            prepare(args.root, name)
        else:
            generate(args.root, name)
