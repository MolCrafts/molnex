"""Construct the larger training split with the same physical convention and probe recipe."""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing
import os
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
import torch

import scaffold_registry as registry
from axes import frames
from chemistry import features, group_key, mapped_mol, numbers
from density_cache import density_probes
from mbis import MbisRecord
from packed import NATIVE_CACHE, class_sizes, offsets, sha, stored_degrees
from reference import VERSION
from train import PANEL, read_json, save_json, training_inputs

CENSUS = "5846865ddf22983fbc204042a28765eac7a1a016e63f6b75d1af2e6eea673943"
NATIVE_CENSUS = "4e5cf1b4ef6a7910ac3919912a6c30dff447598500bc60245f24dbe25da0a02b"
FILES = (
    "scaffold_registry.py",
    "surface_directions.json",
    "chemistry.py",
    "mbis.py",
    "packed.py",
    "shard_census.py",
    "extend_density.py",
    "axes.py",
    "reference.py",
    "density_cache.py",
)


def convert(row, f):
    uid, smiles, group, net, n, e = row
    mol = mapped_mol(smiles)
    native = group_key(mol)
    if native != group or registry.partition(native, set(), set()) != "train":
        raise ValueError("Unregistered or ambiguous training scaffold")
    if (n, e) != (mol.n_atoms, mol.n_bonds):
        raise ValueError("Unexpected topology")
    g = features(mol)
    if int(g["formal"].sum()) != net:
        raise ValueError("Wrong formal charge")
    record = MbisRecord(f[uid], smiles, numbers(mol), net)
    return dict(
        **g,
        **record.labels(),
        probes=density_probes(record.z.tolist(), record.x)[None],
    ), record.errors


def density_block(file, records):
    """Assemble MolPy geometry once before the selected on-disk encoding."""
    result = []
    errors = []
    with h5py.File(file) as f:
        for row in records:
            try:
                item, err = convert(row, f)
            except Exception as exc:
                raise ValueError(f"{row[0]} {exc}") from exc
            result.append(item)
            errors.append(err)
    t = {k: torch.from_numpy(np.concatenate([v[k] for v in result])) for k in result[0]}
    for i, k in enumerate(("net", "n", "e"), 3):
        t[k] = torch.tensor([r[i] for r in records])
    owner = torch.repeat_interleave(offsets(t["n"]), t["n"])
    all_pairs = t["pairs"] + torch.repeat_interleave(offsets(t["n"]), t["e"])[:, None]
    local = frames(t["z"].numpy(), all_pairs.numpy(), t["equivalent"].numpy(), t["node"].numpy())
    t["axes"], t["frame_mask"] = map(torch.from_numpy, local.basis(t["x"].double().numpy()))
    t["count"] = class_sizes(t["equivalent"] + owner)
    t["degree"] = stored_degrees(t["node"])
    if any(not torch.isfinite(v).all() for v in t.values()):
        raise ValueError("Nonfinite tensor")
    t["uid"] = [r[0] for r in records]
    return t, np.max(errors, 0)


def process(args):
    file, dest, index, records = args
    t, errors = density_block(file, records)
    name = f"train-{index:04d}.pt"
    path = dest / name
    tmp = path.with_suffix(".tmp")
    torch.save(t, tmp)
    os.replace(tmp, path)
    return name, sha(path), len(records), len(t["z"]), len(t["pairs"]), errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("file", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    source = args.root / "extension"
    census = source / "census.tsv"
    training_inputs(args.root)
    origin = read_json(args.root / "cache/manifest.json")
    if (
        sha(census) != NATIVE_CENSUS
        or sha(args.root / "cache/manifest.json") != NATIVE_CACHE
        or sha(Path(mp._core.__file__)) != origin["extension"]
        or sha(args.file) != origin["source"]["hdf5_sha256"]
        or sha(args.index) != origin["source"]["index_sha256"]
    ):
        raise ValueError("Stale data")
    args.dest.mkdir(parents=True, exist_ok=True)
    if any(args.dest.iterdir()):
        raise FileExistsError(args.dest)
    blocked = {
        s.split()[1]
        for s in (args.root / "split-molpy.tsv").read_text().splitlines()
        if s.split()[2] == "1"
    }
    blocked.update(
        registry.project({r["group"] for r in read_json(args.root / "qm/panel.json")["records"]})
    )
    # Load the immutable role map before forking so the workers share it.
    registry.registry().roles
    torch.set_num_threads(1)

    def records():
        with args.index.open() as raw, census.open() as lines:
            index = itertools.islice(csv.DictReader(raw), 70000, None)
            for row, line in zip(index, lines, strict=True):
                uid, group, split, net, n, e = line.split()
                if row["uuid"] != uid:
                    raise ValueError("Unexpected UUID")
                if split == "train":
                    if group in blocked:
                        raise ValueError("Leaked test scaffold")
                    yield uid, row["mapped_isomeric_smiles"], group, int(net), int(n), int(e)

    tasks = (
        (args.file, args.dest, i, batch)
        for i, batch in enumerate(itertools.batched(records(), 1024))
    )
    blocks = {}
    total = atoms = edges = 0
    errs = np.zeros(4)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for name, digest, mol, a, e, err in pool.imap(process, tasks):
            blocks[name] = digest
            total += mol
            atoms += a
            edges += e
            errs = np.maximum(errs, err)
            if len(blocks) % 20 == 0:
                print("verified", total, atoms, errs, flush=True)
    if (total, atoms, edges) != (253682, 7963603, 8278023):
        raise ValueError((total, atoms, edges))
    save_json(
        dict(
            blocks=blocks,
            added=total,
            atoms=atoms,
            edges=edges,
            version=VERSION,
            molpy=mp.__version__,
            parent=NATIVE_CACHE,
            registry=registry.INDEX,
            extension=origin["extension"],
            panel=PANEL,
            census=NATIVE_CENSUS,
            max_errors=errs.tolist(),
            source={k: sha(Path(__file__).with_name(k)) for k in FILES},
        ),
        args.dest / "manifest.json",
    )
    print(total, atoms, edges, errs, sha(args.dest / "manifest.json"))


if __name__ == "__main__":
    main()
