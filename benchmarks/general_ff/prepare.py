"""Rebuild THEMol labels from the official index, signed split and raw MBIS data.

Only the signed assignments come from the historical workflow. MolPy builds
every graph, geometry, shell table, potential and constrained ESP fit anew.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import multiprocessing
import os
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
import torch

import scaffold_audit as audit
import scaffold_registry as registry
from chemistry import features, group_key, mapped_mol, numbers
from mbis import MbisRecord
from packed import sha
from reference import COULOMB, DEBYE, VERSION, design, points
from train import CACHE, PANEL, SPLIT, save_json

SOURCES = (
    "chemistry.py",
    "mbis.py",
    "reference.py",
    "surface_directions.json",
    "prepare.py",
    "scaffold_registry.py",
    "scaffold_audit.py",
)
SIZES = {"historical-replay": (55550, 14450), "molpy": (49463, 12707)}


def check(gap, label, tol=1e-8):
    err = float(np.max(np.abs(gap)))
    if not np.isfinite(err) or err > tol:
        raise ValueError(f"{label} mismatch {err} > {tol}")
    return err


def assignments(index, split, replay, rejected):
    """Keep signed roles. Native training excludes every ambiguous group."""
    with index.open() as raw, split.open(encoding="ascii") as lines:
        initial = itertools.islice(csv.DictReader(raw), 70000)
        for item, line in zip(initial, lines, strict=True):
            uid, old, flag, charge, n = line.split()
            held = {"0": False, "1": True}[flag]
            if uid != item["uuid"] or held != (int(old[:8], 16) / 2**32 >= 0.8):
                raise ValueError(f"Wrong split for {uid}")
            native, mask = registry.registry().entry(old)
            role = registry.HELD if held else registry.FIT
            if not mask & role:
                raise ValueError(f"Missing registered role for {uid}")
            if mask != role and not replay:
                rejected["held" if held else "train"] += 1
                continue
            yield dict(
                uid=uid,
                smiles=item["mapped_isomeric_smiles"],
                net=int(charge),
                n=int(n),
                native=native,
                group=old if replay else native,
                holdout=held,
            )


def row_data(r, h):
    uid = r["uid"]
    mol = mapped_mol(r["smiles"])
    if mol.n_atoms != r["n"] or group_key(mol) != r["native"]:
        raise ValueError("Atom count or native scaffold differs from the signed inventory")
    g = features(mol)
    net = int(g["formal"].sum())
    if net != r["net"]:
        raise ValueError("Formal charge mismatch")
    record = MbisRecord(h[uid], r["smiles"], numbers(mol), net)
    n, z, x, q, mu = mol.n_atoms, record.z, record.x, record.q, record.mu
    eq = g["equivalent"]
    grid = mp.ff.charge.EspGrid(points(z, x), x, coulomb=COULOMB)
    a, v = grid.charge_design, grid.potential(q, mu)
    gram, b, c = grid.charge_quadratic(v)
    p, _ = mp.ff.charge.molecular_moments(x, q, mu, record.theta)
    # Independently compare the compressed loss and its gradient to the probe values.
    probe = q + np.cos(np.arange(n)) * 0.02
    residual = grid.potential(probe) - v
    value = check(probe @ gram @ probe - 2 * probe @ b + c - np.mean(residual**2), "value")
    gradient = check(2 * (gram @ probe - b) - 2 * (a.T @ residual) / len(v), "gradient")

    # E0 is a diagnostic bound, never an input to the network.
    fit = grid.fit_charges(v, eq, net)
    drift = check(fit.sum() - net, "e0 charge", 1e-10)
    ties = check(fit - fit[np.unique(eq, return_index=True)[1]][eq], "e0 ties", 0.0)

    def metrics(pred):
        return [
            np.mean((grid.potential(pred) - v) ** 2) ** 0.5,
            np.linalg.norm(mp.ff.charge.molecular_moments(x, pred)[0] - p) * DEBYE,
        ]

    extra = []
    if r["holdout"]:
        for scale in (1.6, 2.0):
            u, w = design(points(z, x, (scale,), count=32, phase=0.314), x, q, mu)
            extra.extend([np.mean((u @ pred - w) ** 2) ** 0.5 for pred in (fit, q)])
    else:
        extra = [0.0] * 4
    vals = dict(
        **g,
        **record.labels(),
        volume=record.volume,
        gram=gram.reshape(-1),
        rhs=b,
    )
    meta = dict(
        n=n,
        e=len(g["pairs"]),
        const=c,
        dipole=p,
        net=net,
        holdout=r["holdout"],
        baseline=metrics(q),
        e0=metrics(fit),
        independent=extra,
    )
    return vals, meta, [value, gradient, *record.errors, drift, ties]


def block(task):
    h5, out, name, records = task
    expected = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    a, m, err = [], [], []
    with h5py.File(h5, "r") as f:
        for r in records:
            try:
                vals, meta, gaps = row_data(r, f)
            except Exception as exc:
                raise RuntimeError(f"{name} {r['uid']}") from exc
            a.append(vals)
            m.append(meta)
            err.append(gaps)
    data = {k: torch.from_numpy(np.concatenate([item[k] for item in a])) for k in a[0]}
    data.update({k: torch.from_numpy(np.array([item[k] for item in m])) for k in m[0]})
    for key, t in data.items():
        if not torch.isfinite(t).all():
            raise ValueError(f"Nonfinite {name} {key}")
    data["uid"] = [r["uid"] for r in records]
    data["group"] = [r["group"] for r in records]
    data["audit_max"] = np.max(err, axis=0).tolist()
    data["version"] = VERSION
    data["input_hash"] = expected
    tmp = out / (name + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, out / name)
    return name, sha(out / name)


def finish(out, book):
    train = set()
    valid = set()
    seen = set()
    rows = []
    peaks = []
    elements = Counter()
    for name in book["blocks"]:
        audit.checked(out / name, book["blocks"][name])
        d = torch.load(out / name, weights_only=True)
        if d["version"] != VERSION:
            raise ValueError(name)
        peaks.append(d["audit_max"])
        elements.update(d["z"].tolist())
        for j, (uid, group, is_test) in enumerate(
            zip(d["uid"], d["group"], d["holdout"].tolist(), strict=True)
        ):
            if uid in seen:
                raise ValueError(f"Duplicate {uid}")
            seen.add(uid)
            (valid if is_test else train).add(group)
            rows.append(
                [
                    is_test,
                    int(d["net"][j]),
                    int(d["n"][j]),
                    int(d["e"][j]),
                    *d["baseline"][j].tolist(),
                    *d["e0"][j].tolist(),
                    *d["independent"][j].tolist(),
                ]
            )
    if train & valid:
        raise ValueError("Scaffold leakage")
    a = np.array(rows)
    hist = {}
    for label, is_test in [("train", 0), ("held", 1)]:
        arr = a[a[:, 0] == is_test]
        hist[label] = dict(
            molecules=len(arr),
            scaffolds=len(valid if is_test else train),
            max_atoms=int(arr[:, 2].max()),
            max_bonds=int(arr[:, 3].max()),
            atom_quantiles=np.quantile(arr[:, 2], [0, 0.1, 0.5, 0.9, 1]).tolist(),
            charges=dict(Counter(map(int, arr[:, 1]))),
            mbis_mean=arr[:, 4:6].mean(0).tolist(),
            e0_mean=arr[:, 6:8].mean(0).tolist(),
        )
        if is_test:
            hist[label]["independent_e0_mbis_16_20"] = arr[:, 8:].mean(0).tolist()
    if (hist["train"]["molecules"], hist["held"]["molecules"]) != SIZES[book["policy"]]:
        raise ValueError("Unexpected split")
    book.update(
        stats=hist,
        elements=dict(elements),
        audit_max=dict(
            zip(
                [
                    "value",
                    "gradient",
                    "raw_net_drift",
                    "shell_population",
                    "quadrupole_trace",
                    "quadrupole_symmetry",
                    "fitted_charge",
                    "ties",
                ],
                np.max(peaks, 0).tolist(),
                strict=True,
            )
        ),
    )
    print(json.dumps({k: v for k, v in book.items() if k != "blocks"}, indent=2), flush=True)
    save_json(book, out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--history", type=Path, help="Signed original split and cache manifest")
    parser.add_argument("--source-dir", type=Path, help="Local copy of census/mbis-0")
    parser.add_argument("--h5", type=Path)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Reconstruct all 70,000 rows for historical comparison only",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    history = args.history or args.runtime / "general-ff-08-20261212T0949Z"
    origin = audit.book(history / "cache/manifest.json", CACHE)
    first = audit.book(history / "split-check.json", audit.FIRST)
    if (first["cache"], first["panel"], first["split"]) != (CACHE, PANEL, SPLIT):
        raise ValueError("Unregistered historical split")
    split = audit.checked(history / "split.tsv", SPLIT)
    census = args.source_dir or args.runtime / "census/mbis-0"
    source = json.loads((census / "source.json").read_text())
    if source != origin["source"] or source["index_sha256"] != first["index"]:
        raise ValueError("Unregistered MBIS source")
    index = audit.checked(census / "index.csv", first["index"])
    h5 = audit.checked(args.h5 or census / source["hdf5"], source["hdf5_sha256"])
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected a new cache directory: {out}")
    policy = "historical-replay" if args.replay else "molpy"
    book = dict(
        version=VERSION,
        source=source,
        history=CACHE,
        split=SPLIT,
        policy=policy,
        molpy=mp.__version__,
        extension=sha(Path(mp._core.__file__)),
        registry=registry.INDEX,
        code={f: sha(Path(__file__).with_name(f)) for f in SOURCES},
        units=origin["units"],
        coulomb=COULOMB,
        blocks={},
    )
    if origin["coulomb"] != COULOMB or origin["version"] != VERSION:
        raise ValueError("Wrong units or sign convention")
    rejected = Counter()
    rows = assignments(index, split, args.replay, rejected)
    tasks = (
        (h5, out, f"mbis-{i:04d}.pt", batch) for i, batch in enumerate(itertools.batched(rows, 512))
    )
    torch.set_num_threads(1)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i, (name, digest) in enumerate(pool.imap(block, tasks), 1):
            book["blocks"][name] = digest
            if i % 8 == 0:
                print(i, name, flush=True)
    book["excluded"] = dict(rejected)
    finish(out, book)
    print("cache", sha(out / "manifest.json"))


if __name__ == "__main__":
    main()
