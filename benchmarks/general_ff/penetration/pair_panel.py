"""Freeze a balanced rigid dimer scan without reading any charges or predictions."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from reference import VDW

CATALOGUE = "82fc711dd1a28339b9249b56cf87ba04fa521a47ee0cadf7cf9273a722b37b41"
SCALES = (0.68, 0.78, 0.88, 1.00, 1.20, 1.50)
TEMPLATES = "5112cae21f67b2541bc681ef014d69d53194e181af19930760e9e9c6822e108d"
ELEMENTS = (8, 7, 16, 17, 6, 1)
SEED = 137


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p, h=None):
    if h is not None and digest(p) != h:
        raise ValueError(f"Digest mismatch {p.name}")
    return json.loads(p.read_bytes())


def write(p, value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if p.exists():
        if p.read_text() != text:
            raise FileExistsError(p)
        return
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def monomers(source):
    index = read(source / "catalogue.json", CATALOGUE)
    result = {}
    for c in index["cases"]:
        if not c["label"].endswith("/r0-p0/base"):
            continue
        part = source / c["label"]
        manifest = read(part / "manifest.json", c["hash"])
        items = read(part / "request.json", manifest["files"]["request.json"])["components"]
        for m in items:
            name = m["species"]
            s = m["smiles"]
            x = np.array(m["xyz_A"], dtype=float)
            labels = chemistry.numbers(chemistry.mapped_mol(s))
            if x.shape != (len(labels), 3) or not np.isfinite(x).all():
                raise ValueError("Wrong isolated monomer")
            x = mp.op.transform_points(x, np.eye(3), -mp.op.centroid(x))
            base = result.setdefault(name, dict(z=labels, x=x.tolist(), smiles=s))
            y = np.array(base["x"])
            if base["smiles"] != s or base["z"] != labels:
                raise ValueError("Changed template")
            fit = mp.op.superpose(y, x)
            np.testing.assert_allclose(
                mp.op.transform_points(y, fit.rotation, fit.translation), x, rtol=0, atol=1e-12
            )
    if len(result) != 13:
        raise ValueError("Expected 13 unique templates")
    return dict(sorted(result.items()))


def templates(panel):
    """Recover ordered monomers from the authenticated geometry-only panel."""
    doc = read(panel, TEMPLATES)
    if doc["catalogue"] != CATALOGUE or len(doc["monomers"]) != 13:
        raise ValueError("Different template catalogue")
    return {
        key: {k: item[k] for k in ("smiles", "z", "x")}
        for key, item in sorted(doc["monomers"].items())
    }


def contact(z, x, topology, side):
    candidates = []
    if side == "left":
        for i, num in enumerate(z):
            if num == 1:
                (j,) = topology.neighbors(i)
                candidates.append((int(z[j] not in {7, 8, 16}), i, j))
        _, idx, heavy = min(candidates)
        u = x[idx] - x[heavy]
    else:
        radii = mp.op.vector_lengths(x)
        idx = min(range(len(z)), key=lambda i: (ELEMENTS.index(z[i]), -radii[i], i))
        u = mp.op.centroid(x) - x[idx]
        if mp.op.vector_lengths(u) < 0.1:
            d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[idx : idx + 1], x)
            u = x[np.argmax(d)] - x[idx]
    u = mp.op.normalize(u)
    rot = mp.op.orthonormal_frame(u, mp.op.cross_products(u, np.eye(3)[np.argmin(np.abs(u))]))
    centered = mp.op.transform_points(x, np.eye(3), -x[idx])
    return mp.op.transform_points(centered, rot.T, np.zeros(3))


def orientations(tables):
    rng = np.random.default_rng(SEED)
    for t in tables.values():
        mol = chemistry.mapped_mol(t["smiles"])
        z = chemistry.numbers(mol)
        base = np.asarray(t["x"], dtype=float)
        if (
            t["z"] != z
            or any(i not in ELEMENTS for i in z)
            or 1 not in z
            or chemistry.net_charge(mol) != 0
            or base.shape != (len(z), 3)
            or not np.isfinite(base).all()
        ):
            raise ValueError("Unexpected monomer identity or geometry")
        topology = mol.topology()
        for side in ("left", "right"):
            rotated = [contact(z, base, topology, side).tolist()]
            for _ in range(2):
                rotation = mp.op.quat_to_matrix(rng.standard_normal(4))
                rotated.append(mp.op.transform_points(base, rotation, np.zeros(3)).tolist())
            t[side] = rotated


def shift(a, b, pose, factor):
    xa = np.asarray(a["left"][pose])
    xb = np.asarray(b["right"][pose])
    ra = np.array([VDW[v] for v in a["z"]])
    rb = np.array([VDW[v] for v in b["z"]])
    scan = mp.builder.ContactScan(xa, ra, xb, rb)
    offset = scan.first_contact([1, 0, 0], scale=factor)
    if offset is None:
        raise ValueError("Unreachable separation")
    delta = float(offset[0])
    moved = mp.op.transform_points(xb, np.eye(3), offset)
    d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(xa, moved)
    if abs((d / np.add.outer(ra, rb)).min() - factor) > 1e-12:
        raise ValueError("Bad contact")
    return dict(pose=pose, factor=factor, shift=delta, min_r=float(d.min()), max_r=float(d.max()))


def generate(source, folder, *, from_panel=False):
    tables = templates(source) if from_panel else monomers(source)
    orientations(tables)
    cases = []
    for i, (a, b) in enumerate(itertools.combinations_with_replacement(tables, 2)):
        scans = [shift(tables[a], tables[b], j, f) for j in range(3) for f in SCALES]
        cases.append(dict(id=i, left=a, right=b, scans=scans))
    if len(cases) != 91:
        raise ValueError("Wrong pair set")
    p = folder / "panel.json"
    data = dict(
        catalogue=CATALOGUE,
        seed=SEED,
        scales=SCALES,
        monomers=tables,
        cases=cases,
        molpy=mp.__version__,
        program=digest(Path(__file__)),
        templates=TEMPLATES if from_panel else CATALOGUE,
    )
    write(p, data)
    print("panel", digest(p), len(cases), sum(len(r["scans"]) for r in cases))
    print(
        "range",
        min(s["min_r"] for r in cases for s in r["scans"]),
        max(s["max_r"] for r in cases for s in r["scans"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--from-panel",
        action="store_true",
        help="Read templates from the signed historical panel",
    )
    generate(**vars(p.parse_args()))
