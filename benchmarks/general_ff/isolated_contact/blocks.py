"""Statically selected 113-J site and element-pair blocks. No total readout."""

from __future__ import annotations

from hashlib import sha256
from itertools import combinations_with_replacement
from pathlib import Path

import molpy as mp
import numpy as np

from chemistry import mapped_mol
from nonbonded.identity import digest, read

RADII = {1: 1.20, 6: 1.70, 7: 1.60, 8: 1.55, 9: 1.50, 15: 1.95, 16: 1.8, 17: 1.8}
SCALES = (0.9, 1.0, 1.16, 1.36)
SUPPORT = max(SCALES) * 2 * max(RADII.values())
LOCK = "8c52dfa5a4f8e5bac633fb446f5a5ee54384c0e4bed08a4ed09aad8b517b1fbc"
SPEC = "c0bbd13cc9eb90b79a42001b7c38ad1a192407869fa79cc7e1a1e51eed6adfa3"
PARENT = "ed10b81f6de3f6b89ec65f966c247870a121f1c9b0652e17f8af6fb9b45dcb6c"


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def identity(smiles, x):
    """Bind mapped graphs to their fixed template, allowing rotations and permutations."""
    mol = mapped_mol(smiles)
    z = mol.atomic_numbers().tolist()
    ensure(
        not mol.formal_charges().any()
        and not any(mol.atoms["sdf_radical"])
        and not any(mol.atoms["isotope"]),
        "Neutral closed-shell templates only",
    )
    ensure(
        set(z) <= set(RADII) and x.shape == (len(z), 3) and np.isfinite(x).all(),
        "Unsupported mapped geometry",
    )
    key = mp.io.smiles.write_smiles(
        mol, canonical=True, hydrogens="explicit_all", include_stereo=True
    )
    # Sort each atom's neighborhood before sorting sites of the same element.
    distance = np.rint(mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x) * 1.0e5).astype(
        np.int64
    )
    rows = sorted(
        (z[i], sorted(zip(z, row.tolist(), strict=True))) for i, row in enumerate(distance)
    )
    return sha256((key + "|" + repr(rows)).encode()).hexdigest()


def shape(elements):
    ensure(
        elements
        and all(type(i) is int and i in RADII for i in elements)
        and sorted(set(elements)) == elements,
        "Invalid element set",
    )
    sections = {0: slice(0, 8)}
    for j, z in enumerate(elements):
        sections[z] = slice(8 + 2 * j, 10 + 2 * j)
    return sections


def names(elements):
    sections = shape(elements)
    return [
        "projection.npy",
        *[f"center-{z}.npy" for z in elements],
        *[f"pair-{i}-{j}.npy" for i, j in combinations_with_replacement(sections, 2)],
    ]


def plan(root, elements, sign, items):
    path = root / "114J/manifest.json"
    ensure(not path.is_symlink() and len(sign) == 64, "Missing contact manifest")
    spec = read(path, sign)
    ensure(
        spec["spec"] == SPEC
        and spec["observation"] == "J"
        and spec["source"] == LOCK
        and spec["parent"] == PARENT
        and spec["scales"] == list(SCALES)
        and spec["radii"] == {str(k): v for k, v in RADII.items()}
        and len(items) == 2
        and all(
            identity(smiles, np.asarray(coords[0])) in spec["templates"]
            for smiles, coords in items.values()
        ),
        "Outside registered J templates or wrong readout",
    )
    out = {"114J/manifest.json": sign}
    for file in names(elements):
        label = "114J/" + file
        ensure(
            not (root / label).is_symlink() and digest(root / label) == spec["files"][file],
            "Missing or changed J block " + label,
        )
        out[label] = spec["files"][file]
    return out


def matrix(root, elements):
    """Restore only the requested principal submatrix of the symmetric 24 x 24 head."""

    def load(name, expected):
        a = np.load(Path(root) / "114J" / name, allow_pickle=False)
        ensure(
            a.shape == expected and a.dtype == np.float64 and np.isfinite(a).all(),
            "Bad contact block",
        )
        return a

    shape_by_z = shape(elements)
    p = load("projection.npy", (256, 8))
    center = {z: load(f"center-{z}.npy", (256,)) for z in elements}
    width = 8 + 2 * len(elements)
    w = np.zeros((width, width, 4))
    for i, j in combinations_with_replacement(shape_by_z, 2):
        row, col = shape_by_z[i], shape_by_z[j]
        n, m = row.stop - row.start, col.stop - col.start
        if i == j:
            u, v = np.triu_indices(n)
            block = load(f"pair-{i}-{j}.npy", (len(u), 4))
            w[row.start + u, col.start + v] = block
            w[row.start + v, col.start + u] = block
        else:
            block = load(f"pair-{i}-{j}.npy", (n, m, 4))
            w[row, col] = block
            w[col, row] = block.swapaxes(0, 1)
    return p, center, w


def encode(z, q, h, parts):
    proj, centers, weights = parts
    indices = shape(list(centers))
    ensure(
        len(z) == len(q) == len(h) and set(z) <= set(centers) and np.isfinite(h).all(),
        "Graph outside selected elements",
    )
    out = np.zeros((len(z), len(weights)))
    out[:, :8] = np.tanh((h - np.stack([centers[e] for e in z])) @ proj) / np.sqrt(8)
    for i, e in enumerate(z):
        out[i, indices[e]] = (1.0, q[i])
    return out


def pair(left, right, w):
    co = np.einsum("ia,abk,jb->ijk", left, w, right, optimize=True)
    ensure(
        co.shape == (len(left), len(right), 4) and np.isfinite(co).all(), "Invalid binary readout"
    )
    return co
