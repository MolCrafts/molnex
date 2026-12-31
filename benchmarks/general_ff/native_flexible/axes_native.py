"""Exact R1-to-Tinker local axes for a small class of flexible graphs."""

from __future__ import annotations

import molpy as mp
import numpy as np
import torch

import axes
from native_flexible.harmonic import KINDS
from native_rank import frames


def encode(row):
    if not row.get("recipe"):
        return [
            dict(atoms=[], axis="none", mu=[0.0] * 3, theta=np.zeros((3, 3)).tolist())
            for _ in row["z"]
        ]
    out = []
    for recipe, coeff in zip(row["recipe"], row["coeff"], strict=True):
        kind, i, j, _ = recipe
        if kind not in KINDS or len(coeff) not in (2, 5) or not np.isfinite(coeff).all():
            raise ValueError("Unsupported local frame or invalid multipole")
        mx, mz, zz, delta, xz = coeff + [0.0] * (5 - len(coeff))
        ids = []
        if kind == axes.NONE:
            mz = zz = 0.0
        else:
            ids.append(i)
        if kind in (axes.ZX, axes.BISECT):
            ids.append(j)
        else:
            delta = 0.0
        if kind != axes.ZX:
            mx = xz = 0.0
        theta = [[-zz / 3 + delta, 0.0, xz], [0.0, -zz / 3 - delta, 0.0], [xz, 0.0, 2 * zz / 3]]
        out.append(dict(axis=KINDS[kind], atoms=ids, mu=[mx, 0.0, mz], theta=theta))
    return out


def laboratory(row, xyz):
    """Reconstruct lab moments from the output frame, independently of R1 masks."""
    coords = np.asarray(xyz, dtype=np.float64)
    mu = np.zeros_like(coords)
    theta = np.zeros((*coords.shape, 3), dtype=np.float64)

    # A direction of exactly 1e-6 is valid in this AMOEBA convention.
    threshold = np.nextafter(1e-6, 0.0)

    for i, site in enumerate(row["frames"]):
        ids = site["atoms"]
        label = site["axis"]
        if label == "none":
            continue
        tensor = np.asarray(site["theta"])
        if label == "z":
            z, _ = mp.op.normalize_vectors(coords[:, ids[0]] - coords[:, i], min_length=threshold)
            mu[:, i] = z * site["mu"][2]
            theta[:, i] = tensor[2, 2] * (1.5 * z[:, :, None] * z[:, None, :] - 0.5 * np.eye(3))
            continue
        if label not in ("bisector", "z-then-x"):
            raise ValueError("Unsupported axes")
        r = mp.op.bond_frames(
            coords[:, ids] - coords[:, i, None],
            bisector=label == "bisector",
            min_length=threshold,
            min_direction=threshold,
        )
        mu[:, i] = np.asarray(site["mu"]) @ r
        theta[:, i] = r.transpose(0, 2, 1) @ tensor @ r
    return mu, theta


def errors(row, xyz):
    m, t = laboratory(row, xyz)
    a, b = zip(*(frames.original(row, torch.from_numpy(x)) for x in xyz), strict=True)
    return [float(np.abs(u - torch.stack(v).numpy()).max()) for u, v in ((m, a), (t, b))]
