"""One graph-only export and a NumPy evaluator for the optional deformation term.

Distances in angstrom, per-site moments in e angstrom. No frame or charge updates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deformation import basis, shape, trial
from field_response.common import require
from nonbonded.identity import digest, read

TRIAL_125 = "da11750c6ffc2305986b63a0109b192f6a7e945b9d2feeb74853003de5b4ae1c"
COEFFICIENTS = "b22cc0de9aa8f67ad18121f6d12a8b2cb912b6129b4234f4e9bca467aaa8c6ca"


@dataclass(frozen=True)
class Table:
    charges: np.ndarray
    sites: np.ndarray
    bonds: np.ndarray
    lengths: np.ndarray
    angles: np.ndarray
    cosines: np.ndarray
    planes: np.ndarray
    third: np.ndarray
    remote: np.ndarray


def chosen(root):
    f = root / "records"
    h = read(f / "ablation.json", COEFFICIENTS)
    require(
        h["program"] == TRIAL_125
        and h["arrays"] == digest(f / "ablation.npz")
        and h["data"] == trial.DATA,
        "Changed trial",
    )
    with np.load(f / "ablation.npz", allow_pickle=False) as p:
        return {k: p[v] for k, v in h["selected"].items()}


def export(g, w, coefficients):
    t = shape.features(g, w)
    length, cosine = shape.predict(t, w)
    params = np.asarray(coefficients, dtype=float)
    require(
        params.shape == (t.node.shape[1] * len(basis.SCALES),) and np.isfinite(params).all(),
        "Coefficient shape",
    )
    sites = (t.node @ params.reshape(len(basis.SCALES), -1).T) * np.array(
        list(basis.SCALES.values())
    )
    require(
        np.isfinite(sites).all()
        and np.isfinite(g.q).all()
        and np.isfinite(length).all()
        and np.isfinite(cosine).all()
        and (length > 0).all()
        and (abs(cosine) <= 1).all(),
        "Invalid reference",
    )
    return Table(
        g.q.copy(), sites, t.bonds, length, t.angles, cosine, t.planes, t.three, t.separated
    )


def corrections(table, x):
    """Compute atomic contributions. Divide bond terms equally between the endpoints."""
    x = np.asarray(x, dtype=float)
    require(
        x.ndim == 3 and x.shape[1:] == (len(table.charges), 3) and np.isfinite(x).all(),
        "Coordinates",
    )
    out = np.zeros((len(table.charges), len(x), 3))
    stretch, bend, tilt, plane, third, remote, offset = table.sites.T
    i, j = table.bonds.T
    unit, dist = basis.unit(x[:, j] - x[:, i])
    v = (stretch[j] - stretch[i]) * basis.soften(dist - table.lengths, basis.WINDOW) + (
        offset[j] - offset[i]
    )
    pair = 0.5 * (v[..., None] * unit).transpose(1, 0, 2)
    np.add.at(out, i, pair)
    np.add.at(out, j, pair)
    i, j, k = table.angles.T
    a = basis.unit(x[:, j] - x[:, i])[0]
    b = basis.unit(x[:, k] - x[:, i])[0]
    v = basis.soften((a * b).sum(-1) - table.cosines, basis.ANGLE)
    moment = (a + b) * bend[i, None] + (a - b) * (tilt[j] - tilt[k])[:, None]
    np.add.at(out, i, (v[..., None] * moment).transpose(1, 0, 2))
    i = table.planes[:, 0]
    proj = basis.plane_projection(x, table.planes)
    np.add.at(out, i, (proj * plane[i, None]).transpose(1, 0, 2))
    q = table.charges
    for sites, ids in ((third, table.third), (remote, table.remote)):
        i, j = ids.T
        if not np.any(sites):
            continue
        r = x[:, i] - x[:, j]
        v = (r / (basis.SOFT2 + np.sum(r**2, axis=-1, keepdims=True)) ** 1.5).transpose(1, 0, 2)
        np.add.at(out, i, (q[j] * sites[i])[:, None, None] * v)
        np.add.at(out, j, -(q[i] * sites[j])[:, None, None] * v)
    require(np.isfinite(out).all(), "Invalid correction")
    return out.transpose(1, 0, 2)
