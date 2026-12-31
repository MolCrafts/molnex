"""Offline projection from graph coefficients to identifiable molecular moments.

The template is used once. Neither the projector nor the encoder is called from MD.
"""

from __future__ import annotations

from dataclasses import dataclass

import molpy as mp
import numpy as np
import torch

import axes
from field_response.common import require
from native_quadrupole.projection import NATIVE, NORM
from native_rank import frames
from split_readout.kernel import ELEMENTS, channels

L2 = 1.0e-3
UNIT = 0.1
RTOL = 1.0e-9
LIVE = {
    k: ({axes.ZX: (0, 1), axes.BISECT: (1,), axes.AXIAL: (1,), axes.PAIR: (1,)}.get(k, ()) + v)
    for k, v in NATIVE.items()
}
NORM5 = np.array([1.0, 1.0, *(NORM[i] for i in range(2, 5))])
HIDDEN = 512
WIDTH = HIDDEN + len(ELEMENTS) + 8


def prepare(hidden, z):
    h = np.asarray(hidden, float)
    counts = channels(z).sum(0)
    require(
        h.shape == (len(z), HIDDEN) and min(counts) > 0 and np.isfinite(h).all(),
        "Missing fit features or elements",
    )
    return dict(mean=h.mean(0), scale=np.maximum(h.std(0), 1.0e-6) * np.sqrt(HIDDEN), counts=counts)


def features(row, hidden, stats):
    n = len(row["z"])
    require(hidden.shape == (n, HIDDEN) and np.isfinite(hidden).all(), "Invalid hidden states")
    kinds = np.asarray(row["recipe"])[:, 0]
    require(all(k in LIVE for k in kinds), "Unsupported frame")
    return np.column_stack(
        ((hidden - stats["mean"]) / stats["scale"], channels(row["z"]), np.eye(8)[kinds])
    )


def traceless(m):
    return 0.5 * (3 * m - np.trace(m, axis1=-2, axis2=-1)[..., None, None] * np.eye(3))


def aggregate(q, r, v, theta):
    """Translate all local moments to a single specified origin, in e Å, e Å²."""
    q = np.asarray(q)
    shift = r.T @ v
    m = r.T @ (q[:, None] * r) + shift + shift.T
    t = theta.sum(0) + traceless(m)
    return np.r_[q @ r + v.sum(0), t.ravel()]


def measured(row, x):
    x = np.asarray(x, float)
    v, t = frames.original(row, torch.from_numpy(x))
    return aggregate(row["q"], mp.op.center_points(x)[0], v.numpy(), t.numpy())


def coordinates(row, x, eq):
    """One orthonormal coefficient for each live component of a tied class."""
    n = len(x)
    recipe = np.asarray(row["recipe"])
    require(
        x.shape == (n, 3)
        and np.isfinite(x).all()
        and eq.shape == (n,)
        and len(row["z"]) == n
        and recipe.shape == (n, 4)
        and recipe.dtype.kind in "iu"
        and np.logical_and(0 <= recipe[:, 1:], recipe[:, 1:] < n).all(),
        "Invalid template",
    )
    require(abs(sum(row["q"])) < 1e-9 and row["net"] == 0, "Neutral graphs only")
    basis, masks = axes.basis(torch.from_numpy(x), torch.from_numpy(recipe.astype(np.int64)))
    for i, (k, a, b, _) in enumerate(recipe):
        require(
            k in LIVE and all(bool(masks[i, j]) for j in LIVE[k]),
            "Unsupported or singular axis",
        )
        if k in (axes.ZX, axes.BISECT):
            space = mp.Box(mp.core.Cell.undefined())
            sine, _ = space.bond_angle_components(x, [(a, i, b)])
            require(sine[0] >= 1.0e-3, "Ill-conditioned frame")
    keys = []
    base = np.asarray(row["coeff"], float)
    require(base.shape == (n, 5) and np.isfinite(base).all(), "Invalid baseline")
    for group in sorted(set(eq)):
        positions = np.flatnonzero(eq == group)
        i = positions[0]
        k = recipe[i, 0]
        require(
            np.all(recipe[positions, 0] == k) and np.ptp(np.asarray(row["z"])[positions]) == 0,
            "Inconsistent class",
        )
        require(np.ptp(base[positions], axis=0).max() < 1.0e-9, "Untied baseline")
        omitted = sorted(set(range(5)) - set(LIVE[k]))
        require(
            not (base * masks.numpy())[np.ix_(positions, omitted)].any(),
            "Non-native coefficient",
        )
        keys.extend((positions, j) for j in LIVE[k])
    t = np.zeros((n, 5, len(keys)))
    for d, (idx, j) in enumerate(keys):
        t[idx, j, d] = UNIT / (NORM5[j] * np.sqrt(len(idx)))
    return t, keys, basis, masks


def response(x, t, basis, masks):
    """Map from normalized local increments to μ[3], Θ[9] with q frozen."""
    r = mp.op.center_points(x)[0]
    columns = []
    for j in range(5):
        single = torch.zeros((len(x), 5), dtype=torch.float64)
        single[:, j] = 1.0
        v, tensor = axes.moments(single, basis, masks)
        mu = v.numpy()
        shift = r[:, :, None] * mu[:, None, :]
        total = tensor.numpy() + traceless(shift + shift.swapaxes(-1, -2))
        columns.append(np.column_stack((mu, total.reshape(len(x), 9))))
    return np.einsum("njr,njd->rd", np.stack(columns, axis=1), t)


def truncate(A):
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    ix = s > RTOL * s.max(initial=0)
    v = vt[ix].T
    return (v / s[ix]) @ u[:, ix].T, v @ v.T, s[ix]


@dataclass
class System:
    base: np.ndarray
    origin: np.ndarray
    transform: np.ndarray
    features: np.ndarray
    components: np.ndarray
    a: np.ndarray
    inverse: np.ndarray
    projector: np.ndarray
    spectrum: np.ndarray

    def design(self):
        m = np.zeros((12, 5, self.features.shape[1]))
        for k in range(5):
            select = self.components == k
            m[:, k, :] = self.a[:, select] @ self.features[select]
        return m.reshape(12, -1)

    def raw(self, w, slice_head=True):
        cols = (
            np.flatnonzero(np.any(self.features != 0, axis=0))
            if slice_head
            else np.arange(w.shape[1])
        )
        # Also remove output heads for which no site in the graph can supply a frame.
        kinds, indices = np.unique(self.components, return_inverse=True)
        active = w[np.ix_(kinds, cols)]
        return np.einsum("ij,ij->i", self.features[:, cols], active[indices])

    def emit(self, u):
        return self.base + self.transform @ u


def system(row, x, hidden, eq, stats):
    x = np.asarray(x, float)
    t, keys, basis, masks = coordinates(row, x, np.asarray(eq))
    feat = features(row, hidden, stats)
    ff = np.zeros((len(keys), feat.shape[1]))
    kinds = np.zeros(len(keys), dtype=int)
    for j, (idx, k) in enumerate(keys):
        ff[j] = feat[idx].sum(0) / np.sqrt(len(idx))
        kinds[j] = k
    a = response(x, t, basis, masks)
    inv, pr, spec = truncate(a)
    require(len(spec) <= 8, "Molecular tensor rank above eight")
    return System(
        np.asarray(row["coeff"]) * masks.numpy(),
        measured(row, x),
        t,
        ff,
        kinds,
        a,
        inv,
        pr,
        spec,
    )


def forward(f, component, w, p, t, a):
    """Differentiable target and static export kernel, with P fixed at compile time."""
    val = (f * w.index_select(0, component)).sum(1)
    proj = p @ val
    return a @ val, t @ val, t @ proj
