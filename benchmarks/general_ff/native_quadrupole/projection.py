"""Project a reference quadrupole distribution into the original engine's frame space.

An offline, one-template operation. The output graph, exponents, dipoles and
charges are fixed. A transformed quadrupole head defines a *different* potential.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

import axes
from chemistry import features, mapped_mol
from native_rank import frames
from offline import graph_axes
from split_readout.kernel import checked

SPEC = "380ec22021530818d64ee532c6ce7c7f200de6de0f7adc5d09a88fb4bbaf3f41"
SIGMA = 2.0
TOTAL = 4.0
RIDGE = 0.1
# Only physically live coefficients in the engine frame space.
NATIVE = {
    axes.NONE: (),
    axes.AXIAL: (2,),
    axes.ZX: (2, 3, 4),
    axes.BISECT: (2, 3),
    axes.PAIR: (2,),
    axes.LINE: (),
    axes.NORMAL: (),
}
DROP = {axes.PAIR: 3, axes.NORMAL: 2, axes.LINE: 2}
NORM = {2: np.sqrt(2.0 / 3.0), 3: np.sqrt(2.0), 4: np.sqrt(2.0)}


def mapping(recipe, groups):
    """Unit Frobenius basis, one coordinate per component and equivalence class."""
    tied = defaultdict(list)
    for i, (code, group) in enumerate(zip(recipe, groups, strict=True)):
        kind = code[0]
        checked(kind in NATIVE, "Unsupported graph axis")
        for component in NATIVE[kind]:
            tied[(int(group), component)].append(i)
    n = len(groups)
    transform = np.zeros((n, 5, len(tied)))
    for j, ((_, c), same) in enumerate(sorted(tied.items())):
        transform[same, c, j] = 1.0 / (NORM[c] * np.sqrt(len(same)))
    return torch.from_numpy(transform)


def kernel(coordinates):
    r = coordinates[:, None] - coordinates[None]
    return torch.exp(-0.5 * r.square().sum(-1) / (SIGMA**2)) + TOTAL


def solve(coordinates, basis, missing):
    """Keep the differentiable linear solve independent of the graph reader and the MD engine."""
    b = basis.flatten(0, 1)
    q = kernel(coordinates)
    weighted = (q @ basis.flatten(1)).reshape_as(b)
    gram = b.T @ weighted + RIDGE * torch.eye(b.shape[1], dtype=b.dtype, device=b.device)
    y = weighted.T @ missing.flatten()
    v = torch.linalg.solve(gram, y)
    return v, gram, y


def system(row, coords):
    xyz = torch.as_tensor(coords, dtype=torch.float64)
    n = len(row["z"])
    coeff = torch.tensor(row["coeff"], dtype=torch.float64)
    checked(
        xyz.shape == (n, 3)
        and coeff.shape == (n, 5)
        and torch.isfinite(xyz).all()
        and torch.isfinite(coeff).all(),
        "Invalid rank-two template",
    )
    mol = mapped_mol(row["smiles"])
    feat = features(mol)
    spec = axes.recipes(np.array(row["z"]), feat["pairs"], feat["equivalent"], feat["node"])
    checked(
        spec.tolist() == row["recipe"] and [a["atomic_number"] for a in mol.atoms] == row["z"],
        "Misaligned graph",
    )
    code = torch.from_numpy(spec)
    basis, masks = axes.basis(xyz, code)
    base = coeff.clone()
    removed = []
    for i, (kind, a, b, c) in enumerate(spec):
        checked(kind in NATIVE, "Unimplemented native axis")
        if kind in (axes.ZX, axes.BISECT):
            u, v = xyz[[a, b]] - xyz[i]
            checked(
                torch.linalg.cross(u, v).norm() >= 1.0e-3 * u.norm() * v.norm() and masks[i, 3],
                "Unstable native axes",
            )
        if kind in DROP:
            ix = DROP[kind]
            if base[i, ix] != 0:
                checked(masks[i, ix], "Singular source quadrupole")
                removed.append((i, int(ix), float(base[i, ix])))
            base[i, ix] = 0.0
    transform = mapping(row["recipe"], feat["equivalent"])
    _, loss = axes.moments(coeff - base, basis, masks)
    parts = []
    for k in (2, 3, 4):
        unit = torch.zeros_like(coeff)
        unit[:, k] = 1.0
        parts.append(axes.moments(unit, basis, masks)[1].flatten(1))
    modes = torch.stack(parts, dim=2)
    h = modes @ transform[:, 2:]
    return xyz, coeff, base, transform, h, loss.flatten(1), removed


def fit(row, coords):
    xyz, coeff, base, transform, h, d, removed = system(row, coords)
    n = h.shape[-1]
    audit = dict(
        changed=len(removed),
        dropped=removed,
        columns=n,
        condition=1.0,
        residual=0.0,
        scale=0.0,
        source=0.0,
        distance=0.0,
        prior=0.0,
        posterior=0.0,
    )
    if not removed:
        return dict(row), dict(row), audit
    checked(n > 0, "No active quadrupoles")
    flat = h.flatten(0, 1)
    np.testing.assert_allclose((flat.T @ flat).numpy(), np.eye(n), rtol=0, atol=1.0e-10)
    v, gram, y = solve(xyz, h, d)
    residual = float(abs(gram @ v - y).max())
    eig = torch.linalg.eigvalsh(gram)
    updated = base + (transform @ v)
    correction = h @ v
    perturbation = d - correction
    before = float((d * (kernel(xyz) @ d)).sum())
    after = float((perturbation * (kernel(xyz) @ perturbation)).sum() + RIDGE * v.square().sum())
    checked(
        residual < 1.0e-10 and eig[0] >= RIDGE - 1.0e-9 and after <= before + 1.0e-12,
        "Invalid constrained solution",
    )
    checked(
        torch.equal(updated[:, :2], coeff[:, :2]) and torch.isfinite(updated).all(),
        "Changed dipoles or nonfinite values",
    )
    adjusted = dict(row, coeff=updated.tolist())
    reduced = dict(row, coeff=base.tolist())
    delta = frames.original(row, xyz)[1] - frames.original(adjusted, xyz)[1]
    np.testing.assert_allclose(perturbation.numpy(), delta.flatten(1).numpy(), atol=1.0e-12, rtol=0)
    audit.update(
        condition=float(eig[-1] / eig[0]),
        residual=residual,
        scale=float(v.norm()),
        source=float(d.sum(0).norm()),
        distance=float(perturbation.sum(0).norm()),
        prior=before,
        posterior=after,
    )
    return reduced, adjusted, audit


def render(row, coords):
    """Require exact graph derivatives of the chosen candidate at the exported geometry."""
    table = dict(row, frames=frames.project(row, np.asarray(coords)))
    audit = graph_axes.graph_table({"template": table}, np.asarray(coords), "graph")
    checked(not audit["projected"], "Rigid fallback")
    return table
