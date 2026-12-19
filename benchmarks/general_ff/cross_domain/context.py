"""Static pair-category tables using the frozen 512-wide B8-M context.

The only forward hook is a passive copy at offline export and descriptor staging.
All trainable work is on fixed, packed tensors. Neither the table nor the
projection depends on an instantaneous geometry, coordinate frame or partner id.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

from chemistry import mapped_mol
from nonbonded.descriptors import LIMITS, graph_features
from nonbonded.identity import parse

WIDTH = 512
RANK = 128
CATEGORIES = ("H_c", "H_polar", "C_sp3", "C_other", "N", "O", "halogen", "P_S")
NC = len(CATEGORIES)
TYPER = mp.ff.typifier.SmartsTypifier(
    [
        ("H_c", "[#1;D1]~[#1,#6]"),
        ("H_polar", "[#1;D1]"),
        ("C_sp3", "[#6;^3]"),
        ("C_other", "[#6]"),
        ("N", "[#7]"),
        ("O", "[#8]"),
        ("halogen", "[#9,#17,#35,#53]"),
        ("P_S", "[#15,#16]"),
    ]
)


def category(mol):
    labels = TYPER.typify(mol).atoms["type"]
    return np.fromiter(map(CATEGORIES.index, labels), dtype=np.int32, count=mol.n_atoms)


def hidden(site, model):
    import torch

    from medium.contact_sites import site as evaluate

    store = []
    handle = model.backbone.register_forward_hook(
        lambda _m, _v, x: store.append(x.detach().cpu().numpy().copy())
    )
    try:
        with torch.inference_mode():
            table, drift = evaluate(parse(site["smiles"]), model)
    finally:
        handle.remove()
    if drift > 1e-10 or len(store) != 1 or store[0].shape != (len(table["q"]), 512):
        raise ValueError("Wrong encoder output")
    return table, store[0]


def symmetrize(site, context):
    mol = mapped_mol(site["smiles"])
    groups = mp.core.AtomPartition(mp.perceive.perceive_symmetry_classes(mol))
    s = groups.averaging_matrix()
    c = category(mol)
    if not np.allclose(s @ c, c, atol=1e-12, rtol=0):
        raise ValueError("Equivalent atoms in different categories")
    if context.shape != (len(c), 512) or not np.isfinite(context).all():
        raise ValueError("Bad context")
    return c, s @ context


def projection(train):
    if train.ndim != 2 or train.shape[1] != 512 or train.shape[0] < RANK:
        raise ValueError("Insufficient graph samples")
    center = train.mean(0)
    cov = (train - center).T @ (train - center) / len(train)
    values, vec = np.linalg.eigh(cov)
    order = np.argsort(-values)[:RANK]
    vec = vec[:, order]
    vec *= np.sign(vec[np.argmax(np.abs(vec), axis=0), np.arange(RANK)])
    eigen = values[order]
    if eigen[-1] <= 0:
        raise ValueError("Rank deficiency")
    np.testing.assert_allclose(vec.T @ vec, np.eye(RANK), atol=1e-10, rtol=0)
    proj = vec / np.sqrt(eigen + 0.25)
    return dict(center=center, projection=proj, eigen=eigen, fraction=eigen.sum() / values.sum())


def basis(site, even, transform):
    h, prior = graph_features(site)
    p = (even - transform["center"]) @ transform["projection"]
    latent = 0.1 * np.clip(p, -4.0, 4.0)
    shared = np.concatenate((h, latent), 1)
    # Select one sparse local block for each partner class. The first
    # 64 columns reproduce the original site features exactly.
    context = np.broadcast_to(shared[:, None, :], (len(h), NC, shared.shape[1]))
    extra = (0.5 * h[:, None, None, :40] * np.eye(NC)[None, :, :, None]).reshape(
        len(h), NC, NC * 40
    )
    features = np.concatenate((context, extra), 2)
    if features.shape != (len(h), NC, WIDTH) or not np.isfinite(features).all():
        raise ValueError("Invalid augmented features")
    return features, prior


def parameters(site, context, transform, weights):
    category, even = symmetrize(site, context)
    block, prior = basis(site, even, transform)
    if weights.shape != (WIDTH, 4) or not np.isfinite(weights).all():
        raise ValueError("Different readout")
    fields = prior[:, None, :] * np.exp(np.tanh(block @ weights) * np.asarray(LIMITS))
    if not (fields > 0).all() or not np.isfinite(fields).all():
        raise ValueError("Invalid short range table")
    return category, fields


def pair_sites(left, right):
    a, u = left
    b, v = right
    return u[:, b, :], v[:, a, :].transpose(1, 0, 2)


def interaction(left, right, r):
    a, b = pair_sites(left, right)
    if r.shape[-2:] != a.shape[:2] or a.shape != b.shape:
        raise ValueError("Missing partner lookup")
    t = np.sqrt(a[..., 1] * b[..., 1]) * r
    rep = a[..., 0] * b[..., 0] * (1.0 + t + t * t / 3.0) * np.exp(-t)
    disp = -a[..., 2] * b[..., 2] / (r**6 + (a[..., 3] + b[..., 3]) ** 6)
    return rep.sum((-2, -1)), disp.sum((-2, -1))
