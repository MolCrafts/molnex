"""Independent single-frame energy and force audit for a finite native cluster.

Use explicit intermolecular site pairs with no periodic images. This module
only consumes coordinates recorded by a separate dynamics engine.
"""

from __future__ import annotations

import numpy as np
import torch

from native_release import finite
from native_tables import oracle
from nonbonded.induction import ELECTRIC, THOLE, dense, exclusions
from nonbonded.pair_export import CUT, INNER, REAL, TAPER


def components(x, box, ii, jj, a, b, q, direct, mask, alpha, taper=TAPER, cut=CUT):
    delta = x[:, :, None] - x[:, None, :]
    n = x.shape[1]
    eye = torch.eye(n, dtype=x.dtype, device=x.device)
    r = torch.sqrt(delta.square().sum(-1) + eye)
    k = REAL if alpha is None else ELECTRIC
    point = 0.5 * k * (mask * (q[:, None] * q[None, :]) / r).sum((1, 2))
    short = oracle.short(x, box, ii, jj, a, b, electric=k, taper=taper, cut=cut)
    pol = torch.zeros_like(point)
    if alpha is not None:
        u = THOLE * r**3 / torch.sqrt(alpha[:, None] * alpha[None, :])
        f3 = -torch.expm1(-u) / r**3 * (1.0 - eye)
        f5 = 3 * (1.0 - (1.0 + u) * torch.exp(-u)) / r**5
        value = (f3 + eye / alpha)[..., None, None] * torch.eye(3, dtype=x.dtype, device=x.device)
        value = value - f5[..., None, None] * (delta[..., None, :] * delta[..., :, None])
        system = value.transpose(2, 3).reshape(x.shape[0], 3 * n, 3 * n)
        fields = delta * (f3 * q[None, :])[..., None]
        d = (direct[..., None] * fields).sum(2).flatten(1)
        p = (mask[..., None] * fields).sum(2).flatten(1)
        mu = torch.linalg.solve(system, d.unsqueeze(-1)).squeeze(-1)
        pol = -0.5 * k * (mu * p).sum(1)
    return torch.stack((point, pol, short), dim=1)


def reference(params, x, verify):
    molecules = params["molecules"]
    count = [len(t["z"]) for t in molecules.values()]
    if x.shape[1:] != (sum(count), 3) or not np.isfinite(x).all():
        raise ValueError("Inconsistent atom count")
    i, j = np.triu_indices(sum(count), 1)
    dd = np.linalg.norm(x[:, i] - x[:, j], axis=2)
    gas = finite.gas_window(params)
    if gas and len(x) != 1:
        raise ValueError("A gas profile requires an isolated single point")
    taper, cut = gas or (TAPER, CUT)
    if dd.min() <= INNER or dd.max() >= (taper if gas else CUT):
        raise ValueError("Trajectory left finite support")
    ids = np.repeat(np.arange(len(count)), count)
    direct = ids[:, None] != ids[None, :]
    mask = direct.copy()
    internal = ids[i] == ids[j]
    rigid = float(abs(dd[:, internal] - dd[:1, internal]).max())
    polar = params["polarization"]
    alpha = None
    q = np.concatenate([t["q"] for t in molecules.values()])
    if polar:
        alpha = np.concatenate([t["alpha"] for t in molecules.values()])
        for m, t in enumerate(molecules.values()):
            index = np.flatnonzero(ids == m)
            mask[np.ix_(index, index)] = ~exclusions(t)
            if t["thole"] != THOLE:
                raise ValueError("Invalid damping")
    # This independent pair enumerator takes a box. At diameter <14 Å,
    # a 64 Å auxiliary box guarantees that the minimum image is unchanged.
    args, contact = oracle.inputs(
        molecules,
        [dict(name=k, molecule=j) for j, k in enumerate(molecules)],
        64.0,
        x,
        taper=taper,
        cut=cut,
    )
    args = (
        *args,
        torch.from_numpy(q),
        torch.from_numpy(direct),
        torch.from_numpy(mask),
        None if not polar else torch.from_numpy(alpha),
        taper,
        cut,
    )
    energy = components(*args)
    force = -torch.autograd.grad(energy.sum(), args[0])[0]
    if verify:
        test = (args[0].detach().requires_grad_(True), *args[1:])
        h = torch._dynamo.explain(components)(*test)
        if h.graph_count != 1 or h.graph_break_count != 0:
            raise ValueError(h.break_reasons)
        compiled = torch.compile(components, backend="eager", fullgraph=True)(*test)
        torch.testing.assert_close(energy, compiled, atol=1e-9, rtol=0.0)
        torch.testing.assert_close(
            force, -torch.autograd.grad(compiled.sum(), test[0])[0], atol=1e-8, rtol=0.0
        )
    result = energy.detach().numpy()
    checks = dict(
        rigid_A=rigid,
        contact=contact,
        minimum_A=float(dd.min()),
        maximum_A=float(dd.max()),
        compiled=verify,
    )
    if polar:
        raw = dense(x, q, alpha, direct, mask)
        np.testing.assert_allclose(raw[:, 0], result[:, 1], atol=1e-8, rtol=0.0)
        checks.update(pivot=float(raw[:, 3].min()), residual=float(raw[:, 4].max()))
    else:
        np.testing.assert_array_equal(result[:, 1], 0.0)
    return result, force.numpy(), checks
