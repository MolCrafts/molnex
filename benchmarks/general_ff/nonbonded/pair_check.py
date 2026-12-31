"""Independent FP64 derivative and energy checks of the two finite dimer potentials."""

from __future__ import annotations

import numpy as np
import torch

from molpot.potentials.elec.slater import slater_overlap, slater_potential
from nonbonded.induction import ELECTRIC, THOLE, masks, mutual_reference
from nonbonded.pair_export import CUT, INNER, REAL, TAPER, cross_inputs, pair_value


def energy(x, a, b, alpha, direct, energy_mask):
    """Raw potential including any same-group permanent energy."""
    n = a.shape[0]
    m = x.shape[1]
    batch = x.shape[0]
    k = ELECTRIC if alpha is not None else REAL
    delta = x[:, :, None] - x[:, None, :]
    eye = torch.eye(m, dtype=x.dtype, device=x.device)
    distance = torch.sqrt(delta.square().sum(-1) + eye)
    r = distance[:, :n, n:]
    qa, ca, ka, aa, ba, da, ra = a.unbind(-1)
    qb, cb, kb, ab, bb, db, rb = b.unbind(-1)
    va, vb = qa - ca, qb - cb
    cp = (
        (ca * cb - qa * qb) / r
        + va * cb * slater_potential(r, ka)[0]
        + ca * vb * slater_potential(r, kb)[0]
        + va * vb * slater_overlap(r, ka, kb)
    )
    t = torch.sqrt(ba * bb) * r
    rep = aa * ab * torch.exp(-t) * (1.0 + t + t.square() / 3.0)
    disp = -da * db / (r.pow(6) + (ra + rb).pow(6))
    u = torch.clamp((r - TAPER) / (CUT - TAPER), 0.0, 1.0)
    switch = 1.0 - u.pow(3) * (10.0 + u * (-15.0 + 6.0 * u))
    cross = ((k * cp + rep + disp) * switch).sum((1, 2))

    q = torch.cat((a[:, 0, 0], b[0, :, 0]))
    point = (0.5 * k) * (q[None, :] * q[:, None] * energy_mask / distance).sum((1, 2))
    polar = torch.zeros_like(cross)
    if alpha is not None:
        # Unscaled dipoles. An independently constructed symmetric linear
        # system differentiates both the permanent fields and dipole coupling.
        v = THOLE * distance.pow(3) / torch.sqrt(alpha[:, None] * alpha[None, :])
        f3 = -torch.expm1(-v) / distance.pow(3) * (1.0 - eye)
        f5 = 3.0 * (1.0 - (1.0 + v) * torch.exp(-v)) / distance.pow(5)
        tmat = (f3 + eye / alpha)[..., None, None] * torch.eye(3, dtype=x.dtype, device=x.device)
        tmat = tmat - f5[..., None, None] * delta[..., None, :] * delta[..., :, None]
        h = tmat.transpose(2, 3).reshape(batch, 3 * m, 3 * m)
        e = delta * (f3 * q[None, :])[..., None]
        fd = (e * direct[..., None]).sum(2).reshape(batch, 3 * m, 1)
        fp = (e * energy_mask[..., None]).sum(2).reshape(batch, 3 * m, 1)
        mu = torch.linalg.solve(h, fd)
        polar = -0.5 * k * (mu * fp).sum((1, 2))
    return torch.stack((point, polar, cross), dim=1)


def inputs(x, a, b):
    sa, sb = cross_inputs(a, b)
    if ("alpha" in a) != ("alpha" in b):
        raise ValueError("Mismatched modes")
    ka, kb = sa[..., 2], sb[..., 2]
    if np.any((ka != kb) & (np.abs(ka - kb) < 0.0005 * (ka + kb))):
        raise ValueError("Exponent mismatch on torch reference")
    d, e = masks(a, b)
    pol = None
    if "alpha" in a:
        pol = torch.tensor(a["alpha"] + b["alpha"], dtype=torch.double)
        if a["thole"] != THOLE or b["thole"] != THOLE:
            raise ValueError("Wrong Thole model")
    return (
        torch.tensor(x, dtype=torch.double, requires_grad=True),
        torch.from_numpy(sa),
        torch.from_numpy(sb),
        pol,
        torch.from_numpy(d),
        torch.from_numpy(e if pol is not None else d),
    )


def gradients(x, a, b, graph_check=False):
    args = inputs(x, a, b)
    parts = energy(*args)
    force = -torch.autograd.grad(parts.sum(), args[0])[0].detach().numpy()
    if graph_check:
        small = (args[0][:1].detach().requires_grad_(True), *args[1:])
        report = torch._dynamo.explain(energy)(*small)
        if report.graph_count != 1 or report.graph_break_count != 0:
            raise ValueError(report.break_reasons)
        compiled = torch.compile(energy, fullgraph=True, backend="eager")(*small)
        torch.testing.assert_close(compiled, parts[:1], rtol=0, atol=1e-9)
        torch.testing.assert_close(
            -torch.autograd.grad(compiled.sum(), small[0])[0],
            torch.from_numpy(force[:1]),
            rtol=0,
            atol=1e-8,
        )
    return parts.detach().numpy(), force


def independent(x, a, b):
    """Independent complex-series correction plus dense NumPy dipole solve."""
    n = len(a["q"])
    direct, e = masks(a, b)
    on = "alpha" in a
    k = ELECTRIC if on else REAL
    mask = e if on else direct
    i, j = np.nonzero(np.triu(mask, 1))
    r = np.linalg.norm(x[:, i] - x[:, j], axis=-1)
    q = np.asarray(a["q"] + b["q"])
    v = k * ((q[i] * q[j]) / r).sum(1)
    left, right = cross_inputs(a, b)
    for u in range(n):
        for w in range(n, n + len(b["q"])):
            sa, sb = left[u, w - n], right[u, w - n]
            d = np.linalg.norm(x[:, u] - x[:, w], axis=-1)
            v += pair_value(d, sa, sb, k)[0]
    if on:
        pol = np.asarray(a["alpha"] + b["alpha"])
        v += np.asarray([mutual_reference(frame, q, pol, direct, e)[0] for frame in x])
    return v


def differences(x, a, b, h=3e-5):
    n = x.shape[1]
    basis = h * np.eye(3 * n).reshape(3 * n, n, 3)

    def values(scale):
        return independent((x[:, None] + scale * basis).reshape(-1, n, 3), a, b).reshape(x.shape)

    return (values(2) - 8 * values(1) + 8 * values(-1) - values(-2)) / (12 * h)


def peak(x):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite diagnostic")
    return float(np.max(np.abs(x)))


def check(p, x, f, thermo, graph_check):
    a, b = [p["molecules"][k] for k in ("left", "right")]
    np.testing.assert_allclose(p["initial"], x[0], atol=1e-10, rtol=0)
    n = len(a["z"])
    i, j = np.triu_indices(len(x[0]), 1)
    dist = np.linalg.norm(x[:, i] - x[:, j], axis=-1)
    if dist.max() >= CUT or dist.min() <= INNER:
        raise ValueError("Trajectory left verified domain")
    internal = (i < n) == (j < n)
    same = dist[:, internal]
    parts, force = gradients(x, a, b, graph_check)
    native_ind = thermo[:, 8] if p["polarization"] else np.zeros(len(x))
    native_perm = thermo[:, 2] - native_ind
    subset = np.unique([0, len(x) // 2, len(x) - 1])
    fd = differences(x[subset], a, b)
    pe = parts.sum(1)
    point = np.asarray(a["q"])[:, None] * np.asarray(b["q"])[None, :]
    cross = np.linalg.norm(x[:, :n, None] - x[:, None, n:], axis=-1)
    bare = (ELECTRIC if p["polarization"] else REAL) * (point / cross).sum((1, 2))
    metrics = dict(
        energy=peak(pe - thermo[:, 1]),
        force=peak(force - f),
        direct=peak(independent(x[subset], a, b) - pe[subset]),
        diff_force=peak(fd - force[subset]),
        engine_diff=peak(fd - f[subset]),
        point=peak(native_perm - parts[:, 0]),
        induction=peak(native_ind - parts[:, 1]),
        short_range=peak(thermo[:, 3] - parts[:, 2]),
        offset=peak(native_perm - bare - p["bare_internal"]),
        net=peak(f.sum(1)),
        torque=peak(np.cross(x, f).sum(1)),
        reference_net=peak(force.sum(1)),
        rigidity=peak(same - same[:1]),
        drift=peak(thermo[:, 6] - thermo[0, 6]),
    )
    return dict(
        metrics=metrics,
        steps=len(x) - 1,
        checks=len(subset),
        initial=float(pe[0] - p["bare_internal"]),
        max_force=peak(force),
        minimum=float(cross.min()),
        maximum=float(cross.max()),
        graph=graph_check,
    )
