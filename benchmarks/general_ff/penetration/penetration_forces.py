"""Check static native forces using autograd and stable independent central differences."""

from __future__ import annotations

import numpy as np
import torch

from spherical import cross_distances, valence_delta


def energy(frames, a, b, on):
    n = len(a["q_e"])
    d = cross_distances(frames, n)
    qa = np.array(a["q_e"])[:, None]
    qb = np.array(b["q_e"])[None, :]
    value = qa * qb
    if on:
        ca = np.array(a["core_e"])[:, None]
        cb = np.array(b["core_e"])[None, :]
        ka = np.array(a["exponent_inv_A"])[:, None]
        kb = np.array(b["exponent_inv_A"])[None, :]
        value = value + valence_delta(d, (ca, ca - qa, ka), (cb, cb - qb, kb))
    return (332.063713 if on else 332.06371) * (value / d).sum((1, 2))


def gradients(frames, a, b, on):
    x = torch.tensor(frames, dtype=torch.double, requires_grad=True)
    n = len(a["q_e"])
    r = torch.linalg.vector_norm(x[:, :n, None] - x[:, None, n:], dim=-1)
    qa = x.new_tensor(a["q_e"])[:, None]
    qb = x.new_tensor(b["q_e"])[None, :]
    if on:
        # Load the independent repository implementation only on the cloud path.
        from molpot.potentials.elec.slater import slater_overlap, slater_potential

        ca = x.new_tensor(a["core_e"])[:, None]
        cb = x.new_tensor(b["core_e"])[None, :]
        ka = x.new_tensor(a["exponent_inv_A"])[:, None]
        kb = x.new_tensor(b["exponent_inv_A"])[None, :]
        if ((ka != kb) & ((ka - kb).abs() < 0.001 * (ka + kb) / 2)).any():
            raise ValueError("Inconsistent exponent grid")
        pa = qa - ca
        pb = qb - cb
        v = (
            ca * cb / r
            + pa * cb * slater_potential(r, ka)[0]
            + ca * pb * slater_potential(r, kb)[0]
            + pa * pb * slater_overlap(r, ka, kb)
        )
        e = 332.063713 * v.sum((1, 2))
    else:
        e = 332.06371 * (qa * qb / r).sum((1, 2))
    force = -torch.autograd.grad(e.sum(), x)[0].detach().numpy()
    if not np.isfinite(force).all() or not np.max(abs(force.sum(1))) < 1e-8:
        raise ValueError("Invalid total force")
    return e.detach().numpy(), force


def check(frames, a, b, on, pe, forces):
    ref = energy(frames, a, b, on)
    auto, f = gradients(frames, a, b, on)
    # Check all Cartesian components of the most compressed approach of each orientation.
    fixed = np.asarray(frames)[::6]
    step = 1e-5
    disp = step * np.eye(fixed[0].size).reshape(-1, *fixed.shape[1:])

    def displaced(delta):
        batch = fixed[:, None] + delta
        return energy(batch.reshape(-1, *fixed.shape[1:]), a, b, on).reshape(fixed.shape)

    fd = (displaced(-disp) - displaced(disp)) / (2 * step)
    swapped = np.roll(frames, -len(a["q_e"]), axis=1)
    vals = dict(
        energy=np.max(abs(pe - ref)),
        force=np.max(abs(forces - f)),
        two_forms=np.max(abs(auto - ref)),
        finite_difference=np.max(abs(fd - f[::6])),
        reverse=np.max(abs(energy(swapped, b, a, on) - ref)),
    )
    if (
        not np.isfinite(list(vals.values())).all()
        or max(vals["energy"], vals["two_forms"]) > 1e-5
        or max(vals["force"], vals["finite_difference"]) > 1e-4
        or vals["reverse"] > 1e-8
    ):
        raise ValueError(vals)
    return {k: float(v) for k, v in vals.items()}
