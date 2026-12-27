"""Independent static differentiable correction and rigid many-body identities."""

from __future__ import annotations

import molpy as mp
import numpy as np
import torch

from native_rank.validation import LIMITS, bodies, peak
from rank_cluster import validation
from split_readout.kernel import checked


def correction(request, params, x):
    pairs = {tuple(a["types"]): np.asarray(a["values"]) for a in params["coefficients"]}
    checked(
        set(pairs) == set(request.pairs) and len(pairs) == len(params["coefficients"]),
        "Missing or repeated template block",
    )
    v = torch.as_tensor(x, dtype=torch.float64).requires_grad_(True)
    radii = v.new_tensor([1.45, 1.95, 2.55, 3.4])
    e = v.new_zeros((len(x), 1 if request.arm == "J" else 2))
    count = 0
    for i, j, key, swap in request.blocks():
        w = pairs[key]
        a, b = (j, i) if swap else (i, j)
        left = v[:, request.offsets[a] : request.offsets[a + 1]]
        right = v[:, request.offsets[b] : request.offsets[b + 1]]
        r = torch.linalg.vector_norm(left[:, :, None] - right[:, None], dim=-1)
        checked(
            w.shape == (left.shape[1], right.shape[1], 4, e.shape[-1]),
            "Incompatible coefficient size",
        )
        u = torch.clamp((r - 4.25) / 1.25, 0.0, 1.0)
        cutoff = 1 - 10 * u**3 + 15 * u**4 - 6 * u**5
        values = cutoff[..., None] * radii**12 / (r[..., None] ** 12 + radii**12)
        e = e + torch.einsum("nijk,ijkm->nm", values, v.new_tensor(w))
        count += w.shape[0] * w.shape[1]
    force = -torch.autograd.grad(e.sum(), v)[0]
    return e.detach().numpy(), force.numpy(), count


def differences(request, params, x, force):
    axis = np.array([2.0, -1.0, 3.0]) / np.sqrt(14.0)
    h = 1e-5
    k = request.offsets[1]
    relative, center = mp.op.center_points(x[:k])
    shifts = []
    for step in (h, -h):
        for mode in ("site", "translation", "rotation"):
            z = x.copy()
            if mode == "site":
                z[0] += axis * step
            elif mode == "translation":
                z[:k] += axis * step
            else:
                z[:k] = mp.op.transform_points(relative, mp.op.axis_angle(axis, step), center)
            shifts.append(z)
    shifted = np.stack(shifts)
    base = validation.evaluate(params, shifted, original=True, grad=False)[0]
    extra = correction(request, params, shifted)[0]
    energies = base.sum(1) + extra.sum(1)
    deriv = (energies[3:] - energies[:3]) / (2 * h)
    target = np.stack((force[0], force[:k].sum(0), np.cross(relative, force[:k]).sum(0))) @ axis
    return dict(
        zip(
            ("difference_site", "difference_translation", "difference_rotation"),
            map(float, abs(target - deriv)),
            strict=True,
        )
    )


def compare(request, params, x, f, t):
    np.testing.assert_allclose(x[0], params["initial"], rtol=0, atol=1e-10)
    e, h, n = correction(request, params, x)
    base, grad, details = validation.evaluate(params, x, original=True)
    expected = base.copy()
    expected[:, 2] += e.sum(1)
    model = grad + h
    native = t[:, [7, 8, 3]]
    net, torque = bodies(params, x, f - model)
    maximum = dict(
        energy=peak(t[:, 1] - expected.sum(1)),
        terms=peak(native - expected),
        force=peak(f - model),
        model_energy=peak(t[:, 1] - base.sum(1) - e.sum(1)),
        rigid=details["rigid"],
        net=peak(net),
        torque=peak(torque),
        system_force=peak(f.sum(1)),
        system_torque=peak(np.cross(x, f).sum(1)),
        **differences(request, params, x[0], f[0]),
    )
    checked(
        set(maximum) == set(LIMITS) and all(0 <= v < LIMITS[k] for k, v in maximum.items()),
        ("Exact force discrepancy", maximum),
    )
    fixed = dict(maximum=maximum, details=details)
    check = peak(f.sum(1)), peak(np.cross(x, f).sum(1))
    checked(max(check) < 1e-4, "Inconsistent system force or torque")
    energy = float(t[0, 1])
    interaction = energy - params["interaction"]["reference_pe"]
    vector = request.restore(f[0])
    terms = [float(t[0, 7]), float(t[0, 8]), float(t[0, 3])]
    return dict(
        energy=energy,
        interaction=interaction,
        force=vector.tolist(),
        peak=check,
        terms=terms,
        correction=e[0].tolist(),
        pairs=n,
        controls=fixed,
    )


def symmetry(result, rot):
    abc = result["abc"]
    f = np.asarray(abc["force"])
    swapped = np.concatenate([f[12:16][::-1], f[6:12][::-1], f[:6]])
    errors = {}
    for key, want in (("remap", swapped), ("rotated", f @ rot.T)):
        r = result[key]
        energy = abs(abc["interaction"] - r["interaction"])
        force = peak(np.asarray(r["force"]) - want)
        checked(
            energy < 1e-5 and force < 1e-4, ("Rigid or identity change", key, energy, force)
        )
        errors[key] = dict(energy=energy, force=force)
    return errors


def nonadditive(records, arm):
    vals = [records[k] for k in ("abc", "ab", "bc", "ca")]
    influence = np.array([1.0, -1.0, -1.0, -1.0])
    energy = float(influence @ np.asarray([v["interaction"] for v in vals]))
    induction = float(influence @ np.asarray([v["terms"][1] for v in vals]))
    extra = influence @ np.asarray([v["correction"] for v in vals])
    checked(
        abs(energy - induction) < 1e-5 and peak(extra) < 1e-9, "Non-additive pair corrections"
    )
    if arm != "P":
        checked(
            abs(energy) < 1e-5 and induction == 0, "Polarization is active in a disabled branch"
        )
    return dict(three_body=energy, mutual=induction, correction=extra.tolist())
