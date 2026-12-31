"""Differentiate snapshots with the energy and direct polarization fields kept distinct."""

from __future__ import annotations

import molpy as mp
import numpy as np
import torch

from native_rank import export, reference
from native_rank.validation import LIMITS, bodies, peak
from native_release import finite
from nonbonded.induction import exclusions


def energy_mask(tables, cross):
    parts = [torch.as_tensor(~exclusions(t)) for t in tables.values()]
    return cross | torch.block_diag(*parts)


def response(x, q, dip, quad, alpha, cross, mask):
    """Polarization identity for -.5 Fp^T H^-1 Fd, with symmetric H.

    Each call independently builds the same Thole matrix from the snapshot.
    Only the permanent source changes. The field for the scalar work (p)
    may include intragroup sources absent from the direct field (d).
    """

    def solve(field):
        return reference.mutual(x, q, dip, quad, alpha, field)

    direct, matrix, residual = solve(cross)
    low = float(torch.linalg.eigvalsh(matrix.detach()).min())
    error = float(residual.detach().abs().max())
    if torch.equal(cross, mask):
        result = direct
    else:
        work, _, res_p = solve(mask)
        both, _, res_b = solve(cross.to(x.dtype) + mask)
        result = 0.5 * (both - direct - work)
        error = max(error, float(res_p.detach().abs().max()), float(res_b.detach().abs().max()))
    if not low > 0 or not error <= 1e-10:
        raise ValueError("Unstable response")
    return result, dict(minimum_eigenvalue=low, residual=error)


def evaluate(params, xyz, *, original=False, grad=True):
    x, short, rigid, q, _, _, cross, alpha, electric = reference.inputs(params, xyz)
    tables = params["molecules"]
    mu, quad = reference.moments(tables, x, original)
    mask = energy_mask(tables, cross) if export.use_amoeba(params["settings"]) else cross
    i, j = torch.nonzero(torch.triu(mask, 1), as_tuple=True)
    perm = reference.permanent(x, q, mu, quad, i, j)
    pol = torch.zeros_like(perm)
    checks = dict(rigid=rigid, distant=int((~cross[i, j]).sum()))
    if alpha is not None:
        pol, details = response(x, q, mu, quad, alpha, cross, mask)
        checks.update(details)
    energy = torch.stack((perm * electric, pol * electric, short), dim=1)
    f = -torch.autograd.grad(energy.sum(), x)[0].numpy() if grad else None
    if not torch.isfinite(energy).all() or (grad and not np.isfinite(f).all()):
        raise ValueError("Nonfinite energy or forces")
    return energy.detach().numpy(), f, checks


def finite_difference(params, x, f):
    n = len(next(iter(params["molecules"].values()))["z"])
    y = x[:n]
    relative, center = mp.op.center_points(y)
    axis = np.array([2.0, -1.0, 3.0]) / np.sqrt(14.0)
    h = 1e-5
    shifted = []
    for step in (h, -h):
        test = x.copy()
        test[0] += axis * step
        shifted.append(test)
        test = x.copy()
        test[:n] += axis * step
        shifted.append(test)
        test = x.copy()
        test[:n] = mp.op.transform_points(relative, mp.op.axis_angle(axis, step), center)
        shifted.append(test)

    def derivative(a, original):
        total, _, _ = evaluate(params, np.stack(a), original=original, grad=False)
        return -np.diff(total.sum(1)[::-1])[0] / (2 * h)

    return dict(
        difference_site=abs(float(f[0] @ axis) - derivative(shifted[0::3], False)),
        difference_translation=abs(
            float(f[:n].sum(0) @ axis) - derivative(shifted[1::3], True)
        ),
        difference_rotation=abs(
            float(np.cross(relative, f[:n]).sum(0) @ axis) - derivative(shifted[2::3], True)
        ),
    )


def compare(params, xyz, force, thermo, steps):
    cfg = params["settings"]
    if xyz.shape != force.shape or len(xyz) != steps + 1 or not np.all(np.isfinite(xyz)):
        raise ValueError("Missing frames")
    # Inspect all internal distances, including intervals between force checks.
    original = np.asarray(params["initial"])
    count = [len(v["z"]) for v in params["molecules"].values()]
    groups = np.repeat(np.arange(len(count)), count)
    i, j = np.triu_indices(len(groups), 1)
    intra = mp.Box(mp.core.Cell.undefined())
    paths = np.column_stack((i, j))
    distances = intra.bond_lengths(xyz, paths)
    native = intra.bond_lengths(original, paths)
    rigid = peak((distances - native)[:, groups[i] == groups[j]])
    limit = finite.distance_limit(params)
    if distances.min() <= 0.45 or distances.max() >= limit or rigid > LIMITS["rigid"]:
        raise ValueError("Rigid geometry or table range failed")
    x, f, t = xyz[::8], force[::8], thermo[::8]
    expected, g, a = evaluate(params, x)
    oriented, g0, b = evaluate(params, x, original=True)
    polar = t[:, 8] if cfg["polarization"] else np.zeros(len(t))
    pieces = np.stack([t[:, 2] - polar, polar, t[:, 3]], axis=1)
    if not cfg["polarization"] and t.shape[1] > 7 and np.any(t[:, 8]):
        raise ValueError("Inactive induction energy is nonzero")
    net, torque = bodies(params, x, f - g0)
    checks = dict(
        energy=peak(t[:, 1] - expected.sum(1)),
        terms=peak(pieces - expected),
        force=peak(f - g),
        model_energy=peak(t[:, 1] - oriented.sum(1)),
        rigid=rigid,
        net=peak(net),
        torque=peak(torque),
        system_force=peak(f.sum(1)),
        system_torque=peak(np.cross(x, f).sum(1)),
        **finite_difference(params, x[0], f[0]),
    )
    if not all(0 <= v <= LIMITS[k] for k, v in checks.items()):
        raise ValueError(("Outside tolerance", checks))
    translation, rotation = bodies(params, x[:1], f[:1])
    return dict(
        checked=len(x),
        frames=len(xyz),
        steps=steps,
        maximum=checks,
        settings=cfg,
        change_internal_force=peak(f - g0),
        origin=pieces[0].tolist(),
        net=translation[0].tolist(),
        torque=rotation[0].tolist(),
        details=dict(native=a, model=b),
        minimum=float(distances.min()),
        maximum_A=float(distances.max()),
    )
