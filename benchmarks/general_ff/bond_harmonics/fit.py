"""Identifiability and a single linear calibration of proper torsion residuals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from bond_harmonics import head, inputs
from intra_scale import plan
from torsion_scan import common as c

PENALTY = 1.0e-3
ORDERS = np.array([1.0, 2.0, 3.0])


def design(info, spec):
    """Derivative along a rigid bond rotation. Reversing the whole path preserves its sign."""
    x = np.asarray(info["xyz"])
    angles = np.stack([c.angle(x, p + 1) for p in spec.atoms], 1)
    center = sorted(info["path"][1:3])
    rotating = np.all(np.sort(spec.atoms[:, 1:3] + 1, axis=1) == center, axis=1)
    c.require(rotating.any(), "No axis paths")
    # All paths that cross this center increase by the scan increment.
    expected = angles[0] + c.ANGLES[:, None] * rotating[None, :]
    np.testing.assert_allclose(c.wrap(angles - expected), 0.0, atol=1.0e-10, rtol=0.0)
    arg = angles[..., None] * ORDERS
    e = np.einsum("bpn,pnw->bnw", np.cos(arg), spec.features)
    t = np.einsum("bpn,pnw,p->bnw", np.sin(arg) * ORDERS, spec.features, rotating)
    np.testing.assert_allclose((e[25] - e[24]) / (2 * c.H), -t[3], atol=1.0e-7, rtol=0)
    np.testing.assert_allclose(e[:24, 2], np.roll(e[:24, 2], 8, axis=0), atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(t[:24, 2], np.roll(t[:24, 2], 8, axis=0), atol=1.0e-10, rtol=0.0)
    return e[:24] - e[:24].mean(0), t[:24]


def floor(delta):
    """MAE lower bound for adding an arbitrary threefold-periodic function on 24 angles."""
    x = np.asarray(delta)
    c.require(x.shape == (24,) and np.isfinite(x).all(), "Wrong rotation grid")
    triples = x.reshape(3, 8)
    return float(abs(triples - np.median(triples, axis=0)).mean())


def solve(a, b, mode):
    """One FP64 ridge solution by augmented least squares, independently checked by gradient."""
    mask = head.selection(mode)
    n = len(a)
    x = a.reshape(n, 2, *head.SHAPE)[:, :, mask].reshape(2 * n, -1)
    y = b.reshape(2 * n)
    dim = x.shape[1]
    z = np.vstack((x, np.eye(dim) * np.sqrt(n * PENALTY)))
    v = np.r_[y, np.zeros(dim)]
    w, _, rank, _ = np.linalg.lstsq(z, v, rcond=None)
    grad = 2 * ((x.T @ (x @ w - y)) / n + PENALTY * w)
    c.require(rank == dim and abs(grad).max() < 1.0e-10 and np.isfinite(w).all(), "Ridge optimum")
    full = np.zeros(head.SHAPE)
    full[mask] = w
    return full, dict(
        columns=dim,
        rank=int(np.linalg.matrix_rank(x)),
        gradient=float(abs(grad).max()),
        condition=float(np.linalg.cond(z)),
        penalty=float(PENALTY * (w @ w)),
    )


def summary(energy, torque, reference, truth):
    err = energy - reference
    i = int(energy.argmin())
    gap = energy[21] - energy[12]
    return dict(
        energy_mae=float(abs(err).mean()),
        torque_mae=float(abs(torque - truth).mean()),
        minimum_deg=15 * i,
        gap=float(gap),
        barrier=float(np.ptp(energy)),
    )


def sanity(info, spec, e, t):
    probe = np.linspace(-0.35, 0.4, num=np.prod(head.SHAPE)).reshape(head.SHAPE)
    xyz = np.asarray(info["xyz"])
    value, force = head.predict(xyz, spec, probe)
    projected = c.project(info, xyz, force)
    ep = np.einsum("bnw,nw->b", e, probe)
    tp = np.einsum("bnw,nw->b", t, probe)
    h = 1.0e-5
    v = np.random.default_rng(137).normal(size=xyz[:3].shape)
    fp = head.predict(xyz[:3] + h * v, spec, probe)[0]
    fm = head.predict(xyz[:3] - h * v, spec, probe)[0]
    seen = dict(
        energy=float(abs(value[:24] - value[:24].mean() - ep).max()),
        torque=float(abs(projected[:24] - tp).max()),
        net=float(abs(force.sum(1)).max()),
        derivative=float(abs((force[:3] * v).sum((1, 2)) + (fp - fm) / (2 * h)).max()),
        angular=c.diff(value, projected),
    )
    c.require(max(seen.values()) < 1.0e-6, ("Torsion basis mismatch", seen))
    return seen


def calibration(systems, graphs, profiles):
    # No geometry from the validation panel enters the design or response.
    data = {}
    regressors = []
    targets = []
    for k in plan.DEV:
        z = graphs[k.split("-")[0]]
        e, t = design(systems[k], z["spec"])
        check = sanity(systems[k], z["spec"], e, t)
        base = z["base"][k]
        qm = profiles[k]["qm"]
        y = np.array(qm["energy"])
        u = np.array(qm["torque"])
        x = np.array(base["energy"][:24])
        x -= x.mean()
        v = np.array(base["torque"][:24]).reshape(24)
        for got, key in [(x, "energy"), (v, "torque")]:
            np.testing.assert_allclose(got, profiles[k]["P2"][key], atol=1.0e-10, rtol=0.0)
        c.require(y.shape == u.shape == (24,) and abs(y.mean()) < 1.0e-8, "Unexpected response")
        regressors.append(np.stack((e, t / 3), axis=1))
        targets.append(np.column_stack((y - x, (u - v) / 3)))
        data[k] = dict(
            baseline=summary(x, v, y, u),
            reference=summary(y, u, y, u),
            lower=dict(energy=floor(x - y), torque=floor(v - u)),
            checks=check,
        )
    a, b = np.concatenate(regressors), np.concatenate(targets)
    c.require(a.shape == (120, 2, *head.SHAPE) and b.shape == (120, 2), "Wrong calibration set")
    result = {}
    for mode in head.MODES:
        w, record = solve(a, b, mode)
        for k in plan.DEV:
            row = graphs[k.split("-")[0]]
            energy, force = head.predict(systems[k]["xyz"], row["spec"], w)
            tor = c.project(systems[k], systems[k]["xyz"], force)
            x = np.array(row["base"][k]["energy"][:24]) + energy[:24]
            t = np.array(row["base"][k]["torque"][:24]).reshape(24) + tor[:24]
            score = summary(
                x - x.mean(),
                t,
                np.array(profiles[k]["qm"]["energy"]),
                np.array(profiles[k]["qm"]["torque"]),
            )
            if mode == "control":
                for target in ("energy", "torque"):
                    c.require(
                        score[target + "_mae"] + 1.0e-10 >= data[k]["lower"][target],
                        "Violated threefold lower bound",
                    )
            data[k][mode] = score
        result[mode] = dict(weights=w.tolist(), **record)
    return data, result


def run(a):
    torch.set_num_threads(1)
    inputs.verify(a.root)
    proof = c.read(a.root / "evidence/ready.json", a.ready)
    c.require(
        proof["sources"] == inputs.sources() and proof["calibration"] == c.digest(__file__),
        "Changed preflight",
    )
    systems, graphs = inputs.bundle(a.previous, a.existing, a.staged, True)
    _, profiles = plan.load_dev(a.previous)
    rows, heads = calibration(systems, graphs, profiles)
    for k, r in rows.items():
        print(k, r, flush=True)
    out = dict(
        sources=inputs.sources(),
        ready=a.ready,
        calibration=c.digest(__file__),
        penalty=PENALTY,
        points=120,
        rows=rows,
        heads=heads,
    )
    print(c.save(a.root / "records/fit.json", out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "previous", "existing", "staged"):
        p.add_argument(n, type=Path)
    p.add_argument("ready")
    run(p.parse_args())
