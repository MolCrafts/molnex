"""Evaluate exact local-frame torques on all validated graphs and analytic probes."""

from __future__ import annotations

import argparse
import ctypes as ct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import axes
from field_response import common as c
from graph_frame import build
from medium_contacts import panel
from native_quadrupole import compile_sites

SOURCE = "7065e7c020ca93b5f3503596d5ce1bf7665bb9827b71ed04669e4d6df20afd45"
BINARY = "99a28c02d7fb0bf8ffc2a5c1d89b91431f0e36fbbd10dd1ac0fab6f0f3e4a157"
KINDS = {axes.PAIR: 6, axes.LINE: 7, axes.NORMAL: 8, axes.THREE: 9}
require = build.require


def library(work):
    work.mkdir()
    target = work / "probe.so"
    code = Path(__file__).with_name("probe.cpp")
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(code),
            "-o",
            str(target),
        ],
        check=True,
    )
    fn = ct.CDLL(str(target)).frame_and_forces
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int, array, array, array, array]
    fn.restype = ct.c_int

    def call(kind, x, t):
        a = np.ascontiguousarray(x, dtype=float)
        b = np.ascontiguousarray(t, dtype=float)
        require(a.shape == (4, 3) and b.shape == (3,), "Invalid probe dimensions")
        rot = np.empty((3, 3))
        force = np.empty_like(a)
        if not fn(KINDS[kind], a, b, rot, force):
            raise ValueError("Undefined frame")
        return rot, force

    return call, dict(probe=c.digest(code), object=c.digest(target), header=c.digest(build.HEADER))


def original(kind, points, coeff, h, g):
    x = torch.tensor(points, requires_grad=True, dtype=torch.float64)
    recipe = torch.tensor(
        [[kind, 1, 2, 0 if kind == axes.LINE else 3], *[[0, i, i, i] for i in range(1, 4)]]
    )
    coef = torch.zeros((4, 5), dtype=x.dtype)
    coef[0] = x.new_tensor(coeff)
    m, q = axes.moments(coef, *axes.basis(x, recipe))
    value = m[0] @ x.new_tensor(h) + (q[0] * x.new_tensor(g)).sum()
    work = torch.autograd.grad(value, x)[0]
    return m[0].detach().numpy(), q[0].detach().numpy(), work.numpy()


def rotate(frame, kind, coeff):
    _, mz, zz, delta, _ = coeff
    if kind in (axes.LINE, axes.NORMAL):
        mz = 0.0
    if kind != axes.PAIR:
        delta = 0.0
    local = np.diag([-zz / 3 + delta, -zz / 3 - delta, 2 * zz / 3])
    return mz * frame[2], frame.T @ local @ frame


def one(fn, kind, x, coeff, rng):
    h = rng.normal(size=3)
    a = rng.normal(size=(3, 3))
    g = (a + a.T) / 2
    mu, quad, expected = original(kind, x, coeff, h, g)
    torque = np.cross(mu, h) + 2 * np.cross(quad.T, g.T).sum(0)
    rotation, forces = fn(kind, x, torque)
    m, t = rotate(rotation, kind, coeff)
    diff = {}

    def check(name, d, limit=1.0e-9):
        e = float(np.max(np.abs(d)))
        require(e < limit, (kind, name, e))
        diff[name] = e

    check("dipole", mu - m)
    check("quadrupole", quad - t)
    check("ad", expected - forces)
    check("net", forces.sum(0))
    check("moment", np.cross(x, forces).sum(0) - torque)
    check("orthogonality", rotation @ rotation.T - np.eye(3))
    check("handedness", np.linalg.det(rotation) - 1.0)
    p = np.array([0, 1, 3, 2] if kind == axes.PAIR else [0, 2, 1, 3])
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    z, y = fn(kind, x[p] @ q + rng.normal(size=3), torque @ q)
    u, v = rotate(z, kind, coeff)
    check(
        "exchange_rotation",
        np.r_[(u - m @ q).ravel(), (v - q.T @ t @ q).ravel(), (y - forces[p] @ q).ravel()],
    )

    def work(trial):
        w, _ = fn(kind, trial, torque)
        m, t = rotate(w, kind, coeff)
        return m @ h + np.sum(t * g)

    d = 2.0e-5
    fd = np.empty_like(x)
    for i, j in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[i, j] = d
        fd[i, j] = (
            8 * (work(x + step) - work(x - step)) - (work(x + 2 * step) - work(x - 2 * step))
        ) / (12 * d)
    check("difference", forces - fd, 1.0e-7)
    return diff


def peak(cases):
    return {key: max(row[key] for row in cases) for key in cases[0]}


def run(a):
    info = c.read(a.root / "records/build.json", BINARY)
    require(
        info["header"] == c.digest(build.HEADER)
        and info["program"] == c.digest(build.__file__)
        and c.digest(a.root / "evidence/spec.md") == info["spec"] == build.SPEC,
        "Modified builds",
    )
    fn, probe = library(a.work)
    rng = np.random.default_rng(115)
    ignore = 0
    fake = {}
    for k in KINDS:
        samples = []
        for _ in range(20):
            x = rng.normal(size=(4, 3))
            samples.append(one(fn, k, x, rng.normal(size=5), rng))
        for i in range(2):
            bad = (
                np.zeros((4, 3))
                if i == 0
                else np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
            )
            if i == 1 and k == axes.THREE:
                bad = np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [-0.5, 3**0.5 / 2, 0.0],
                        [-0.5, -(3**0.5) / 2, 0.0],
                    ]
                )
            try:
                fn(k, bad, np.ones(3))
            except ValueError:
                ignore += 1
            else:
                raise ValueError("Accepted a singular frame")
        fake[str(k)] = peak(samples)
    print("constructed", fake)
    doc = panel.inputs(a.contacts)
    records, _ = compile_sites.load(a.prior, SOURCE)
    counts = Counter()
    active = {}
    actual = []
    for name, r in records.items():
        d = r["parent"]
        x = np.asarray(doc["monomers"][name]["x"])
        require(len(x) == len(d["z"]) and d["z"] == doc["monomers"][name]["z"], "Reordered graph")
        for i, (kind, p, q, u) in enumerate(d["recipe"]):
            counts[kind] += 1
            if kind not in KINDS:
                continue
            test = one(fn, kind, x[[i, p, q, u]], d["coeff"][i], rng)
            actual.append(test)
            active.setdefault(name, []).append(dict(atom=i, kind=kind, errors=test))
    require(
        counts[axes.PAIR] == 169
        and counts[axes.LINE] == 1
        and len(records) == 511
        and len(actual) == 170
        and ignore == 8,
        "Incomplete frame census",
    )
    print(len(active), counts, peak(actual))
    print(
        c.save(
            a.root / "records/kernel.json",
            dict(
                build=BINARY,
                spec=build.SPEC,
                source=SOURCE,
                probe=probe,
                graphs=len(records),
                sites=dict(counts),
                synthetic=fake,
                rejected=ignore,
                actual=active,
                maximum=peak(actual),
                program=c.digest(__file__),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "contacts", "prior", "work"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
