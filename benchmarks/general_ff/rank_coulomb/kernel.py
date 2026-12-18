"""Twelve independent rank-stratified static Coulomb readouts on the same poses."""

from __future__ import annotations

import numpy as np
import torch

from molpot.potentials.elec.slater import slater_overlap

NAME = "72A"
PARTS = ("des", "organic", "medium")
ORDERS = tuple(
    (rank, arm, domain) for rank in range(3) for arm in ("k", "qk") for domain in ("old", "joint")
)
ARMS = tuple(f"r{r}_{k}_{d}" for r, k, d in ORDERS)
TASKS = ("energy", "dipole")
ACTIVE = tuple((int(k == "qk"), 1) for _, k, _ in ORDERS)
HEADS = sum(sum(x) for x in ACTIVE)
SHAPE = (256, len(ARMS), 2)
TOTAL = 8192
REPORT = WARMUP = 256
RATE = 1.0 / 1024
LAST = 1.0 / 65536
CAPS = (32768, 131072, 524288)
TOL = 2.0e-7
PROBE = 0.002
DIFF = 0.0005
CLIP = 16.0
L2 = 0.016
GRID = 0.025
COULOMB = 332.0637132991921
# Pair weights within domains and graph weights within each source are
# normalized separately. The old arms see no medium supervision at all.
PAIR_WEIGHT = np.array(
    [(0.50, 0.50, 0.0) if d == "old" else (0.50, 0.25, 0.25) for r, k, d in ORDERS]
).T
MOMENT_WEIGHT = (
    np.array([(1.0, 0.0) if d == "old" else (0.5, 0.5) for r, k, d in ORDERS]).T
    * np.array(ACTIVE)[:, 0]
)
LIMITS = {
    "des": ((0.25,) * len(ARMS), (0.0,) * len(ARMS)),
    "organic": ((0.30,) * len(ARMS), tuple(0.30 * q for q, _ in ACTIVE)),
    "medium": ((0.30,) * len(ARMS), tuple(0.30 * q for q, _ in ACTIVE)),
}


def table(w, fixed, discrete):
    h, f, owner, graph, base, active, _, _ = fixed
    v = torch.tanh(h @ (w * active).flatten(1)).view(h.size(0), -1, 2)
    dv = v[:, :, 0]
    avg = graph.new_zeros((graph.size(0), len(ARMS))).index_add(0, owner, dv) / graph[:, 0, None]
    q = base + 0.15 * (dv - avg[owner])
    k = f[:, 2, None] * torch.exp(0.20 * v[:, :, 1])
    if discrete:
        k = GRID * torch.round(k / GRID)
    return q, k


def tail(x):
    return (1 + 0.5 * x) * torch.exp(-x)


def energies(q, k, f, packed):
    ids, r, frames, angular = packed
    i, j, g = ids.unbind(0)
    x = r[:, None]
    qa, qb = q[i], q[j]
    a, b = k[i], k[j]
    ca, cb = f[i, 3, None], f[j, 3, None]
    va, vb = ca - qa, cb - qb
    point = qa * qb + va * cb * tail(x * a) + vb * ca * tail(x * b)
    pair = COULOMB * (point / x - va * vb * (1.0 / x - slater_overlap(x, a, b)))
    # The extra permanent terms were precomputed at the baseline R1 charges.
    # The only extra cross terms that change are linear in each charge.
    da = qa - f[i, 0, None]
    db = qb - f[j, 0, None]
    cross = torch.cat(
        (
            torch.zeros_like(qa[:, :4]),
            da[:, 4:8] * angular[:, 0, None] + db[:, 4:8] * angular[:, 1, None],
            da[:, 8:] * angular[:, 2, None] + db[:, 8:] * angular[:, 3, None],
        ),
        dim=1,
    )
    pair = pair + cross
    summed = frames.new_zeros((frames.size(0), len(ARMS))).index_add(0, g, pair)
    return (summed + frames[:, 2:14] - frames[:, 0, None]) * frames[:, 1, None]


def moment(q, fixed):
    _, _, owner, graph, _, _, xyz, mu = fixed
    atoms = q[:, :, None] * xyz[:, None, :]
    return xyz.new_zeros((graph.size(0), len(ARMS), 3)).index_add(0, owner, atoms) - mu


def forward(w, fixed, packed):
    q, k = table(w, fixed, False)
    return energies(q, k, fixed[1], packed)


def objective(w, fixed, packed):
    q, k = table(w, fixed, False)
    diff = energies(q, k, fixed[1], packed)
    energy = ((torch.sqrt(1 + diff.square()) - 1) * packed[2][:, 14:]).sum(0)
    norm2 = moment(q, fixed).square().sum(2)
    mu = ((torch.sqrt(1 + norm2) - 1) * fixed[3][:, 1:]).sum(0)
    losses = energy + 0.25 * mu + L2 * (w * fixed[5]).square().sum((0, 2))
    return losses.sum(), torch.stack((losses, energy, mu))


def predict(w, fixed, packed):
    q, k = table(w, fixed, True)
    return energies(q, k, fixed[1], packed)


def check_smoke(record):
    before = np.array([record["initial"][k]["score"] for k in ARMS])
    after = np.array([record["smoke"][-1]["validation"][k]["score"] for k in ARMS])
    if not np.isfinite([before, after]).all() or np.median(after / before) >= 1.0:
        raise ValueError("Missing improvement in mixed validation")
