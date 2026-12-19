"""Direct Cartesian and scalar checks for the packed differential loss."""

from __future__ import annotations

import math

import numpy as np
import torch

from directional_fit import kernel


def reference(self, ids, w):
    a = self.arr

    def as_device(k):
        return torch.as_tensor(a[k][ids], device=w.device)

    c, x, p = as_device("xyz").unbind(-2)
    r = (x - p).norm(dim=-1)
    R = (c - p).norm(dim=-1)
    cos = ((c - x) * (x - p)).sum(-1) / ((c - x).norm(dim=-1) * r)
    species = as_device("element")
    qx, qp = as_device("q").unbind(-1)
    env_x = torch.tanh((qx + 0.14 - 0.04 * species.double()) / 0.08)
    env_p = torch.tanh((qp - 0.02) / 0.04)
    center = 3.45 + 0.20 * species.double()
    err = []
    reg = []
    for j, arm in enumerate(kernel.ARMS):
        kind, n = arm.split("_")
        m = w[:, j]
        A, U, s, v, ax, ap, ux, up = m[species].unbind(-1)
        loss = 0.005 * m[:, :4].square().sum()
        if kind == "graph":
            A = A + (env_x * ax.tanh() + env_p * ap.tanh()) / 2
            U = U + (env_x * ux.tanh() + env_p * up.tanh()) / 2
            loss = loss + 0.05 * m[:, 4:].square().sum()

        def logistic(x):
            return 1 / (1 + torch.exp(-x))

        alpha = 1.0 + 2.6 * logistic(s - 0.5)
        beta = alpha + 0.05 + 1.75 * logistic(v - 1.25)
        rep = 96 * logistic(A - 2.5)[:, None] * torch.exp((2.5 - r) * beta[:, None])
        depth = 96 * logistic(U - 2.5) / (2 * torch.exp(-alpha) - torch.exp(-2 * alpha))
        h = torch.exp((center[:, None] - R) * alpha[:, None])
        angular = depth[:, None] * (h.square() - 2 * h) * cos.clamp_min(0).pow(int(n))
        err.append(as_device("p2") + rep + angular - as_device("qm"))
        reg.append(loss)
    y = torch.stack(err, dim=1)

    def robust(v):
        return torch.sqrt(1 + v * v) - 1

    e = 0.5 * (robust(y[:, :, :10]).mean((0, 2)) + robust(y[:, :, 10:]).mean((0, 2)))
    z = y[:, :, 10:].reshape(len(ids), len(kernel.ARMS), 5, 4)
    d = 0.5 * (
        robust(y[:, :, :5] - y[:, :, 5:10]).mean((0, 2))
        + robust(z[:, :, 4:] - z[:, :, :4]).mean((0, 2, 3))
    )
    total = e + d / 4 + torch.stack(reg)
    return y, torch.stack([total, e, d]), y


def independent(self, ids, w, deploy):
    """Independent scalar operator with no packed features or precomputed distances."""
    weights = w.detach().cpu().numpy()
    truth = deploy.detach().cpu().numpy()
    vals = []
    a = self.arr
    for i in ids:
        e = int(a["element"][i])
        qx, qp = a["q"][i]
        phi = (math.tanh((qx - (-0.14, -0.10)[e]) / 0.08), math.tanh((qp - 0.02) / 0.04))
        current = []
        for j, arm in enumerate(kernel.ARMS):
            u, v, c, b, ux, up, vx, vp = weights[e, j]
            if arm.startswith("graph"):
                u += (phi[0] * math.tanh(ux) + phi[1] * math.tanh(up)) / 2
                v += (phi[0] * math.tanh(vx) + phi[1] * math.tanh(vp)) / 2
            A = 96 / (1 + math.exp(2.5 - u))
            T = 96 / (1 + math.exp(2.5 - v))
            alpha = 1 + 2.6 / (1 + math.exp(0.5 - c))
            beta = alpha + 0.05 + 1.75 / (1 + math.exp(1.25 - b))
            D = T / (2 * math.exp(-alpha) - math.exp(-2 * alpha))
            powers = int(arm.split("_")[1])
            row = []
            for k, (C, X, P) in enumerate(a["xyz"][i]):
                r = math.dist(X, P)
                d = math.dist(C, X)
                R = math.dist(C, P)
                angle = (R * R - r * r - d * d) / (2 * r * d)
                h = math.exp(alpha * ((3.45, 3.65)[e] - R))
                correction = (
                    A * math.exp(beta * (2.5 - r)) + D * (h * h - 2 * h) * max(0.0, angle) ** powers
                )
                row.append(correction + a["p2"][i, k] - a["qm"][i, k])
            current.append(row)
        vals.append(current)
    return float(np.max(np.abs(np.array(vals) - truth)))
