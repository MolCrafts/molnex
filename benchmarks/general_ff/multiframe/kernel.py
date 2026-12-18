"""FP64 two-conformer loss on the original pair transfer and atom shift of B8-M."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

NAME = "24A"
METHODS = ("first", "pair", "alternate75", "mbis_pair")
BASES = ("b8m", "r1")
ARMS = tuple(base + "_" + arm for base in BASES for arm in METHODS)
TASKS = ("esp", "dipole")
HEADS = 24
SHAPE = (256, 8, 3)
TOTAL = 4096
REPORT = WARMUP = 128
RATE = 1.0 / 4096
LAST = 1.0 / 262144
CAPS = (2048, 8192, 32768)
TOL = 2.0e-7
PROBE = 0.0005
DIFF = 0.0002
CLIP = 16.0
L2 = 0.0625
MIX = ((1.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.25, 0.75, 0.0), (0.0, 0.5, 0.5)) * 2
LIMITS = {"real": ((0.98,) * 8, (0.75,) * 8), "attainable": ((0.15,) * 8, (0.15,) * 8)}
TINY_IDS = (542, 837, 1863)


class Batch(NamedTuple):
    nodes: torch.Tensor
    edges: torch.Tensor
    base: torch.Tensor
    bonds: torch.Tensor
    lookup: torch.Tensor
    props: torch.Tensor
    graph: torch.Tensor
    contact: torch.Tensor
    gram: torch.Tensor
    xyz: torch.Tensor
    origin: torch.Tensor
    linear: torch.Tensor
    zero: torch.Tensor
    dipole: torch.Tensor


def charges(w, fixed, batch):
    # A separate 512 + 256 coefficients per arm. The rows of the two frozen
    # backbones are shared by the four supervision choices based on each one.
    theta = (w + fixed[0]).permute(1, 2, 0).reshape(2, 4, 768).transpose(1, 2)
    atom = torch.bmm(batch.nodes, theta[:, :512]).transpose(0, 1).reshape(-1, 8)
    directed = torch.bmm(batch.edges, theta[:, 512:]).transpose(0, 1).reshape(-1, 8)
    i, j = batch.bonds.unbind(0)
    owner, sym = batch.lookup.unbind(0)
    transfer = batch.base + 0.125 * torch.tanh(directed)
    local = batch.props[:, :1].expand(-1, 8).index_add(0, j, transfer).index_add(0, i, -transfer)
    shift = 0.015 * torch.tanh(atom)
    acc = w.new_zeros((batch.graph.size(0), 8)).index_add(0, owner, shift)
    q = local + shift - (acc * batch.graph[:, :1])[owner]
    grouped = torch.zeros_like(q).index_add(0, sym, q)
    return grouped[sym] * batch.props[:, 1, None]


def forward(w, fixed, batch):
    dq = charges(w, fixed, batch) - batch.origin
    owner = batch.lookup[0]
    i, j = batch.contact.unbind(0)
    # q = q0 + dq. Centre the Gram form on the unmodified model to avoid
    # subtracting large quadratic, affine and constant terms in the hot path.
    gdq = dq.new_zeros((dq.size(0), 8, 2)).index_add(0, i, dq[j, :, None] * batch.gram[:, None, :])
    curvature = torch.cat((gdq, gdq[:, :, :1]), 2)
    linear = dq[:, :, None] * (curvature + batch.linear)
    esp = torch.index_add(batch.zero, 0, owner, linear)
    xyz = torch.cat((batch.xyz, batch.xyz[:, :1]), 1)
    mu = torch.index_add(batch.dipole, 0, owner, dq[:, :, None, None] * xyz[:, None])
    return torch.stack((esp, mu.square().sum(-1)), -1) * batch.graph[:, 2, None, None, None]


def objective(w, fixed, batch):
    metrics = forward(w, fixed, batch)
    mass = batch.graph[:, 1, None, None] * fixed[1]
    esp = ((torch.sqrt(0.25 + metrics[:, :, :, 0]) - 0.5) * mass).sum((0, 2))
    dipole = ((torch.sqrt(0.01 + metrics[:, :, :, 1]) - 0.1) * mass).sum((0, 2))
    value = esp + 3.0 * dipole + L2 * w.square().sum((0, 2))
    return value.sum(), torch.stack((value, esp, dipole))


def predict(w, fixed, batch):
    return forward(w, fixed, batch)


def check_smoke(record):
    origin = np.array([record["initial"][k]["score"] for k in ARMS])
    tail = np.array([record["smoke"][-1]["validation"][k]["score"] for k in ARMS])
    progress = np.array([v["loss"] for v in record["smoke"]])
    if not (
        np.isfinite([origin, tail]).all()
        and (tail[np.arange(8) % 4 != 0] < origin[np.arange(8) % 4 != 0]).any()
        and np.all(abs(progress[0] - progress[1]) > 1.0e-10)
    ):
        raise ValueError("Missing learning signal")
