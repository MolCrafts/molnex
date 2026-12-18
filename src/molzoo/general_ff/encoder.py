"""Frozen R137 graph context and charge transfer, independent of the training model.

The default path matches the reference order of floating-point operations.
The batched path moves linear atom transforms ahead of edge expansion. No
coordinates, forces or labels are consumed by either path.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from . import chemistry, packing
from .validation import ELEMENTS, require


@dataclass(frozen=True)
class Affine:
    weight: torch.Tensor
    bias: torch.Tensor | None = None

    def __call__(self, x):
        return F.linear(x, self.weight, self.bias)

    def norm(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias)


@dataclass(frozen=True)
class Layer:
    norm: Affine
    message: Affine
    mix: Affine

    def update(self, h, g, both):
        y = self.norm.norm(h)
        if both is None:
            # W [y_i ; e_ij] = W_node y_i + W_edge e_ij. The first product
            # is shared by all outgoing edges of an atom, the second by both
            # directions of a bond. SiLU stays after the addition.
            atom, edge = self.message.weight.split((256, 6), dim=1)
            sent = F.linear(y, atom, self.message.bias).index_select(0, g.source)
            bias = F.linear(g.edge, edge)
            sent.view(2, *bias.shape).add_(bias)
        else:
            sent = self.message(torch.cat((y.index_select(0, g.source), both), 1))
        aggregate = torch.zeros_like(h).index_add_(0, g.target, F.silu(sent))
        return h + F.silu(self.mix(torch.cat((y, aggregate / g.degree), 1)))


class PointEncoder:
    """CPU inference directly on the selected, authenticated FP64 tensors."""

    def __init__(
        self, elements: tuple[int, ...], tensors: dict[str, torch.Tensor], *, with_context=True
    ):
        self.elements = elements
        self.columns = [ELEMENTS.index(z) for z in elements] + list(range(len(ELEMENTS), 24))
        self.size = sum(t.numel() for t in tensors.values())
        state = dict(tensors)

        def affine(prefix, shape, bias=True):
            w = state.pop(prefix + ".weight")
            b = state.pop(prefix + ".bias") if bias else None
            require(
                w.shape == shape and (b is None or b.shape == (shape[0],)),
                "Invalid shape for " + prefix,
            )
            return Affine(w, b)

        self.node = affine("core.encoder.node", (256, len(self.columns)))
        self.layers = tuple(
            Layer(
                affine(f"core.encoder.norm.{i}", (256,)),
                affine(f"core.encoder.message.{i}", (256, 262)),
                affine(f"core.encoder.mix.{i}", (256, 512)),
            )
            for i in range(4)
        )
        self.final = affine("core.encoder.final", (256,))
        self.context = tuple(
            (
                affine(f"layers.{i}.send", (128, 260)),
                affine(f"layers.{i}.receive", (256, 256), False),
            )
            for i in range(2 if with_context else 0)
        )
        self.flow = affine("core.flow.0", (256, 518))
        self.transfer = affine("core.flow.2", (1, 256), False)
        require(not state, "Unexpected encoder tensor")

    def _transfer(self, x, g):
        i, j = x.index_select(0, g.left), x.index_select(0, g.right)
        fwd = self.transfer(F.silu(self.flow(torch.cat((i, j, g.edge), 1))))
        rev = self.transfer(F.silu(self.flow(torch.cat((j, i, g.edge), 1))))
        return (fwd - rev).flatten() * 0.25

    def _transfers(self, h, b, g):
        # The same flow weights apply to both context states. Project the
        # endpoints once per atom and the edge features once per bond.
        x = h if b is None else torch.cat((h, b))
        w_i, w_j, w_e = self.flow.weight.split((256, 256, 6), dim=1)
        left = F.linear(x, w_i).view(-1, len(h), 256)
        right = F.linear(x, w_j).view(-1, len(h), 256)
        edge = F.linear(g.edge, w_e, self.flow.bias)
        fwd = left.index_select(1, g.left) + right.index_select(1, g.right)
        rev = left.index_select(1, g.right) + right.index_select(1, g.left)
        # The last layer is linear and has no bias.
        return self.transfer(F.silu(fwd + edge) - F.silu(rev + edge)).squeeze(-1) * 0.25

    def local_state(self, g: packing.AtomBatch, *, batched: bool) -> torch.Tensor:
        h = F.silu(self.node(g.node[:, self.columns]))
        both = None if batched else torch.cat((g.edge, g.edge))
        for layer in self.layers:
            h = layer.update(h, g, both)
        return self.final.norm(h)

    def context_state(self, g, h):
        require(self.context, "Missing context layers")
        b = h
        for send, receive in self.context:
            x = torch.cat((F.layer_norm(b, (256,)), g.cues), 1)
            u = F.silu(send(x))
            mean = torch.zeros_like(u).index_add_(0, g.target, u.index_select(0, g.source))
            b = b + 0.25 * receive(torch.cat((u, mean / g.degree), 1))
        return b

    def transfers(self, g, h, b=None, *, batched: bool):
        """Return bare bond transfers and, only when requested, effective transfers."""
        if batched:
            transfers = self._transfers(h, b, g)
            base = transfers[0]
            if b is None:
                return base, None
            context = transfers[1]
        else:
            base = self._transfer(h, g)
            if b is None:
                return base, None
            context = self._transfer(b, g)
        return base, base + 0.25 * torch.tanh((context - base) / 0.25)

    @torch.inference_mode()
    def __call__(self, g: packing.AtomBatch, *, batched: bool = False) -> torch.Tensor:
        h = self.local_state(g, batched=batched)
        b = self.context_state(g, h)
        _, step = self.transfers(g, h, b, batched=batched)
        # Equivalent sites share charge and both 256-dimensional states.
        # A single segmented sum replaces the old hooks and two reductions.
        return group_mean(g, torch.cat((charges(g, step), h, b), dim=1))


def charges(g, step):
    """Transfer a signed amount along each bond, conserving every graph's net charge."""
    q = step.new_zeros(len(g.node)).index_add_(0, g.right, step).index_add_(0, g.left, -step)
    return q[:, None]


def group_mean(g, values):
    sums = torch.zeros_like(values).index_add_(0, g.equivalent, values)
    return sums.index_select(0, g.equivalent) / g.count


def encode(
    net: PointEncoder,
    mols: Iterable,
    capacity: int = 1024,
    *,
    batched: bool = False,
    features: Iterable[dict] | None = None,
) -> Iterator[np.ndarray]:
    """Yield independent [atoms, 513] arrays in input order.

    Capacity bounds a block by atom count. A single molecule is never split.
    An optional parallel stream supplies the features already used by graph.build.
    """
    require(type(capacity) is int and capacity >= 1, "Invalid CPU atom limit")
    require(type(batched) is bool, "Invalid batching switch")
    stream = (
        ((mol, chemistry.features(mol)) for mol in mols)
        if features is None
        else zip(mols, features, strict=True)
    )
    molecules, inputs = [], []

    def block():
        packed = packing.atoms(molecules, inputs, net.elements)
        values = net(packed, batched=batched).numpy()
        require(np.isfinite(values).all(), "Nonfinite prior")
        start = 0
        for size in packed.sizes:
            y = values[start : start + size]
            require(abs(y[:, 0].sum()) < 1e-10, "Nonneutral prior")
            yield y.copy()
            start += size

    count = 0
    for mol, f in stream:
        if molecules and count + mol.n_atoms > capacity:
            yield from block()
            molecules.clear()
            inputs.clear()
            count = 0
        molecules.append(mol)
        inputs.append(f)
        count += mol.n_atoms
    if molecules:
        yield from block()
