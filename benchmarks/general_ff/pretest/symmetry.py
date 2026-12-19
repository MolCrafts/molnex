"""Opt-in FP64 evaluation of the frozen R137 encoder on MolPy equivalence classes.

A representative is valid only if every member has the same features and the
same multiset of incoming (source class, edge features). Layer normalization,
pointwise transforms and neighbor means then preserve equality by induction.
The result can differ at roundoff scale because GEMM shapes and summation order
change. Keep the physical bonds for charge conservation and the original graph
for valence prediction. No molecule or tensor is cached across batches.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn import functional as F

# Small CPU batches or few duplicates may cost more to plan than they save.
MIN_ATOMS = 12


@dataclass
class _Counts:
    graphs: int = 0
    blocks: int = 0
    reduced_blocks: int = 0
    small_blocks: int = 0
    low_symmetry_blocks: int = 0
    incompatible_blocks: int = 0
    atoms: int = 0
    encoded_atoms: int = 0
    directed_edges: int = 0
    message_edges: int = 0
    bonds: int = 0
    transfer_bonds: int = 0


@dataclass(frozen=True)
class _Plan:
    # One node per class and incoming messages for one representative per class.
    node: torch.Tensor
    cues: torch.Tensor
    degree: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    message_edge: torch.Tensor
    # One oriented endpoint pair per distinct transfer, keeping the edge type.
    left: torch.Tensor
    right: torch.Tensor
    edge: torch.Tensor
    # Expansion indices in the original atom and bond order.
    atoms: torch.Tensor
    bonds: torch.Tensor


def _index(array):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.int64))


def _plan(g, rep, classes):
    """Check the supplied MolPy partition without recomputing chemical classes."""
    first = rep[classes]
    for tensor in (g.node, g.cues, g.degree):
        array = tensor.numpy()
        if not np.array_equal(array, array[first]):
            return None

    # Use complete row bytes as keys, with no probabilistic hashing or tolerance.
    edge = np.ascontiguousarray(g.edge.numpy())
    keys = edge.view(np.dtype((np.void, edge.strides[0]))).ravel()
    types, codes = np.unique(keys, return_inverse=True)
    codes = codes.ravel()
    source, target = g.source.numpy(), g.target.numpy()
    degree = np.bincount(target, minlength=len(first))
    if not np.array_equal(degree, g.degree.numpy().ravel()):
        return None
    # AtomBatch packs both directions in physical bond order. After sorting
    # by target and message, compare every neighbor to its representative's
    # corresponding neighbor, including repeated messages and their counts.
    message = classes[source] * len(types) + np.tile(codes, 2)
    sorted_messages = message[np.lexsort((message, target))]
    start = np.cumsum(degree) - degree
    reference = np.arange(len(message)) + np.repeat(start[first] - start, degree)
    if not np.array_equal(sorted_messages, sorted_messages[reference]):
        return None

    keep = first[target] == target
    incoming = np.flatnonzero(keep) % len(edge)
    left, right = classes[g.left.numpy()], classes[g.right.numpy()]
    bond = (left * len(rep) + right) * len(types) + codes
    _, select, expand = np.unique(bond, return_index=True, return_inverse=True)
    nodes = _index(rep)
    return _Plan(
        node=g.node.index_select(0, nodes),
        cues=g.cues.index_select(0, nodes),
        degree=g.degree.index_select(0, nodes),
        source=_index(classes[source[keep]]),
        target=_index(classes[target[keep]]),
        message_edge=g.edge.index_select(0, _index(incoming)),
        left=_index(left[select]),
        right=_index(right[select]),
        edge=g.edge.index_select(0, _index(select)),
        atoms=_index(classes),
        bonds=_index(expand.ravel()),
    )


def _local(net, plan, batched):
    """Keep each schedule's own GEMM and addition order before the FP32 readout."""
    h = F.silu(net.node(plan.node[:, net.columns]))
    for layer in net.layers:
        y = layer.norm.norm(h)
        if batched:
            atom, edge = layer.message.weight.split((y.shape[1], plan.message_edge.shape[1]), dim=1)
            sent = F.linear(y, atom, layer.message.bias).index_select(0, plan.source)
            # Fusing this addition with the matrix product moved one feature
            # across an FP32 midpoint on the TorsionScan-42 development panel.
            sent.add_(F.linear(plan.message_edge, edge))
        else:
            sent = layer.message(torch.cat((y.index_select(0, plan.source), plan.message_edge), 1))
        total = torch.zeros_like(h).index_add_(0, plan.target, F.silu(sent, inplace=True))
        h.add_(F.silu(layer.mix(torch.cat((y, total.div_(plan.degree)), 1)), inplace=True))
    return net.final.norm(h)


class Reduced:
    """Wrap a frozen PointEncoder for compiler._graphs, leaving the original untouched.

    stats() counts actual work since construction or reset(), including unreduced
    sites and bonds on fallback. One instance belongs to one inference worker.
    The batched flag controls message and transfer arithmetic on every path.
    """

    def __init__(self, net):
        if net.node.weight.dtype != torch.float64 or net.node.weight.device.type != "cpu":
            raise ValueError("Expected an FP64 CPU point encoder")
        self.net = net
        self.elements = net.elements
        self.size = net.size
        self.reset()

    def reset(self):
        self._counts = _Counts()

    def stats(self):
        return asdict(self._counts)

    @torch.inference_mode()
    def __call__(self, g, *, batched=False):
        from molzoo.general_ff import encoder

        c = self._counts
        atoms, bonds = len(g.node), len(g.edge)
        c.blocks += 1
        c.graphs += len(g.sizes)
        c.atoms += atoms
        c.directed_edges += len(g.source)
        c.bonds += bonds
        plan = None
        if atoms < MIN_ATOMS:
            c.small_blocks += 1
        else:
            _, rep, inverse = np.unique(
                g.equivalent.numpy(), return_index=True, return_inverse=True
            )
            saved = atoms - len(rep)
            if saved < 4 or 10 * saved < atoms:
                c.low_symmetry_blocks += 1
            else:
                plan = _plan(g, rep, inverse.ravel())
                if plan is None:
                    c.incompatible_blocks += 1
        if plan is None:
            c.encoded_atoms += atoms
            c.message_edges += len(g.source)
            c.transfer_bonds += bonds
            return self.net(g, batched=batched)

        c.reduced_blocks += 1
        c.encoded_atoms += len(plan.node)
        c.message_edges += len(plan.source)
        c.transfer_bonds += len(plan.edge)
        h = _local(self.net, plan, batched)
        b = self.net.context_state(plan, h)
        _, step = self.net.transfers(plan, h, b, batched=batched)
        # Expand transfers before applying opposite signs to their physical
        # endpoints. A representative can occur in several differently oriented bonds.
        q = encoder.charges(g, step.index_select(0, plan.bonds))
        values = torch.cat((q, h.index_select(0, plan.atoms), b.index_select(0, plan.atoms)), 1)
        return encoder.group_mean(g, values)


def parameterizer(release, *, atom_limit=1024, batched=False):
    """Opt-in experimental in-memory compiler. The release remains read-only."""
    from pathlib import Path

    from molzoo.general_ff import Parameterizer, assets

    class Candidate(assets.Models):
        def encoder(self, elements):
            net = super().encoder(elements)
            if not hasattr(self, "trial") or self.trial.net is not net:
                self.trial = Reduced(net)
            return self.trial

    class Session(Parameterizer):
        def build_many(self, request, targets, *, calibration=None):
            outputs = super().build_many(request, targets, calibration=calibration)
            for table in outputs.values():
                table["experimental"] = True
                table["encoder_schedule"] = "molpy-representatives"
            return outputs

    root = Path(release).resolve(strict=True)
    session = Session(root, atom_limit=atom_limit, batched=batched)
    session._models = Candidate(root)
    return session
