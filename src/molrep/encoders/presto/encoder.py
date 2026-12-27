"""Feature body of the Presto network.

:class:`PrestoEncoder` registers the element table, the element embedding, the
radial frequencies and the :class:`~molrep.encoders.presto.layers.PrestoLayer`
stack. It registers no energy readout and no two-body term — those are the
network's (:class:`molzoo.presto.PrestoPotential`, which subclasses this body
so submodule names stay unprefixed).

The class exposes primitives, not a pipeline: ``node_index`` /
``radial_features`` / ``angular_features`` / ``layer_features`` (and the
:class:`~molrep.encoders.ElementTable` gate). :meth:`PrestoEncoder.forward`
composes them into the encoder contract (per-layer scalar features written
into the batch); :meth:`PrestoEncoder.calibrate` is the one eager method that
sets the layers' feature statistics from a batch.

Inputs are atomic numbers, positions and a cutoff pair list — no covalent
graph. A dead pair is the schema's self-loop displaced by
:func:`molix.schema.dead_pair_shift`: its length is ``10 r_max``, the envelope
is exactly zero there, and since every aggregated pair quantity is a bias-free
linear function of the enveloped basis it contributes exactly nothing (the
prototype used an explicit pair weight instead; spec §6 A1).

Hot-path discipline: no host sync, no data-dependent shape and no branch on a
tensor value in ``forward``; the spec survives only as ``self._spec``, for
provenance.

Reference:
    No publication. Original design; the reference implementation is the
    prototype pinned in ``src/molzoo/specs/presto.md`` §9 (class ``Presto``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase

from molix.schema import PAIR_DIST_CLAMP_MIN
from molrep.embedding.geometry import edge_lengths, edge_vectors
from molrep.encoders.element_table import ElementTable
from molrep.encoders.presto.layers import PrestoLayer
from molrep.encoders.presto.spec import PrestoEncoderSpec

__all__ = ["PrestoEncoder"]


class PrestoEncoder(ElementTable, TensorDictModuleBase):
    """Presto feature body (``src/molzoo/specs/presto.md`` §3).

    Reads ``atoms.Z``, ``atoms.pos``, ``pairs.pair_index`` ``(E, 2)``
    (``[:, 0]`` = source = the centre that receives, ``[:, 1]`` = target = the
    neighbour that sends) and, when present, the imaged ``pairs.pair_diff``.
    :meth:`forward` writes ``atoms.node_features`` ``(N, depth, hidden)``.

    Args:
        spec: A validated :class:`~molrep.encoders.presto.spec.PrestoEncoderSpec`.
            Readout fields of a subclass spec are ignored here.
        dtype: Floating dtype every parameter and buffer is built at.
    """

    in_keys = [("atoms", "Z"), ("atoms", "pos"), ("pairs", "pair_index")]
    out_keys = [("atoms", "node_features")]

    def __init__(self, spec: PrestoEncoderSpec, *, dtype: torch.dtype) -> None:
        super().__init__()
        #: Provenance only. Never read on a hot path.
        self._spec = spec
        #: The build dtype of every float parameter and buffer.
        self.dtype = dtype
        self.r_max = spec.r_max
        self.depth = spec.depth
        self.feature_dim = spec.hidden
        self.register_buffer(
            "z_table", torch.tensor(spec.atomic_numbers, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "freq",
            torch.arange(1, spec.n_basis + 1, dtype=dtype) * math.pi / spec.r_max,
            persistent=False,
        )
        self.embedding = nn.Embedding(len(spec.atomic_numbers), spec.hidden, dtype=dtype)
        self.layers = nn.ModuleList(
            PrestoLayer(
                hidden=spec.hidden,
                channels=spec.channels,
                pair_channels=spec.pair_channels,
                message_channels=spec.message_channels,
                n_basis=spec.n_basis,
                first=t == 0,
                last=t == spec.depth - 1,
                transfer=spec.transfer,
                sd_floor=spec.sd_floor,
                dtype=dtype,
            )
            for t in range(spec.depth)
        )

    # ------------------------------------------------------------ primitives
    def node_index(self, Z: torch.Tensor) -> torch.Tensor:
        """Row of each atomic number in the ascending element table.

        Args:
            Z: Atomic numbers ``(N,)``, inside the table.

        Returns:
            Element indices ``(N,)`` long, in ``[0, n_elements)``.
        """
        return torch.searchsorted(self.z_table, Z.reshape(-1)).clamp(max=self.z_table.numel() - 1)

    def radial_features(self, lengths: torch.Tensor) -> torch.Tensor:
        """Enveloped sine basis ``B_n = √(2/r_c) sin(nπr/r_c)/r · (1 − x²)³``.

        ``x = min(r/r_c, 1)``, ``n = 1..n_basis``.

        Exactly zero, with zero derivative, at and beyond the cutoff — which is
        what kills a dead pair.

        Args:
            lengths: Pair distances ``(E,)`` in Å, positive.

        Returns:
            ``(E, n_basis)``.
        """
        x = (lengths / self.r_max).clamp(max=1.0)
        envelope = (1 - x * x) ** 3
        r = lengths[:, None]
        return math.sqrt(2 / self.r_max) * torch.sin(r * self.freq) / r * envelope[:, None]

    def angular_features(
        self, vectors: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unit directions and their monomials up to third order.

        Args:
            vectors: Pair displacements ``(E, 3)``.
            lengths: Pair distances ``(E,)``, positive.

        Returns:
            ``(u (E, 3), [1, u, u⊗u] (E, 10), u⊗u⊗u (E, 10))`` on the unique
            components ``(xx, yy, zz, xy, xz, yz)`` and
            ``(xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz, yzz, xyz)``.
        """
        unit = vectors / lengths[:, None]
        ux, uy, uz = unit.unbind(-1)
        mono = torch.stack(
            [torch.ones_like(ux), ux, uy, uz, ux * ux, uy * uy, uz * uz, ux * uy, ux * uz, uy * uz],
            -1,
        )
        mono3 = torch.stack(
            [
                ux * ux * ux,
                uy * uy * uy,
                uz * uz * uz,
                ux * ux * uy,
                ux * ux * uz,
                ux * uy * uy,
                uy * uy * uz,
                ux * uz * uz,
                uy * uz * uz,
                ux * uy * uz,
            ],
            -1,
        )
        return unit, mono, mono3

    def layer_features(
        self,
        *,
        node_index: torch.Tensor,
        edge_index: torch.Tensor,
        basis: torch.Tensor,
        unit: torch.Tensor,
        mono: torch.Tensor,
        mono3: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Run the layer stack.

        Args:
            node_index: Element indices ``(N,)``.
            edge_index: Source/target pairs ``(E, 2)``.
            basis: Enveloped radial basis ``(E, n_basis)``.
            unit: Unit vectors ``(E, 3)``.
            mono: Monomials ``[1, u, u⊗u]`` ``(E, 10)``.
            mono3: Monomials ``u⊗u⊗u`` ``(E, 10)``.

        Returns:
            The scalar state ``(N, hidden)`` after each layer, ``depth`` entries.
        """
        h = self.embedding(node_index)
        vectors = tensors = None
        features: list[torch.Tensor] = []
        for layer in self.layers:
            h, vectors, tensors = layer(h, vectors, tensors, edge_index, basis, unit, mono, mono3)
            features.append(h)
        return features

    def _pair_geometry(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(edge_index, vectors, lengths)`` from a batch (shared with the network)."""
        edge_index = batch["pairs", "pair_index"].contiguous()
        diff = (
            batch["pairs", "pair_diff"]
            if ("pairs", "pair_diff") in batch.keys(include_nested=True)
            else None
        )
        vectors = edge_vectors(batch["atoms", "pos"], edge_index, edge_diff=diff)
        return edge_index, vectors, edge_lengths(vectors).clamp(min=PAIR_DIST_CLAMP_MIN)

    def _batch_layers(
        self, batch: TensorDict
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate once, then ``(features, node_index, edge_index, basis)`` for a batch."""
        Z = batch["atoms", "Z"]
        self._validate_once(Z)
        edge_index, vectors, lengths = self._pair_geometry(batch)
        basis = self.radial_features(lengths)
        unit, mono, mono3 = self.angular_features(vectors, lengths)
        node_index = self.node_index(Z)
        features = self.layer_features(
            node_index=node_index,
            edge_index=edge_index,
            basis=basis,
            unit=unit,
            mono=mono,
            mono3=mono3,
        )
        return features, node_index, edge_index, basis

    # -------------------------------------------------------------- encoder
    def forward(self, td: TensorDict) -> TensorDict:
        """Encode a batch, writing ``atoms.node_features`` ``(N, depth, hidden)`` in place."""
        features, _, _, _ = self._batch_layers(td)
        td["atoms", "node_features"] = torch.stack(features, dim=1)
        return td

    @torch.no_grad()
    def calibrate(self, td: TensorDict) -> None:
        """Set every layer's feature statistics from one representative batch.

        Eager, once, before training (spec §3.9): layer ``t`` is calibrated on
        the output of the already calibrated layers before it. The statistics
        run over the real atoms — ``atoms.mask`` when the batch has it, every
        atom otherwise — and are persistent buffers, so a checkpoint carries
        its calibration.

        Args:
            td: Post-collate batch with ``atoms.Z``, ``atoms.pos``,
                ``pairs.pair_index`` (and ``pairs.pair_diff``, ``atoms.mask``
                when padded).

        Raises:
            ValueError: An atomic number is outside the element table, or the
                batch has fewer than two real atoms (no standard deviation).
        """
        Z = td["atoms", "Z"]
        self.validate_elements(Z)
        mask = (
            td["atoms", "mask"].to(torch.bool)
            if ("atoms", "mask") in td.keys(include_nested=True)
            else torch.ones_like(Z, dtype=torch.bool)
        )
        if int(mask.sum()) < 2:
            raise ValueError("calibration needs at least two real atoms")
        edge_index, vectors, lengths = self._pair_geometry(td)
        basis = self.radial_features(lengths)
        unit, mono, mono3 = self.angular_features(vectors, lengths)
        h = self.embedding(self.node_index(Z))
        v = t = None
        for layer in self.layers:
            layer.calibrate(h, v, t, edge_index, basis, unit, mono, mono3, mask)
            h, v, t = layer(h, v, t, edge_index, basis, unit, mono, mono3)
