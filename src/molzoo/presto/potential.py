"""Presto energy model: the feature body, a scalar readout and a two-body term.

:class:`PrestoPotential` is a :class:`~molix.autograd.Potential` over the
:class:`~molrep.encoders.presto.encoder.PrestoEncoder` body and registers its
heads at the module root (``norm``, ``pre``, ``read``, ``pair``), so its
``state_dict`` is flat (``src/molzoo/specs/presto.md`` §3.10):

.. math::

    \\varepsilon_i = s \\Big[ L_{read}\\big(\\mathrm{silu}(L_{pre}(\\mathrm{LN}(h^T_i)))\\big)
        + \\tfrac14 \\sum_j (\\theta_{z_i z_j} + \\theta_{z_j z_i}) \\cdot B(r_{ij}) \\Big],
    \\qquad E_g = \\sum_{i \\in g} m_i \\varepsilon_i

with ``s`` the spec's ``scale``, ``θ`` a learned element-pair table over the
enveloped radial basis ``B`` and ``m`` the real-atom mask. That is the residual
energy: the per-element dress stays outside the trained network
(:class:`molix.data.AtomicDress`). The energy is invariant under translation,
rotation, reflection and permutation of like atoms; forces are its negative
gradient (:class:`molix.autograd.Derivative`), hence conservative.

Two public methods, the potential contract: :meth:`PrestoPotential.energy`
reads the frame's columns and writes ``atoms.energy`` and ``graphs.energy``;
``forward`` is the one :class:`molix.autograd.Derivative` over ``energy``,
fixed by ``wrt=`` at construction.

Reference:
    No publication. Original design; the reference implementation is the
    prototype pinned in ``src/molzoo/specs/presto.md`` §9 (class ``Presto``).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential
from molix.F.scatter import scatter_sum_compile_safe
from molix.schema import ATOMIC_ENERGY_KEY, ENERGY_KEY
from molrep.encoders.presto.encoder import PrestoEncoder
from molzoo.presto.spec import PrestoSpec

__all__ = ["PrestoPotential"]


class PrestoPotential(Potential, PrestoEncoder):
    """Presto energy (+ derivatives fixed by ``wrt``), written into the frame.

    ::

        model = PrestoPotential(
            PrestoSpec(atomic_numbers=[1, 6, 8]), wrt=("atoms.pos",), dtype=torch.float32
        )
        model.calibrate(batch)  # once, before training
        frame = model(frame)  # graphs.energy, atoms.energy, atoms.forces

    Args:
        spec: The configuration; the readout field is ``scale``.
        wrt: TensorFrame keys :meth:`forward` differentiates the energy
            against (``"atoms.pos"`` → forces, ``"graphs.strain"`` → virial);
            ``()`` is energy only.
        dtype: Floating dtype every parameter and buffer is built at.
    """

    def __init__(
        self,
        spec: PrestoSpec = PrestoSpec(),
        *,
        wrt: Sequence[str | Sequence[str]] = (),
        dtype: torch.dtype,
    ) -> None:
        super().__init__(spec, dtype=dtype)
        n_elements = len(spec.atomic_numbers)
        self.n_elements = n_elements
        self.scale = spec.scale
        self.norm = nn.LayerNorm(spec.hidden, dtype=dtype)
        self.pre = nn.Linear(spec.hidden, spec.hidden, dtype=dtype)
        self.read = nn.Linear(spec.hidden, 1, dtype=dtype)
        self.pair = nn.Parameter(torch.zeros(n_elements, n_elements, spec.n_basis, dtype=dtype))
        self._derivative = Derivative(self.energy, wrt=wrt)

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``atoms.energy`` ``(N,)`` and ``graphs.energy`` ``(B,)`` in eV, in place.

        Reads ``atoms.pos``, ``atoms.Z``, ``atoms.batch``, ``pairs.pair_index``
        and, when present, the imaged ``pairs.pair_diff`` and the real-atom
        ``atoms.mask`` (ghost atoms get 0). What
        :class:`~molix.autograd.Derivative` differentiates; detaches nothing.

        Raises:
            ValueError: On the first eager call, if an atomic number lies
                outside the element table.
        """
        features, node_index, edge_index, basis = self._batch_layers(frame)
        per_atom = self.read(F.silu(self.pre(self.norm(features[-1])))).squeeze(-1)
        z_source = node_index.index_select(0, edge_index[:, 0])
        z_target = node_index.index_select(0, edge_index[:, 1])
        table = self.pair.view(self.n_elements * self.n_elements, -1)
        symmetric = table.index_select(0, z_source * self.n_elements + z_target) + (
            table.index_select(0, z_target * self.n_elements + z_source)
        )
        two_body = scatter_sum_compile_safe(
            (symmetric * basis).sum(-1), edge_index[:, 0], per_atom.shape[0]
        )
        per_atom = self.scale * per_atom + self.scale * 0.25 * two_body
        if ("atoms", "mask") in frame.keys(include_nested=True):
            per_atom = per_atom * frame["atoms", "mask"].to(per_atom.dtype)
        frame[ATOMIC_ENERGY_KEY] = per_atom
        frame[ENERGY_KEY] = scatter_sum_compile_safe(
            per_atom, frame["atoms", "batch"], frame["graphs"].batch_size[0]
        )
        return frame
