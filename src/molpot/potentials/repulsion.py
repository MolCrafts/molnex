"""Ziegler-Biersack-Littmark screened nuclear repulsion: the one ZBL in molnex.

Short-range repulsion that keeps a learned potential physical when two nuclei
approach closer than any training configuration ever did. For each pair::

    a_ij = a_0 / (Z_i^α + Z_j^α)
    V_ij = k_e Z_i Z_j / r · Σ_k c_k exp(−b_k r / a_ij) · u_p(r / R_ij)

with ``u_p`` the polynomial envelope. Two parameter sets are in use, and they
are constructor arguments of one class, not two implementations:

* MACE's (``ZBLBasis``, the default): ``a_0 = 0.4543 a_B``, ``α = 0.300``,
  ``R_ij`` = the sum of the two covalent radii — zero at a bonded distance.
* LAMMPS ``pair_style zbl``'s, as nequip's ``ZBL`` (Allegro):
  :meth:`ZBLRepulsion.universal` — ``a_0 = 0.46850`` Å, ``α = 0.23``, the
  ``pair_zbl_const.h`` coefficients and ``k_e``, ``R_ij = r_max`` for every pair.

Each directed edge carries half its pair, attributed to its **source**: a
bidirectional list sums to the pair energy. Ghost atoms are zeroed by
``atoms.mask``.

Reference:
    Ziegler, Biersack, Littmark. "The Stopping and Range of Ions in Solids"
    Pergamon, 1985.
    Batatia et al. "A foundation model for atomistic materials chemistry"
    (MACE-MP-0), § pair repulsion. https://arxiv.org/abs/2401.00096
    LAMMPS ``pair_style zbl`` (``pair_zbl_const.h``);
    ``nequip/nn/pair_potential.py::ZBL`` (nequip 0.19).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential
from molix.F.scatter import scatter_sum_compile_safe as _scatter_sum
from molix.schema import ATOMIC_ENERGY_KEY, ENERGY_KEY
from molrep.embedding.covalent import covalent_radii
from molrep.embedding.cutoff import PolynomialCutoff
from molrep.embedding.geometry import edge_vectors

# MACE (ZBLBasis): screening phi(x) = sum_k c_k exp(-b_k x), k_e in eV*Angstrom.
_MACE_C = (0.1818, 0.5099, 0.2802, 0.02817)
_MACE_B = (3.2, 0.9423, 0.4028, 0.2016)
_MACE_COULOMB = 14.3996
# LAMMPS pair_zbl_const.h (nequip's ZBL), the same order of terms.
_LAMMPS_C = (0.18175, 0.50986, 0.28022, 0.02817)
_LAMMPS_B = (3.19980, 0.94229, 0.40290, 0.20162)
_LAMMPS_COULOMB = 14.399645
_LAMMPS_A0 = 0.46850  # Angstrom
_LAMMPS_A_EXP = 0.23
# Bohr radius in Angstrom, the unit of ``a_prefactor``.
_BOHR = 0.529
# Where a padding slot of a pair table is put, Angstrom: beyond every envelope.
_PADDING_DISTANCE = 1.0e3

__all__ = ["ZBLRepulsion"]


class ZBLRepulsion(Potential):
    """ZBL repulsion: a per-atom block (:meth:`atom_energy`) and an energy term (:meth:`energy`).

    Inside a model (MACE, Allegro) it is a block on the model's own edges:
    ``atom_energy(r, Z, pair_index)``. As a member of a
    :class:`~molpot.potentials.Potentials`, :meth:`energy` prices ``pairs``
    (``pair_index``, optional ``mask`` with false = padding).

    Args:
        exponent: Polynomial-envelope exponent ``p``.
        a_exp: Exponent ``α`` of ``Z`` in the screening length.
        a_prefactor: Screening-length prefactor in Bohr (``a_0 / a_B``).
        coefficients: ``c_k`` of the screening function.
        decays: ``b_k`` of the screening function.
        coulomb: ``k_e`` in eV·Å.
        r_max: The envelope radius of every pair, Å; ``None`` = each pair's
            summed covalent radii.
        max_z: Largest atomic number in the covalent-radius table.
        trainable: ``a_exp`` / ``a_prefactor`` become learnable.
        wrt: Variables :meth:`forward` differentiates.
        dtype: Buffer dtype.
    """

    def __init__(
        self,
        *,
        exponent: int = 6,
        a_exp: float = 0.300,
        a_prefactor: float = 0.4543,
        coefficients: Sequence[float] = _MACE_C,
        decays: Sequence[float] = _MACE_B,
        coulomb: float = _MACE_COULOMB,
        r_max: float | None = None,
        max_z: int = 118,
        trainable: bool = False,
        wrt: Sequence[str] = (),
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if len(coefficients) != len(decays):
            raise ValueError(f"{len(coefficients)} coefficients but {len(decays)} decays")
        self.exponent = int(exponent)
        self.coulomb = float(coulomb)
        self.r_max = None if r_max is None else float(r_max)
        self.register_buffer("c", torch.tensor(tuple(coefficients), dtype=dtype))
        self.c: torch.Tensor
        self.register_buffer("b", torch.tensor(tuple(decays), dtype=dtype), persistent=False)
        self.b: torch.Tensor
        self.register_buffer("covalent_radii", covalent_radii(max_z, dtype=dtype))
        self.covalent_radii: torch.Tensor
        for name, value in (("a_exp", a_exp), ("a_prefactor", a_prefactor)):
            tensor = torch.tensor(float(value), dtype=dtype)
            if trainable:
                setattr(self, name, nn.Parameter(tensor))
            else:
                self.register_buffer(name, tensor)
        self.a_exp: torch.Tensor
        self.a_prefactor: torch.Tensor
        self._derivative = Derivative(self.energy, wrt=wrt)

    @classmethod
    def universal(
        cls,
        *,
        r_max: float,
        exponent: int = 6,
        wrt: Sequence[str] = (),
        dtype: torch.dtype,
    ) -> ZBLRepulsion:
        """LAMMPS ``pair_style zbl``'s constants, the envelope at ``r_max`` (nequip, Allegro)."""
        return cls(
            exponent=exponent,
            a_exp=_LAMMPS_A_EXP,
            a_prefactor=_LAMMPS_A0 / _BOHR,
            coefficients=_LAMMPS_C,
            decays=_LAMMPS_B,
            coulomb=_LAMMPS_COULOMB,
            r_max=r_max,
            wrt=wrt,
            dtype=dtype,
        )

    def pair_energy(
        self, r: torch.Tensor, Z: torch.Tensor, pair_index: torch.Tensor
    ) -> torch.Tensor:
        """The whole pair energy ``V_ij`` of every edge.

        Args:
            r: Edge distances ``(E,)``, Å.
            Z: Atomic numbers ``(N,)``.
            pair_index: ``(E, 2)`` with ``[:, 0]`` = source, ``[:, 1]`` = target.

        Returns:
            ``(E,)`` in eV.
        """
        z = Z.long()
        z_source, z_target = z[pair_index[:, 0]], z[pair_index[:, 1]]
        zs, zt = z_source.to(r.dtype), z_target.to(r.dtype)
        screening = (
            self.a_prefactor * _BOHR / (torch.pow(zs, self.a_exp) + torch.pow(zt, self.a_exp))
        )
        x = r / screening
        phi = sum(self.c[k] * torch.exp(-self.b[k] * x) for k in range(self.c.shape[0]))
        radius = (
            self.covalent_radii[z_source] + self.covalent_radii[z_target]
            if self.r_max is None
            else self.r_max
        )
        envelope = PolynomialCutoff.envelope(r, radius, self.exponent)
        return self.coulomb * zs * zt / r * phi * envelope

    def atom_energy(
        self, r: torch.Tensor, Z: torch.Tensor, pair_index: torch.Tensor
    ) -> torch.Tensor:
        """Per-atom energy ``(N,)`` in eV: half of every edge's pair energy on its source."""
        return _scatter_sum(0.5 * self.pair_energy(r, Z, pair_index), pair_index[:, 0], Z.shape[0])

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``atoms.energy`` ``(N,)`` and ``graphs.energy`` ``(B,)`` of the ``pairs``."""
        block = frame["pairs"]
        pair_index = block["pair_index"]
        diff = block["pair_diff"] if "pair_diff" in block.keys() else None
        r = edge_vectors(frame["atoms", "pos"], pair_index, edge_diff=diff).norm(dim=-1)
        if "mask" in block.keys():
            # a padding slot sits beyond every envelope, so it adds exactly zero
            r = torch.where(block["mask"], r, torch.full_like(r, _PADDING_DISTANCE))
        pair = 0.5 * self.pair_energy(r, frame["atoms", "Z"], pair_index)
        per_atom = _scatter_sum(pair, pair_index[:, 0], frame["atoms", "Z"].shape[0])
        if ("atoms", "mask") in frame.keys(include_nested=True):
            per_atom = per_atom * frame["atoms", "mask"].to(per_atom.dtype)
        frame[ATOMIC_ENERGY_KEY] = per_atom
        frame[ENERGY_KEY] = per_atom.new_zeros(frame["graphs"].batch_size[0]).index_add(
            0, frame["atoms", "batch"], per_atom
        )
        return frame
