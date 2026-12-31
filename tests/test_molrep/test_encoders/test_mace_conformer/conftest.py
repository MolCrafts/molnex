"""Butane conformers collated as a run collates them, and a tiny MACE conformer encoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from molix.data.collate import collate_molecules
from molix.neighbor import NeighborList
from molrep.encoders.mace_conformer import MaceConformerEncoder, MaceConformerEncoderSpec
from tests.conftest import BUTANE_BONDS, BUTANE_POSITIONS, frame

#: Build dtype of the encoder and of every floating column in the batch.
DTYPE = torch.float64
#: Butane fits inside 6.1 Å, so this list keeps every pair.
CUTOFF = 10.0

#: Small sizes; the fields are the spec's.
TINY = dict(
    num_features=8,
    radial_mlp=(8,),
    avg_num_neighbors=4.0,
    width=8,
    bond_width=6,
    hidden=8,
    charge_dim=2,
    bond_lengths=(0.8, 2.4, 4),
)


def _equivalence(z: list[int], bonds: list[tuple[int, int]]) -> np.ndarray:
    """Each atom's topological class, as the index of its first member."""
    neighbours: list[list[int]] = [[] for _ in z]
    for i, j in bonds:
        neighbours[i].append(j)
        neighbours[j].append(i)
    colour = list(z)
    while True:
        signature = [
            (colour[a], tuple(sorted(colour[b] for b in neighbours[a]))) for a in range(len(z))
        ]
        relabel = {key: n for n, key in enumerate(sorted(set(signature)))}
        refined = [relabel[key] for key in signature]
        if len(set(refined)) == len(set(colour)):
            break
        colour = refined
    first: dict[int, int] = {}
    return np.array([first.setdefault(c, a) for a, c in enumerate(colour)], dtype=np.int64)


def butane_frame():
    """One butane, with the formal charges, bond orders and symmetry classes the encoder reads."""
    z = [6] * 4 + [1] * 10
    bonds = [tuple(b) for b in BUTANE_BONDS]
    built = frame(
        Z=z,
        pos=np.asarray(BUTANE_POSITIONS, dtype=np.float64),
        bonds=([b[0] for b in bonds], [b[1] for b in bonds]),
    )
    atoms = {key: np.asarray(built["atoms"][key]) for key in built["atoms"].keys()}
    atoms["formal_charge"] = np.zeros(len(z), dtype=np.int64)
    atoms["equi_index"] = _equivalence(z, bonds)
    bond_block = {key: np.asarray(built["bonds"][key]) for key in built["bonds"].keys()}
    bond_block["bond_type"] = np.ones(len(bonds), dtype=np.int64)
    bond_block["in_ring"] = np.zeros(len(bonds), dtype=np.int64)
    built["atoms"] = atoms
    built["bonds"] = bond_block
    return built


def collate(frames: list) -> TensorDict:
    """Collate, then build the cutoff pair list the encoder reads as edges."""
    batch = collate_molecules(frames)
    NeighborList(cutoff=CUTOFF).execute(batch)
    return batch.apply(lambda t: t.to(DTYPE) if t.is_floating_point() else t)


def encoder() -> MaceConformerEncoder:
    torch.manual_seed(0)
    return MaceConformerEncoder(MaceConformerEncoderSpec(**TINY), dtype=DTYPE).eval()


def place(batch: TensorDict, pos: torch.Tensor) -> TensorDict:
    """The batch at new positions, with the pair vectors rebuilt from them."""
    index = batch["pairs", "pair_index"]
    batch["atoms", "pos"] = pos
    batch["pairs", "pair_diff"] = pos[index[:, 1]] - pos[index[:, 0]]
    batch["pairs", "pair_dist"] = torch.linalg.vector_norm(batch["pairs", "pair_diff"], dim=-1)
    return batch


def conformers(profile: list[int], *, jitter: float = 0.1) -> TensorDict:
    """``len(profile)`` butanes; every one after the first is displaced at random."""
    batch = collate([butane_frame() for _ in profile])
    generator = torch.Generator().manual_seed(1)
    pos = batch["atoms", "pos"].clone()
    n = pos.shape[0] // len(profile)
    pos[n:] += jitter * torch.randn(pos[n:].shape, generator=generator, dtype=pos.dtype)
    batch["graphs", "profile"] = torch.tensor(profile)
    return place(batch, pos)


@pytest.fixture
def butane() -> TensorDict:
    return conformers([0])
