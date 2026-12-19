"""A small Fugue and a batch of the shared three-molecule split."""

from __future__ import annotations

import pytest
import torch

from molix.data.conformer_store import ConformerStore, StoreCapacity
from molrep.encoders.covalent_graph.spec import CovalentGraphEncoderSpec
from molzoo.fugue import Fugue, FugueHeadsSpec, FugueSpec


@pytest.fixture
def small_spec() -> FugueSpec:
    return FugueSpec(
        encoder=CovalentGraphEncoderSpec(
            width=16,
            n_layers=2,
            heads=2,
            head_dim=8,
            node_mlp=(16, 16, 2),
            edge_mlp=(16, 16, 2),
            ffn=(16, 2),
            atom_embedding_dim=8,
            channel_dim=4,
        ),
        heads=FugueHeadsSpec(
            hidden=16,
            width=16,
            out_hidden=16,
            pair_hidden=8,
            charge_hidden=16,
            charge_width=16,
            charge_out_hidden=8,
        ),
    )


@pytest.fixture
def model(small_spec) -> Fugue:
    torch.manual_seed(0)
    fugue = Fugue(small_spec, dtype=torch.float64)
    # Move every zeroed output layer off zero so the heads are not at their references.
    with torch.no_grad():
        for p in fugue.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return fugue


@pytest.fixture
def store(conformer_arrays) -> ConformerStore:
    return ConformerStore(
        conformer_arrays,
        StoreCapacity.covering(conformer_arrays),
        conformers=3,
        device="cpu",
        dtype=torch.float64,
    )


@pytest.fixture
def batch(store):
    molecules = torch.tensor([0, 1, 2])
    local, live = store.sample_conformers(molecules, torch.Generator().manual_seed(0))
    return store.batch(molecules, local, live)
