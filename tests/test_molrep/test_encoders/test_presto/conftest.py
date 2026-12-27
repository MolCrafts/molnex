"""Shared fixtures for the Presto tests (encoder here, network in test_molzoo).

``presto_reference.pt`` holds tensors produced once, out of tree, by the
prototype pinned in ``src/molzoo/specs/presto.md`` §9 (built with a float64
default dtype): per case its config, ``state_dict`` after calibration, a padded
two-molecule batch in the prototype's own layout (padding atoms ``Z = 0``,
dead pairs ``w = 0``), energies and forces. :class:`PrototypeReference` turns a
case into what the MolNex modules take: the spec fields, the batch in the
MolNex schema and the state under MolNex keys.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from molix.schema import dead_pair_shift
from tests.conftest import make_graph_batch

#: Build dtype of every model: fp64, so invariance and finite-difference checks are tight.
DTYPE = torch.float64

#: A small but complete architecture: first, middle and last layer, transfer on.
TINY = {
    "atomic_numbers": [1, 6, 7, 8],
    "r_max": 3.0,
    "n_basis": 4,
    "hidden": 8,
    "channels": 3,
    "pair_channels": 4,
    "message_channels": 2,
    "depth": 3,
}

#: Prototype ``Layer`` submodule / buffer name → ``PrestoLayer`` name.
LAYER_KEYS = {
    "ln": "norm_in",
    "send": "send",
    "amp": "amp",
    "rad": "rad",
    "gain": "gain",
    "exp0": "expand0",
    "exp1": "expand1",
    "exp2": "expand2",
    "exp3": "expand3",
    "xg": "transfer_amp",
    "xr": "transfer_rad",
    "x1": "transfer1",
    "x2": "transfer2",
    "fgain": "invariant_gain",
    "fc1": "update1",
    "fc2": "update2",
    "ln2": "norm_out",
    "out1": "gate1",
    "out2": "gate2",
    "mu": "feature_mean",
    "sd": "feature_std",
}
#: Prototype readout name → ``PrestoPotential`` name.
HEAD_KEYS = {"lnf": "norm", "pre": "pre", "read": "read"}


def pairs_within(pos: torch.Tensor, batch: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Full pair list ``(E, 2)`` of the atoms of one graph closer than ``cutoff``."""
    close = (torch.cdist(pos, pos) < cutoff) & (batch[:, None] == batch[None, :])
    close.fill_diagonal_(False)
    return close.nonzero()


@pytest.fixture
def molecules() -> TensorDict:
    """Two molecules (6 and 5 atoms of H, C, N, O) in Å with their 3 Å pair list."""
    generator = torch.Generator().manual_seed(7)
    pos = torch.randn(11, 3, generator=generator, dtype=torch.float64) * 1.1
    pos[6:] += 20.0
    Z = torch.tensor([1, 6, 7, 8, 1, 6, 8, 1, 7, 6, 1])
    batch = torch.tensor([0] * 6 + [1] * 5)
    return make_graph_batch(pos, Z, pairs_within(pos, batch, TINY["r_max"]), batch)


def padded(batch: TensorDict, *, cutoff: float, ghosts: int = 2, dead: int = 3) -> TensorDict:
    """``batch`` padded as ``MoleculePadder`` does it.

    Ghost atoms (a valid element, ``mask = False``, far away) sit in a sink
    graph appended after the real ones; dead pairs are self-loops displaced by
    ``dead_pair_shift(cutoff)`` — on the first ghost (the training padder), or
    with ``ghosts=0`` on atom 0, a real atom (the MD neighbour list's tail).
    """
    atoms, pairs = batch["atoms"], batch["pairs"]
    n, b = atoms.batch_size[0], batch["graphs"].batch_size[0]
    pos = torch.cat([atoms["pos"], torch.full((ghosts, 3), 50.0, dtype=atoms["pos"].dtype)])
    shift = dead_pair_shift(cutoff, dtype=pos.dtype)
    diff = torch.cat([pairs["pair_diff"], shift.expand(dead, 3)])
    return TensorDict(
        atoms=TensorDict(
            Z=torch.cat([atoms["Z"], atoms["Z"][:1].expand(ghosts)]),
            pos=pos,
            batch=torch.cat([atoms["batch"], torch.full((ghosts,), b)]),
            mask=torch.cat(
                [torch.ones(n, dtype=torch.bool), torch.zeros(ghosts, dtype=torch.bool)]
            ),
            batch_size=[n + ghosts],
        ),
        pairs=TensorDict(
            pair_index=torch.cat([pairs["pair_index"], torch.full((dead, 2), n if ghosts else 0)]),
            pair_diff=diff,
            pair_dist=diff.norm(dim=-1),
            batch_size=[pairs.batch_size[0] + dead],
        ),
        graphs=TensorDict(batch_size=[b + 1]),
        batch_size=[],
    )


class PrototypeReference:
    """One stored prototype case, read in MolNex terms.

    Args:
        name: Case in ``presto_reference.pt``: ``"transfer"`` (3 layers, transfer
            on) or ``"plain"`` (2 layers, transfer off).
    """

    def __init__(self, name: str) -> None:
        stored = torch.load(Path(__file__).with_name("presto_reference.pt"), weights_only=True)
        self._case = stored[name]
        self.atomic_numbers = [1, 6, 7, 8]
        #: Prototype energies ``(B,)`` and forces on the real atoms ``(N_real, 3)``.
        self.energy = self._case["energy"]
        self.real = self._case["Z"] > 0
        self.forces = self._case["forces"][self.real]

    def spec_fields(self) -> dict:
        """The prototype config as ``PrestoSpec`` fields (``scale`` included)."""
        cfg = self._case["config"]
        return {
            "atomic_numbers": self.atomic_numbers,
            "r_max": cfg["rc"],
            "n_basis": cfg["nb"],
            "hidden": cfg["H"],
            "channels": cfg["K"],
            "pair_channels": cfg["p"],
            "message_channels": cfg["c"],
            "depth": cfg["T"],
            "transfer": bool(cfg["xfer"]),
            "sd_floor": cfg["sd_floor"],
            "scale": self._case["scale"],
        }

    def batch(self) -> TensorDict:
        """The prototype batch in the MolNex schema.

        Padding atoms (prototype ``Z = 0``) become ghosts of the first element
        with ``mask = False`` in the sink graph; dead pairs (prototype
        ``w = 0``) become self-loops displaced by ``dead_pair_shift``.
        """
        case = self._case
        Z = torch.where(self.real, case["Z"], torch.tensor(self.atomic_numbers[0]))
        pair_index = torch.stack([case["src"], case["dst"]], dim=1)
        diff = case["pos"][case["dst"]] - case["pos"][case["src"]]
        shift = dead_pair_shift(case["config"]["rc"], dtype=diff.dtype)
        diff = torch.where(case["w"][:, None] > 0, diff, shift)
        return TensorDict(
            atoms=TensorDict(
                Z=Z, pos=case["pos"], batch=case["batch"], mask=self.real, batch_size=[Z.shape[0]]
            ),
            pairs=TensorDict(
                pair_index=pair_index,
                pair_diff=diff,
                pair_dist=diff.norm(dim=-1),
                batch_size=[pair_index.shape[0]],
            ),
            graphs=TensorDict(batch_size=[case["n_graphs"] + 1]),
            batch_size=[],
        )

    def state(self) -> dict[str, torch.Tensor]:
        """The prototype ``state_dict`` under ``PrestoPotential`` keys — the explicit key map.

        Element tables are cut to the rows of ``atomic_numbers`` (the prototype
        indexes by ``Z``), ``a_scale`` and ``a3_scale`` join into
        ``moment_scale``, and ``scale`` / ``e0`` are dropped (a spec field and
        the dress; ``e0`` is zero in the stored cases). The last layer's ``ln2`` is
        dropped: the prototype registers it and never calls it.
        """
        rows = torch.tensor(self.atomic_numbers)
        out: dict[str, torch.Tensor] = {}
        for key, value in self._case["state"].items():
            head, _, rest = key.partition(".")
            if key == "emb.weight":
                out["embedding.weight"] = value[rows]
            elif key == "pair":
                out["pair"] = value[rows][:, rows]
            elif head in HEAD_KEYS:
                out[f"{HEAD_KEYS[head]}.{rest}"] = value
            elif head == "layers":
                index, name, *tail = rest.split(".")
                if name == "a_scale":
                    a3 = self._case["state"][f"layers.{index}.a3_scale"]
                    out[f"layers.{index}.moment_scale"] = torch.cat([value, a3[None]])
                elif name == "ln2" and int(index) == self._case["config"]["T"] - 1:
                    continue  # the prototype builds an output norm its last layer never uses
                elif name != "a3_scale":
                    out[".".join(["layers", index, LAYER_KEYS[name], *tail])] = value
            elif key not in ("scale", "e0"):
                raise KeyError(f"unmapped prototype key {key!r}")
        assert not self._case["state"]["e0"].any()
        return out
