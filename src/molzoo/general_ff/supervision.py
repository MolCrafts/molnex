"""Map-ordered training labels and experimental readout provenance."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .validation import encode, numbers, require

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

UNITS = dict(positions="angstrom", energies="kcal/mol", forces="kcal/mol/angstrom")


@dataclass(frozen=True, slots=True)
class Labels:
    """One molecular ensemble in explicit atom-map order.

    positions (frames, atoms, 3) use Å, energies (frames,) use kcal/mol
    and forces (frames, atoms, 3) use kcal/(mol Å). Provide forces, the
    negative gradient of energy. Atomic numbers are checked before fitting.
    """

    atomic_numbers: ArrayLike
    positions: ArrayLike
    energies: ArrayLike
    forces: ArrayLike

    def reduce(self, mol, graph):
        """Keep label statistics in FP64, including when fitting an FP32 network."""
        import molpy as mp
        import numpy as np

        from . import chemistry, training

        z = numbers(self.atomic_numbers, graph.z.shape)
        require(z.dtype.kind in "iu" and np.array_equal(z, graph.z), "Mismatched atom map")
        energies = np.asarray(self.energies)
        require(energies.ndim == 1 and len(energies) >= 5, "Need at least five labels")
        shape = (len(energies), len(z), 3)
        x = numbers(self.positions, shape).astype(np.float64, copy=False)
        f = numbers(self.forces, shape)
        e = numbers(energies, (len(energies),))
        chemistry.validate_covalent(
            mol,
            x,
            space=mp.Box(mp.core.Cell.undefined()),
            topology=mol.topology(),
            radii=mol.covalent_radii(),
        )
        # At a close fit the target and predicted forces can be much larger
        # than their difference. Rounding H before evaluating cᵀHc loses that
        # residual even if we promote the resulting matrix later.
        return training.sample(graph, x, e, f, dtype=np.float64)


def decode_labels(data: dict) -> dict[str, Labels]:
    """Require explicit units and map order in the small-fit JSON format."""
    require(
        type(data) is dict
        and set(data) == {"units", "templates"}
        and data["units"] == UNITS
        and type(data["templates"]) is dict
        and data["templates"],
        f"Expected templates with units {UNITS}",
    )
    return {name: Labels(**row) for name, row in data["templates"].items()}


def fingerprint(model):
    """Identify a local readout by tensor contents, independently of pickle metadata."""
    import torch

    from .readout import Readout

    require(type(model) is Readout, "Expected a bonded Readout")
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        require(
            tensor.device.type == "cpu"
            and tensor.dtype in (torch.float32, torch.float64)
            and torch.isfinite(tensor).all(),
            "Expected finite CPU FP32 or FP64 readout tensors",
        )
        array = tensor.detach().numpy()
        h.update(encode([name, str(array.dtype), array.shape]))
        h.update(array.tobytes())
    return h.hexdigest()
