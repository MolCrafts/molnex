"""Share one molecular encoding across the requested electrostatic variants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .. import encoder, packing, weights
from ..validation import require
from .spec import WIDTHS, Mode


def _rules(shards, mode):
    if not mode.responsive:
        return {}
    dim = 512 if mode.variant == "shared" else 256
    shapes = {
        "pcs": (dim, 32),
        "center": (dim,),
        "length": (396,),
        "cosine": (532,),
        mode.motion: (406,),
    }
    constants = {
        **shards[f"{mode.variant}_shape.npz"],
        **shards[f"{mode.variant}_{mode.motion}.npz"],
    }
    require({k: v.shape for k, v in constants.items()} == shapes, "Invalid response weights")
    for array in constants.values():
        array.flags.writeable = False
    return constants


class _Sites:
    """A shared first layer and rank-specific output matrix shapes for exact CPU parity."""

    def __init__(self, shards, ranks):
        site = shards["sites.npz"]
        self.hidden = encoder.Affine(
            torch.from_numpy(site["sites.0.weight"]),
            torch.from_numpy(site["sites.0.bias"]),
        )
        pieces = [shards["dipole.npz"]]
        if 2 in ranks:
            pieces.append(shards["quadrupole.npz"])

        def tensor(key):
            return torch.from_numpy(np.concatenate([p[key] for p in pieces]))

        w, b = tensor("sites.2.weight"), tensor("sites.2.bias")
        self.scales = tensor("scales")
        self.heads = {rank: encoder.Affine(w[: WIDTHS[rank]], b[: WIDTHS[rank]]) for rank in ranks}

    def __call__(self, g, h):
        hidden = F.silu(self.hidden(h))
        return {
            rank: encoder.group_mean(g, head(hidden)) * self.scales[: WIDTHS[rank]]
            for rank, head in self.heads.items()
        }


class Inference:
    """Serve one active element slice and a fixed set of modes.

    Only bare charges accompany permanent moments. The effective point
    branch has a separate, bounded charge-transfer correction. Shared
    response modes consume the second state without changing the charge.
    """

    def __init__(self, weights_dir: Path, elements: list[int], variants: tuple[Mode, ...]):
        require(variants and all(isinstance(m, Mode) for m in variants), "Missing modes")
        require(len(set(variants)) == len(variants), "Duplicate modes")
        self.variants = tuple(variants)
        self.elements = tuple(sorted(set(elements)))
        selected = list(self.elements)
        budgets = {mode: mode.metadata(selected)["budget"] for mode in variants}
        files = {mode: mode.shards(selected) for mode in variants}
        shards = weights.load_shards(weights_dir, (f for group in files.values() for f in group))
        self.net = weights.assemble_encoder(shards, self.elements)
        ranks = sorted({m.rank for m in variants if m.rank})
        self.sites = _Sites(shards, ranks) if ranks else None
        self._rules = {mode: _rules(shards, mode) for mode in variants}
        for mode, names in files.items():
            size = sum(a.size for key in names for a in shards[key].values())
            budget = budgets[mode]
            require(
                size == budget["combined"] + budget["buffers"]
                and sum(a.size for a in self._rules[mode].values()) == budget["constants"],
                "Unexpected parameter count",
            )
        self.effective = any(mode.variant == "effective" for mode in variants)
        self.physical = any(mode.variant != "effective" for mode in variants)
        self.motion = any(mode.responsive for mode in variants)
        self.shared = any(mode.variant == "shared" for mode in variants)

    def rules(self, mode: Mode) -> dict[str, np.ndarray]:
        """Return immutable deformation constants for this mode's exported table."""
        require(mode in self._rules, "Unloaded mode")
        return self._rules[mode].copy()

    @torch.inference_mode()
    def predict(self, mols, features, *, batched=False) -> dict[Mode, list[np.ndarray]]:
        """Evaluate a single atom block with MolPy minimum-basis ring features."""
        require(type(batched) is bool, "Invalid batching switch")
        g = packing.atoms(mols, features, self.elements)
        h = self.net.local_state(g, batched=batched)
        b = self.net.context_state(g, h) if self.shared or self.effective else None
        bare, corrected = self.net.transfers(g, h, b if self.effective else None, batched=batched)
        common = {}
        if self.effective:
            common["effective"] = encoder.charges(g, corrected)
        if self.physical:
            common["bare"] = encoder.charges(g, bare)
        if self.shared:
            if b is None:
                raise ValueError("Missing context for shared response")
            common["state"] = torch.cat((h, b), 1)
        elif self.motion:
            common["state"] = h
        # Pool charges and states together. Each symmetry class belongs to
        # only one molecule, including in a block of duplicate topologies.
        pooled = encoder.group_mean(g, torch.cat(tuple(common.values()), 1))
        widths = [v.shape[1] for v in common.values()]
        fields = dict(zip(common, pooled.split(widths, dim=1), strict=True))
        sites = self.sites(g, h) if self.sites else {}
        results = {}
        for mode in self.variants:
            parts = [fields["effective" if mode.variant == "effective" else "bare"]]
            if mode.rank:
                parts.append(sites[mode.rank])
            if mode.responsive:
                dim = 512 if mode.variant == "shared" else 256
                parts.append(fields["state"][:, :dim])
            values = torch.cat(parts, 1)
            require(torch.isfinite(values).all(), "Nonfinite electrostatic prediction")
            rows = [v.numpy() for v in values.split(g.sizes)]
            require(all(abs(a[:, 0].sum()) < 1e-10 for a in rows), "Nonneutral prediction")
            results[mode] = rows
        return results
