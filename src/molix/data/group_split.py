"""Molecule-level index split helpers for multi-conformer energy training."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence

__all__ = ["HashGroupSplit", "group_split_indices"]


class HashGroupSplit:
    """Append-stable split membership from SHA256(salt, typed group identity).

    Ratios are probability intervals, not exact counts. Save this configuration
    and actual IDs with the dataset. The caller supplies canonical chemical
    groups; source UUIDs are not assumed to be chemical identities.
    """

    def __init__(self, *, salt: str, ratios=(0.8, 0.1, 0.1)) -> None:
        if len(ratios) != 3 or any(not math.isfinite(r) or r < 0 for r in ratios):
            raise ValueError("three finite, nonnegative split ratios required")
        if not math.isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError("split ratios must sum to one")
        if not isinstance(salt, str) or not salt:
            raise ValueError("a nonempty split salt is required")
        self.salt = salt
        self.ratios = tuple(ratios)

    def indices(self, group_ids: Sequence[str | int]) -> tuple[list[int], list[int], list[int]]:
        """Return indices without dependence on input order or dataset size."""
        result = ([], [], [])
        for i, group in enumerate(group_ids):
            if type(group) not in (str, int):
                raise TypeError("group IDs must be strings or integers")
            payload = json.dumps([self.salt, group], ensure_ascii=False, separators=(",", ":"))
            value = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")
            first = int(self.ratios[0] * (1 << 64))
            second = int((self.ratios[0] + self.ratios[1]) * (1 << 64))
            result[0 if value < first else 1 if value < second else 2].append(i)
        return result


def group_split_indices(
    group_ids: Sequence[str | int],
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Split sample indices by unique *group_ids* (no molecule leakage).

    Args:
        group_ids: Per-sample molecule / group identity (length N).
        ratios: ``(train, val, test)`` fractions summing to 1.
        seed: RNG seed for shuffling unique groups.

    Returns:
        ``(train_idx, val_idx, test_idx)`` lists of parent indices.
    """
    if not group_ids:
        raise ValueError("group_ids must be non-empty")
    train_r, val_r, test_r = ratios
    if abs(train_r + val_r + test_r - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")

    by_g: dict[str, list[int]] = {}
    order: list[str] = []
    for i, g in enumerate(group_ids):
        key = str(g)
        if key not in by_g:
            by_g[key] = []
            order.append(key)
        by_g[key].append(i)

    groups = list(order)
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(n * train_r)
    n_val = int(n * val_r)
    train_g = groups[:n_train]
    val_g = groups[n_train : n_train + n_val]
    test_g = groups[n_train + n_val :]

    def expand(gs: list[str]) -> list[int]:
        out: list[int] = []
        for g in gs:
            out.extend(by_g[g])
        return out

    train_idx, val_idx, test_idx = expand(train_g), expand(val_g), expand(test_g)
    # Leakage guard
    train_set = {group_ids[i] for i in train_idx}
    val_set = {group_ids[i] for i in val_idx}
    test_set = {group_ids[i] for i in test_idx}
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise RuntimeError("group_split_indices produced molecule leakage")
    return train_idx, val_idx, test_idx
