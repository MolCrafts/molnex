"""Common immutable graph input and bounded operator scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field

from .validation import require


@dataclass(slots=True)
class Source:
    smiles: str
    molecule: object
    names: list[str] = field(default_factory=list)


def check_options(atom_limit: int, batched: bool) -> None:
    require(type(atom_limit) is int and atom_limit >= 1, "Invalid atom limit")
    require(type(batched) is bool, "Invalid batching switch")


def blocks(sources, capacity):
    """Bound model activations by atom count. Never split a single graph."""
    count = 0
    group = []
    for src in sources:
        size = src.molecule.n_atoms
        if group and count + size > capacity:
            yield group
            group = []
            count = 0
        group.append(src)
        count += size
    if group:
        yield group
