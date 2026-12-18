"""Portable, weight-free validation and rendering of compact electrostatic tables."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..validation import decode, encode, numbers, require
from .spec import WIDTHS, Mode
from .topology import SiteGraph, prepare


def header(graphs, mode, elements):
    effective = mode.variant == "effective"
    return dict(
        format="compact-effective-137" if effective else "compact-physical-131",
        meta=mode.metadata(elements),
        context=graphs.context(mode.rank),
        production=False,
        graphs=len(graphs.sources),
        network_calls_per_step=0,
        units=mode.units,
    )


def check_row(graph, mode, row, correction):
    expected = {"z": graph.z.tolist(), "bonds": graph.features["pairs"].tolist()}
    if mode.rank:
        expected["recipe"] = graph.recipe.tolist()
    sizes: dict[str, tuple[int, ...]] = {"q": (len(graph.z),)}
    if mode.rank:
        sizes["coeff"] = (len(graph.z), WIDTHS[mode.rank])
    require(
        set(row) == set(expected) | set(sizes)
        and encode({k: row[k] for k in expected}) == encode(expected),
        "Inconsistent elements, graph or multipole axes",
    )
    arrays = [numbers(row[k], shape) for k, shape in sizes.items()]
    require(abs(arrays[0].sum()) < 1e-10, "Expected neutral graph")
    if mode.responsive:
        from . import response

        response.validate(row, correction, mode.motion)
        arrays.append(numbers(correction["sites"], (len(graph.z), 7)))
    values = np.column_stack(arrays)
    # Atom equivalence identifiers are local to this template.
    labels = graph.features["equivalent"]
    order = labels.argsort()
    for_group = labels[order]
    boundaries = np.flatnonzero(np.diff(for_group)) + 1
    start = np.r_[0, boundaries]
    sorted_values = values[order]
    span = np.maximum.reduceat(sorted_values, start) - np.minimum.reduceat(sorted_values, start)
    require((span < 1e-9).all(), "Different parameters on equivalent sites")


def _validated(book: dict):
    """Recreate the MolPy topology before authorizing a weight-free export."""
    meta = book["meta"]
    mode = Mode(meta["variant"], meta["rank"], meta["motion"])
    ctx = book["context"]
    names = {name: ctx["templates"][key] for name, key in ctx["references"].items()}
    graphs = prepare(dict(templates=names), (mode,))
    expected = header(graphs, mode, meta["elements"])
    require(
        set(book) == set(expected) | {"permanent", "response"}
        and encode({k: book[k] for k in expected}) == encode(expected)
        and set(graphs.elements) <= set(meta["elements"])
        and type(book["permanent"]) is dict
        and type(book["response"]) is dict
        and set(book["permanent"]) == set(graphs.sources)
        and set(book["response"]) == (set(graphs.sources) if mode.responsive else set()),
        "Incompatible compact table",
    )
    for key, src in graphs.sources.items():
        graph = SiteGraph.create(graphs, src, mode.rank)
        check_row(graph, mode, book["permanent"][key], book["response"].get(key))
    return mode, graphs


def validate(book: dict) -> Mode:
    """Check a table without using poses or reading weights."""
    return _validated(book)[0]


def save_table(path: str | Path, book: dict) -> str:
    """Write the research parameters.json format and matching checksum."""
    raw = encode(book)
    stamp = hashlib.sha256(raw).hexdigest()
    dest = Path(path)
    dest.mkdir(parents=True)
    (dest / "parameters.json").write_bytes(raw)
    (dest / "parameters.sha256").write_text(stamp + "  parameters.json\n")
    return stamp


def read_table(path: str | Path) -> dict:
    """Check file integrity. The render entry point also checks the full schema."""
    root = Path(path)
    raw = (root / "parameters.json").read_bytes()
    stamp = hashlib.sha256(raw).hexdigest()
    require(
        (root / "parameters.sha256").read_text() == stamp + "  parameters.json\n",
        "Edited compact table",
    )
    return decode(raw)


def render(book: dict, poses: dict, *, on: bool = False) -> dict[str, str]:
    """Export only the nonperiodic intermolecular permanent electrostatic term."""
    from . import native

    mode, graphs = _validated(book)
    require(type(on) is bool and (not on or mode.responsive), "No active motion coefficients")
    return native.render(book, poses, on=on, graphs=graphs)
