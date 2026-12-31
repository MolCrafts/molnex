"""Use chemical axes directly. Geometry-conditioned Z-then-X projection can change forces."""

from __future__ import annotations

from native_flexible import axes_native
from nonbonded.identity import digest
from split_readout.kernel import checked


def assign(tables, items):
    start = 1
    for name, t in tables.items():
        n = len(t["z"])
        t["tinker"] = list(range(start, start + n))
        start += n
        # A graph axis is needed even for a single rigid snapshot because the
        # rotation of a multipole determines how the force is split among atoms.
        t["frames"] = axes_native.encode(t)
        errors = axes_native.errors(t, items[name][1])
        checked(max(errors) < 1e-10, ("Inexact local axes", name, errors))


def version():
    return dict(axes=digest(axes_native.__file__), local=digest(__file__))
