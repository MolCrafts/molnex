"""Read only fitted distances and describe support without weights or force evaluation."""

from __future__ import annotations

import bisect
import math

TOL = 1.0e-8
SOURCES = ("DES", "organic", "all")
LEVELS = ("element", "class", "both")
RANGES = ("absent", "shorter", "one_to_three", "four_or_more")
WIDTH = 1024


def code(z, view, level):
    if level == "element":
        return z
    if level == "class":
        return view
    if level == "both":
        return z * 16 + view
    raise ValueError("Unknown site type")


def key(a, b):
    if not 0 <= a < WIDTH or not 0 <= b < WIDTH:
        raise ValueError("Unknown site address")
    return str(min(a, b) * WIDTH + max(a, b))


def support(index, r):
    if not math.isfinite(r) or r <= 0:
        raise ValueError("Invalid distance")
    if index is None:
        return dict(contacts=0, frames=0, pairs=0, closest=None, reach=0, gap=None, region="absent")
    minima = index["sorted_minima"]
    count = bisect.bisect_right(minima, r + TOL)
    return dict(
        contacts=index["contacts"],
        frames=index["frames"],
        pairs=len(minima),
        closest=minima[0],
        reach=count,
        gap=r - minima[0],
        region="shorter" if count == 0 else "one_to_three" if count <= 3 else "four_or_more",
    )


def lookup(book, left, right, r, source="all", level="element"):
    u = code(*left, level)
    v = code(*right, level)
    return support(book["groups"][level][source].get(key(u, v)), r)
