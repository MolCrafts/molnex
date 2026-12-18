"""Load only the verified training-side static tables, coordinates and molecular dipoles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deformation import dataset, frozen
from field_response.common import require
from nonbonded.identity import digest, read

FRAMES = "6b4e27919ffae4541a7186abb0e253ed1d7cd6653ac8200ce7f82576e6eb8545"
STATIC = "6ae61817f92afd92a4f4eef6923bc729b80781d245af03162a3d36efa13de18a"


# The input receipts above are immutable. Authenticate the writers recorded in
# those receipts, independently of the current MolPy readers.
PRODUCERS = {
    ("frames", FRAMES, dataset): "5d1a52c5e04c627382444faecac5c54fc112a2497e3a2d7f4d44db690b8ffb46",
    ("static", STATIC, frozen): "69fc190b746808956ced6dee5599dc9d1db2c3cf844e52896f19979074dc30d3",
}


@dataclass(frozen=True)
class Graph:
    z: np.ndarray
    edges: np.ndarray
    bonds: np.ndarray
    nodes: np.ndarray
    eq: np.ndarray
    axes: np.ndarray
    state: np.ndarray

    @property
    def q(self):
        return self.state[:, 0]

    @property
    def h(self):
        return self.state[:, 6:]

    @property
    def coeff(self):
        return self.state[:, 1:6]


@dataclass(frozen=True)
class Example:
    uid: str
    net: int
    split: str
    g: Graph
    x: np.ndarray
    target: np.ndarray
    eligible: bool


def load_arrays(folder, stem, token, code):
    info = read(folder / (stem + ".json"), token)
    path = folder / (stem + ".npz")
    require(
        info["program"] == PRODUCERS[stem, token, code]
        and info["roster"] == dataset.ROSTER
        and info["arrays"] == digest(path),
        "Changed " + stem,
    )
    with np.load(path, allow_pickle=False) as p:
        return info, dict(p)


def cases(root, include_conflicts=False):
    folder = Path(root) / "records"
    a, m = load_arrays(folder, "static", STATIC, frozen)
    b, d = load_arrays(folder, "frames", FRAMES, dataset)
    require(
        a["graphs"] == len(b["records"]) == len(b["quality"]) and a["model"] == frozen.R1,
        "Static count",
    )
    records = dataset.inputs(root)
    start = edge = frame = offset = 0
    rows = []
    for r, t, v in zip(b["records"], records, b["quality"], strict=True):
        n = len(r["z"])
        e = len(r["bonds"])
        k = r["frames"]
        require(r == dict(t, start=frame, offset=offset), "Runtime roster order")
        j = slice(start, start + n)
        g = Graph(
            np.array(r["z"]),
            m["edges"][edge : edge + e],
            np.array(r["bonds"]),
            m["nodes"][j],
            m["eq"][j],
            m["axes"][j],
            m["states"][j],
        )
        x = d["coords"][offset : offset + n * k].reshape(k, n, 3)
        y = d["dipoles"][frame : frame + k]
        require(
            abs(g.q.sum() - r["net"]) < 1e-9 and x.shape == (k, n, 3) and y.shape == (k, 3),
            "Malformed frame",
        )
        if v["eligible"] or include_conflicts:
            rows.append(Example(r["uid"], r["net"], r["split"], g, x, y, v["eligible"]))
        start += n
        edge += e
        frame += k
        offset += n * k
    require(
        len(m["states"]) == start
        and len(m["edges"]) == edge
        and len(d["coords"]) == offset
        and len(d["dipoles"]) == frame,
        "Incomplete arrays",
    )
    return rows


def project(x, w):
    return (x - w["center"]) @ w["pcs"]


def pca(rows, rank=32):
    require(
        len(rows) > 0 and all(r.split == "fit" and r.eligible for r in rows),
        "PCA must be training only",
    )
    h = np.concatenate([r.g.h for r in rows])
    center = h.mean(0)
    h = h - center
    eig, basis = np.linalg.eigh(h.T @ h)
    return dict(
        center=center,
        pcs=basis[:, -rank:] / np.sqrt(512),
        coverage=np.array(eig[-rank:].sum() / eig.sum()),
    )
