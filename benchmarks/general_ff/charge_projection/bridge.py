"""Frozen one-pass graph features, with the same response model used by study 132."""

from __future__ import annotations

import numpy as np

from charge_projection import transfer
from compact_response import encoder, readout
from deformation import basis, frozen, response
from field_response.common import require
from medium import shards
from reference import ELEMENTS
from response_population import evaluate


def load(a):
    large, info = shards.load(
        a.base / "shards/b8m", ELEMENTS, "quadrupole", expected_hash=frozen.R1
    )
    small = encoder.prior(a.student)
    w = {
        "shared": readout.restore(a.compact)["shared"],
        "r1": dict(basis.geometry(a.dev), **response.chosen(a.dev)),
    }
    require(info["retained"] == 37226250 and tuple(w) == transfer.BASES, "Wrong model versions")
    return large, small, w


def sections(models, rows, cap=1024):
    full, small, _ = models
    for start in range(0, len(rows), 256):
        subset = rows[start : start + 256]
        for j, graphs, predictions in frozen.grouped(subset, full, cap):
            for index, (graph, out, b) in enumerate(
                zip(graphs, predictions, encoder.joint(small, graphs), strict=True)
            ):
                cases = evaluate.tables(graph, out, b)
                i = start + j + index
                require(
                    all(
                        np.allclose(g.q.sum(), rows[i]["net"], atol=1e-10, rtol=0)
                        for g in cases.values()
                    ),
                    "Net mismatch",
                )
                yield i, {k: cases[k] for k in transfer.BASES}
