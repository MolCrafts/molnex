"""Read one compact response fit and convert one input graph to static geometry coefficients."""

from __future__ import annotations

import numpy as np

from compact_response import encoder, fit
from deformation import basis, records, response
from field_response.common import require
from nonbonded.identity import digest, read
from predict import axes_for

FITTED = "d79ce72c1897f0bf5953d221ad359bffddc944b0c2040c58f4d6c14467c6cf24"


def restore(root):
    p = root / "records/response.npz"
    h = read(p.with_suffix(".json"), FITTED)
    require(
        h["archive"] == encoder.ARCHIVE
        and h["spec"] == fit.SPEC == digest(root / "evidence/spec.md")
        and h["program"] == digest(fit.__file__)
        and h["module"] == digest(encoder.__file__)
        and h["shape"] == basis.SHAPE_125
        and h["basis"] == basis.BASIS_125
        and h["arrays"] == digest(p),
        "Wrong response weights",
    )
    with np.load(p, allow_pickle=False) as f:
        return {
            v: {k.split(".")[1]: f[k] for k in f if k.startswith(v + ".")}
            for v in encoder.VARIANTS
        }


def table(g, y, rank, w, mode):
    n = encoder.RANK[rank]
    require(
        mode in fit.ARMS and n > 0 and y.shape[1] == 1 + n + len(w["center"]),
        "Wrong motion profile",
    )
    state = np.column_stack((y[:, : n + 1], np.zeros((len(y), 5 - n)), y[:, n + 1 :]))
    graph = records.Graph(
        g["z"].numpy(),
        g["edge"].numpy(),
        g["pairs"].numpy(),
        g["node"].numpy(),
        g["equivalent"].numpy(),
        axes_for(g).numpy(),
        state,
    )
    return response.export(graph, w, w[mode])
