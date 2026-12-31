"""Convert an optional three-ligand coefficient row into the existing native 129 format."""

from types import SimpleNamespace

import molpy as mp
import numpy as np
import torch

import reference as ref
from axis_balance import static
from deformation import response, shape
from deformation_native import codec
from field_response.common import require
from three_axis import forecast, moments

BOUNDS = np.array([*static.BOUNDS, 2.0, 1.0, 2.0, 0.50])
COSINES = (-0.50, -0.40, -0.30, -0.20)


def parameters(row, values, radius, cosine):
    n = len(row["z"])
    sites = np.zeros((n, 7))
    if values is not None:
        _, center, outer = static.identity(row)
        stretch, bend, plane, offset = values
        sites[outer, 0] = stretch
        sites[center, 1] = bend
        sites[center, 3] = plane
        sites[outer, 6] = offset
    paths = shape.paths(SimpleNamespace(z=row["z"], bonds=np.asarray(row["bonds"])))
    data = dict(
        sites=sites.tolist(), lengths=[radius] * len(row["bonds"]), cosines=[cosine] * len(paths[0])
    )
    return codec.parse(row, data, "all")


def apply(row, settings):
    ident = static.identity(row)
    if ident is None or ident[0] not in settings:
        return row, parameters(row, None, 1.45, -0.4)
    d = settings[ident[0]]
    p = np.array(d["parameters"], dtype=float)
    require(
        p.shape == (9,) and np.all(abs(p) <= BOUNDS) and d["cosine"] in COSINES, "Outside bounds"
    )
    np.testing.assert_allclose(static.extract(row), d["prior"], rtol=0, atol=1e-10)
    updated = static.write(row, p[:5])
    return updated, parameters(updated, p[5:], d["radius"], d["cosine"])


def signals(row, table, x, grids):
    mu, theta = moments.lab(row, torch.from_numpy(x))
    m = mu.numpy() + response.corrections(table, x[None])[0]
    q = np.asarray(row["q"])
    return (
        mp.ff.charge.molecular_dipoles(x, q, m) * ref.DEBYE,
        *(forecast.esp(g, x, q, m, theta.numpy()) for g in grids),
    )
