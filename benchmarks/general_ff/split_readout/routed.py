"""Specialize the 88 head and load only the requested radial and polarization paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from axes import recipes
from cloud_fit import sites
from native_release import export, weights
from native_tables import inference
from nonbonded.identity import digest
from nonbonded.pair_export import common_row
from rank_coulomb import selection
from split_readout import curves, fit
from split_readout import kernel as k
from split_readout.kernel import checked

MODES = {"J": None, "S": "static", "P": "mutual"}


def subset(elements):
    checked(
        list(elements) == sorted(set(elements))
        and len(elements) > 0
        and all(type(z) is int and z in k.ELEMENTS for z in elements),
        "Unknown element combination",
    )
    rows = [k.ELEMENTS.index(z) for z in elements]
    return rows, rows + [i + len(k.ELEMENTS) for i in rows] + list(range(16, 24))


def select(matrix, transform, elements, profile):
    checked(
        profile in MODES and matrix.shape == (k.FEATURES, 3) and np.isfinite(matrix).all(),
        "Unknown readout",
    )
    rows, columns = subset(elements)
    first, second = np.triu_indices(k.WIDTH)
    take = np.flatnonzero(np.isin(first, columns) & np.isin(second, columns))
    heads = [0] if profile == "J" else [0, curves.PROFILES.index(profile)]
    reduced = matrix.reshape(len(k.CENTERS), k.TRI, 3)[:, take][:, :, heads].copy()
    params = reduced.transpose(1, 0, 2).reshape(len(take), -1).copy()
    center = transform["centers"][rows].copy()
    projection = transform["transform"].copy()
    checked(
        center.shape == (len(rows), 256)
        and projection.shape == (256, 8)
        and len(take) == len(columns) * (len(columns) + 1) // 2
        and np.isfinite(center).all()
        and np.isfinite(projection).all(),
        "Inconsistent feature slice",
    )
    return dict(parameters=params, centers=center, transform=projection)


def sizes(elements, profile):
    _, cols = subset(elements)
    checked(profile in MODES, "Unknown profile")
    width = len(cols)
    ntri = width * (width + 1) // 2
    heads = 1 + int(profile != "J")
    return dict(
        active=width,
        triangular=ntri,
        heads=heads,
        coefficients=ntri * heads * len(k.CENTERS),
        element_centers=len(elements) * 256,
        projection=256 * 8,
    )


def contract(left, right, mat, i, j, norm):
    return k.pair_basis(left[:, None], right[None], i, j, norm) @ mat


def inputs(left, right, params):
    width = left.shape[1]
    npairs = width * (width + 1) // 2
    checked(
        left.ndim == right.ndim == 2
        and width == right.shape[1]
        and params.ndim == 2
        and params.shape[0] == npairs
        and params.shape[1] in (4, 8)
        and 10 <= width <= k.WIDTH,
        "Wrong routed dimensions",
    )
    i, j = torch.triu_indices(width, width)
    norm = torch.where(i == j, 1.0, 2.0).double().sqrt()
    return (
        torch.as_tensor(left, dtype=torch.float64),
        torch.as_tensor(right, dtype=torch.float64),
        torch.as_tensor(params, dtype=torch.float64),
        i,
        j,
        norm,
    )


def pair(left, right, params, profile):
    checked(
        profile in MODES and params.shape[1] == (4 if profile == "J" else 8),
        "Profile incompatible with coefficient slice",
    )
    raw = contract(*inputs(left, right, params)).numpy()
    return raw.reshape(len(left), len(right), len(k.CENTERS), -1)


def encode(z, q, h, elements, transform):
    checked(
        len(z) == len(q) == len(h) and h.shape == (len(q), 256) and set(z) <= set(elements),
        "Graph outside requested elements",
    )
    one = np.equal.outer(z, elements).astype(float)
    params = (one, np.asarray(q), h, transform["centers"], transform["transform"])
    return k.encode(*(torch.as_tensor(x, dtype=torch.float64) for x in params)).numpy()


def planning(root, elements, profiles):
    subset(elements)
    checked(
        isinstance(profiles, (list, tuple))
        and len(profiles) > 0
        and set(profiles) <= set(MODES)
        and len(profiles) == len(set(profiles)),
        "Supply unique active profiles",
    )
    permanent = selection.plan(root, elements, 2)
    checked(
        permanent["static_readout"] == fit.STATIC
        and permanent["arm"] == "r2_k_joint"
        and permanent["development_recommendation"],
        "Unmatched charge penetration readout",
    )
    files = dict(permanent["files"])
    selected = {}
    for key in profiles:
        mode = MODES[key]
        if mode is not None:
            info = weights.matched(root, "60A", mode, 2)
            checked(info["signed"] == fit.SHORT, "Wrong 60A readout")
            selected[mode] = dict(info, version="60A")
            files.update(info["files"])
    return permanent, selected, files


class Graphs:
    def __init__(self, root, elements, profiles):
        self.elements = list(elements)
        self.enabled = tuple(profiles)
        self.plan, self.short, files = planning(root, elements, profiles)
        checked(
            all(digest(root / key) == pin for key, pin in files.items()), "Changed selected files"
        )
        self.models, self.exponent, self.projection, _ = selection.load(root, self.plan)
        self.matrices = {}
        for mode, info in self.short.items():
            w, t = weights.readout(root, info)
            for key, arr in t.items():
                np.testing.assert_array_equal(arr, self.projection[key])
            self.matrices[mode] = w
        self.files = files
        self.cache = {}

    @torch.inference_mode()
    def state(self, smiles):
        if smiles not in self.cache:
            elements = tuple(sorted(set(selection.graph(smiles)["z"])))
            checked(set(elements) <= set(self.elements), "Unplanned elements")
            info, g, ties, p, h = inference.evaluate_graph(smiles, self.models(elements))
            state = inference.describe(smiles, info, ties, p, h)
            descriptor, fields = sites.table_input(state[0], h, self.projection)
            q, grid = sites.correct(descriptor, fields, self.exponent, False)
            np.testing.assert_allclose(q, fields[:, 0], atol=1e-10, rtol=0)
            coeff = p["physical"]["coefficients"].numpy()
            axis = recipes(*(g[name].numpy() for name in ("z", "pairs", "equivalent", "node")))
            checked(
                info["net"] == 0
                and coeff.shape == (len(q), 5)
                and np.isfinite(coeff).all()
                and all(np.ptp(grid[ties == t]) < 1e-10 for t in np.unique(ties)),
                "Wrong symmetry or charge",
            )
            permanent = dict(
                q=q.tolist(), grid=grid.tolist(), recipe=axis.tolist(), coeff=coeff.tolist()
            )
            self.cache[smiles] = (state, permanent, descriptor)
        return self.cache[smiles]


class Routed:
    def __init__(self, graphs, profile, reduced, stamp):
        checked(profile in graphs.enabled and len(stamp) == 64, "Inactive branch")
        self.graphs = graphs
        self.config = profile
        self.mode = MODES[profile] or "static"
        self.model = "off" if profile == "J" else "60A"
        self.reduced = reduced
        dims = sizes(graphs.elements, profile)
        checked(
            reduced["parameters"].shape == (dims["triangular"], dims["heads"] * 4),
            "Coefficient channel mismatch",
        )
        self.info = dict(
            model="split_readout",
            profile=profile,
            readout=stamp,
            static=fit.STATIC,
            short_range=None if profile == "J" else fit.SHORT,
            parents=["R1", "72A/r2_k_joint"] + ([] if profile == "J" else ["60A/" + self.mode]),
            elements=graphs.elements,
            heads=["permanent"] + ([] if profile == "J" else ["other_" + profile.lower()]),
            parameters=dims,
            centers=list(k.CENTERS),
            switch=[k.START, k.STOP],
            code=digest(Path(__file__)),
            retained_graph=graphs.plan["retained_r1_parameters"],
            calls_per_frame=0,
        )
        self.full = None

    def tables(self, items, mode):
        checked(len(items) == 2 and mode == self.mode, "Incompatible gas16 dimer")
        states = {s: self.graphs.state(s) for s, _ in items.values()}
        features = {}
        for s, (raw, _, h) in states.items():
            features[s] = encode(raw[0]["z"], raw[0]["q"], h, self.graphs.elements, self.reduced)
        if self.config == "J":
            tables = {
                key: common_row(states[s][0][0], False, dinitrogen=True)
                for key, (s, _) in items.items()
            }
        else:
            tables = export.specialize(
                items,
                {s: state[0] for s, state in states.items()},
                mode,
                self.graphs.matrices[mode],
                self.graphs.projection,
                False,
                dinitrogen=True,
            )
        for name, (s, _) in items.items():
            tables[name].update(states[s][1])
            checked(
                ("alpha" in tables[name]) == (self.config == "P")
                and ("abcd" in tables[name]) == (self.config != "J"),
                "Disabled physical terms appeared",
            )
        a, b = [features[s] for s, _ in items.values()]
        applied = pair(a, b, self.reduced["parameters"], self.config)
        # The evidence reader uses a fixed three-column record. Inactive fields
        # are padding only. They carry neither weights nor computed predictions.
        self.full = np.zeros((*applied.shape[:-1], 3))
        self.full[:, :, :, 0] = applied[:, :, :, 0]
        if self.config != "J":
            self.full[:, :, :, curves.PROFILES.index(self.config)] = applied[:, :, :, 1]
        next(iter(tables.values()))["split_coefficients"] = applied.sum(-1).tolist()
        return tables
