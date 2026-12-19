"""Generate paired static and inducible parameter tables from one pass per graph.

The original state is retained for the short-range descriptors. Only the
deployed charge and penetration exponent change. Calculations are restricted
to isolated molecular graphs and the signed gas-phase comparisons in 78.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from axes import recipes
from cloud_fit import sites
from coupled_fit import fields
from cross_domain.freeze import PROJECTION
from fixed_fit import publish
from fixed_fit.contract import digest, require
from generalization import channels
from medium_fit import geometry, kernel
from native_release import export
from native_tables import inference
from rank_coulomb import freeze, selection
from static_cloud import lookup


def corrected(weights, elements, static, mode, token):
    if mode == "joint":
        meta = fields.binding(static, token)
        require(meta["approved"], "Unselected static branch")
        plan = selection.plan(weights, elements, 2, "joint")
        arm = plan["arm"]
        path = f"72A/{arm}.npy"
        require(
            plan["files"][path] == digest(weights / path)
            and digest(weights / "72A/projection.npz") == PROJECTION
            and meta["arm"] == arm,
            "Static readout mismatch",
        )
        w = selection.unpack(np.load(weights / path, allow_pickle=False), arm.split("_")[1])
        np.testing.assert_array_equal(w, freeze.recover(static, fields.BRANCH, token))
        return w, meta
    require(mode in ("original", "diagnostic") and token is None, "Unsupported control")
    if mode == "original":
        return np.zeros((256, 2)), dict(branch="R1", approved=False)
    plan = lookup.plan(weights, elements)
    path = f"31B/{lookup.ARM}.npy"
    require(
        plan["files"][path] == digest(weights / path)
        and digest(weights / "31B/projection.npz") == PROJECTION,
        "Wrong control",
    )
    return np.load(weights / path, allow_pickle=False), dict(
        branch="31B", approved=False, weights=lookup.SIGNED
    )


def readouts(root, token, static):
    info = publish.header(root, token, "78A")
    require(
        info["protocol"] == fields.SPEC
        and info["origin"]["static"] == static
        and info["origin"]["initial"] == geometry.BASE
        and static["approved"]
        and info["projection"] == PROJECTION,
        "Wrong static and short-range combination",
    )
    output = {}
    for key, arm in info["choice"].items():
        normal = key in kernel.MODES
        require(
            (normal and arm in kernel.ARMS[2:] and arm.endswith("_" + key))
            or (not normal and key == arm and key in kernel.ARMS[:2]),
            "Changed short-range branch",
        )
        output[key] = publish.weights(root, info, arm, {(1024, 4)})
    require(set(output) == set((*kernel.MODES, *kernel.ARMS[:2])), "Incomplete branch pair")
    return output


class Generator:
    def __init__(self, a, elements):
        self.cache = {}
        self.net, self.t, initial, config = geometry.load(a.weights, elements)
        self.original = {m: initial[:, j] for j, m in enumerate(kernel.MODES)}
        self.w, self.origin = corrected(a.weights, elements, a.static, a.mode, a.release)
        self.effective = a.mode == "diagnostic"
        self.model = "78A" if a.fitted else "60A"
        require(digest(a.weights / "60A/projection.npz") == PROJECTION, "Changed transform")
        self.matrices = readouts(a.root, a.fitted, self.origin) if a.fitted else self.original
        self.info = dict(
            source=geometry.BASE,
            static=self.origin,
            radial=a.fitted or geometry.BASE,
            elements=elements,
            retained=config["p"]["retained_r1_parameters"],
            transform=PROJECTION,
            code=digest(Path(__file__)),
        )

    @torch.inference_mode()
    def isolated(self, smiles):
        if smiles not in self.cache:
            info, g, ties, r, h = inference.evaluate_graph(smiles, self.net)
            state = inference.describe(smiles, info, ties, r, h)
            coeff = r["physical"]["coefficients"].numpy()
            axis = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
            base = dict(state[0], recipe=axis.tolist(), coeff=coeff.tolist())
            require(
                base["net"] == 0
                and set(base["z"]) <= set(self.info["elements"])
                and coeff.shape == (len(base["z"]), 5)
                and np.isfinite(coeff).all(),
                "Unknown molecule or rank",
            )
            descriptor = sites.table_input(base, h, self.t)
            deployed = fields.table(base, descriptor, self.w, self.effective)
            qk = np.column_stack((deployed["q"], deployed["grid"]))
            require(
                all(np.ptp(qk[ties == z], axis=0).max() < 1e-10 for z in np.unique(ties)),
                "Broken symmetry",
            )
            self.cache[smiles] = (state, deployed, h)
        return self.cache[smiles]

    def scalar(self, smiles, matrices=None):
        state, site, h = self.isolated(smiles)
        weights = self.matrices if matrices is None else matrices
        return site, {k: channels.parameters(state[0], h, self.t, w) for k, w in weights.items()}

    def tables(self, items, mode):
        require(mode in kernel.MODES and len(items) == 2, "Only the paired S2/P2 gas dimer tables")
        scans = {s: self.isolated(s) for s, _ in items.values()}
        original = {s: v[0] for s, v in scans.items()}
        raw = export.specialize(
            items, original, mode, self.matrices[mode], self.t, False, dinitrogen=True
        )
        for name, (s, _) in items.items():
            t = raw[name]
            site = scans[s][1]
            require(
                t["z"] == site["z"]
                and t["core"] == site["core"]
                and (("alpha" in t) == (mode == "mutual")),
                "Changed atom, core or polarization",
            )
            if mode == "mutual":
                np.testing.assert_array_equal(t["alpha"], site["alpha"])
            t.update({k: site[k] for k in ("q", "grid", "recipe", "coeff")})
        return raw
