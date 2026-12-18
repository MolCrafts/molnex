"""Materialize the selected graph columns and a single compact correction per pair."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from generalization.organic import RADII
from native_release import finite
from nonbonded import pair_export
from nonbonded.identity import digest
from paired_overlap import kernel
from radial_roles import export as subsets
from split_readout import routed, source
from split_readout.kernel import checked


def inventory(w, projection, short):
    return (
        kernel.expand(w),
        projection,
        {mode: source.pair_weights(short, 78, mode) for mode in ("static", "mutual")},
    )


def load(folder, token, profile, elements, pin):
    # Use the existing projection, axis recipes and selected 78A weight layout.
    old = subsets.load(folder, token, profile, elements, pin)
    return Generator(old.graphs, profile, old.reduced, pin)


class Generator(routed.Routed):
    def __init__(self, graphs, profile, reduced, stamp):
        super().__init__(graphs, profile, reduced, stamp)
        self.model = "off" if profile == "J" else "78A"
        for key in ("centers", "switch"):
            self.info.pop(key)
        self.info.update(
            model="paired_overlap",
            short_range=None if profile == "J" else source.RELEASE[78],
            parents=["R1", "72A/r2_k_joint"] + ([] if profile == "J" else ["78A/" + self.mode]),
            scales=list(kernel.SCALES),
            radii=[RADII[z] for z in graphs.elements],
            normal=kernel.NORMAL,
            code=digest(Path(__file__)),
            contact=digest(kernel.__file__),
            routing=digest(routed.__file__),
        )

    def tables(self, items, mode):
        tables = super().tables(items, mode)
        left = next(iter(tables.values()))
        # routed.Routed already summed j and t-j. MD consumes only four coefficients.
        left["contact_readout"] = left.pop("split_coefficients")
        return tables


def adjusted(r, a, b, electric, *, taper, cut):
    checked(
        len(a) == 12
        and len(b) == 7
        and kernel.SUPPORT < taper < cut
        and 2 * min(kernel.RADII_Z) <= a[7] <= 2 * max(kernel.RADII_Z)
        and np.isfinite(a).all(),
        "Bad contact row",
    )
    v, f = pair_export.pair_value(r, a[:7], b, electric, taper=taper, cut=cut)
    val, slope = kernel.basis(r, a[7])
    return v + val @ a[8:], f + slope @ a[8:]


def write_curves(folder, tables, on, *, taper, cut):
    checked(
        len(tables) == 2 and on and (taper, cut) == finite.GAS_WINDOWS["gas16"],
        "Only paired gas16 points",
    )
    left, right = tables.values()
    co = np.asarray(left["contact_readout"])
    na, nb = len(left["z"]), len(right["z"])
    checked(co.shape == (na, nb, 4) and np.isfinite(co).all(), "Bad radii or readout")
    lines, keys = [], {}
    with (folder / "system.table").open("x") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: paired contact readout\n")
        for i, j in np.ndindex((na, nb)):
            x, y = (left, i), (right, j)
            size = RADII[left["z"][i]] + RADII[right["z"][j]]
            a = np.r_[finite.pair(x, y), size, co[i, j]]
            b = finite.pair(y, x)
            key = (*a, *b)
            if key not in keys:
                name = f"C{len(keys)}"
                n = pair_export.emit_curve(
                    f,
                    name,
                    a,
                    b,
                    finite.ELECTRIC,
                    taper=taper,
                    cut=cut,
                    evaluate=adjusted,
                    refine_first=True,
                )
                keys[key] = (name, n)
            lines.append(f"pair_coeff {i + 1} {na + j + 1} table system.table {keys[key][0]}")
    return lines, keys


def analytic(xyz, left, right):
    """Independent Cartesian derivative, including internal torques of both fragments."""
    x = torch.tensor(xyz, dtype=torch.float64, requires_grad=True)
    n = len(left["z"])
    r = torch.linalg.vector_norm(x[:, None, n:] - x[:, :n, None], dim=-1)
    size = x.new_tensor([[RADII[i] + RADII[j] for j in right["z"]] for i in left["z"]])
    val, _ = kernel.radial(r, size)
    co = x.new_tensor(left["contact_readout"])
    checked(co.shape == (*size.shape, 4) and r.shape[1:] == size.shape, "Wrong exported atom order")
    energy = (co * val).sum((1, 2, 3))
    gradient = -torch.autograd.grad(energy.sum(), x)[0]
    return energy.detach().numpy(), gradient.detach().numpy()
