"""Compile the preselected 78xC architecture to independent gas16 tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from native_release import finite
from native_tables import inference
from nonbonded import pair_export
from nonbonded.identity import digest, read, save
from radial_roles import check, overlap, train
from split_readout import curves, fit, routed, sliced, source
from split_readout import kernel as k
from split_readout.kernel import checked


def inventory(root, old, short, pin):
    train.sealed(root, pin)
    fixed, projection, _ = fit.load(old, check.WEIGHT)
    with np.load(root / "release/readout.npz", allow_pickle=False) as values:
        w = values["coefficients"]
    np.testing.assert_array_equal(fixed[:, 0], w[:, 0])
    return (
        w,
        projection,
        {mode: source.pair_weights(short, 78, mode) for mode in ("static", "mutual")},
    )


def choose(state, profile, elements):
    w, projection, short = state
    result = sliced.validate(routed.select(w, projection, elements, profile), elements, profile)
    if profile != "J":
        result["short"] = short[routed.MODES[profile]]
    return result


def create(weights, folder, profile, elements, state, pin):
    checked(not folder.exists(), "Existing subset")
    settings = choose(state, profile, elements)
    permanent, _, files = routed.planning(weights, elements, ["J"])
    checked(not any(p.startswith("60A/") for p in files), "Accidental baseline")
    folder.mkdir(parents=True)
    inference.copy_selection(weights, folder / "weights", dict(files=files))
    np.savez(folder / "head.npz", **settings)
    return save(
        folder / "subset.json",
        dict(
            profile=profile,
            elements=elements,
            release=pin,
            files=files,
            short=None if profile == "J" else source.RELEASE[78],
            static=fit.STATIC,
            head=digest(folder / "head.npz"),
            retained_graph=permanent["retained_r1_parameters"],
            weight_bytes=(folder / "head.npz").stat().st_size
            + sum((folder / "weights" / p).stat().st_size for p in files),
        ),
    )


def load(folder, token, profile, elements, pin):
    record = read(folder / "subset.json", token)
    sliced.contents(folder, record)
    weights = folder / "weights"
    graphs = routed.Graphs(weights, elements, ["J"])
    checked(
        record["profile"] == profile
        and record["elements"] == elements
        and record["release"] == pin
        and record["short"] == (None if profile == "J" else source.RELEASE[78])
        and record["static"] == fit.STATIC
        and record["files"] == graphs.files
        and record["head"] == digest(folder / "head.npz")
        and record["retained_graph"] == graphs.plan["retained_r1_parameters"],
        "Inconsistent physical subset",
    )
    with np.load(folder / "head.npz", allow_pickle=False) as values:
        parts = dict(values)
    if profile != "J":
        short = parts.pop("short")
        checked(short.shape == (1024, 4) and np.isfinite(short).all(), "Bad 78A short range")
        graphs.matrices[routed.MODES[profile]] = short
        graphs.short = {routed.MODES[profile]: record["short"]}
    graphs.enabled = (profile,)
    return Generator(graphs, profile, sliced.validate(parts, elements, profile), pin)


class Generator(routed.Routed):
    def __init__(self, graphs, profile, reduced, stamp):
        super().__init__(graphs, profile, reduced, stamp)
        self.model = "off" if profile == "J" else "78A"
        self.info.update(
            model="radial_roles",
            short_range=None if profile == "J" else source.RELEASE[78],
            parents=["R1", "72A/r2_k_joint"] + ([] if profile == "J" else ["78A/" + self.mode]),
            rates=[] if profile == "J" else list(overlap.RATES),
            code=digest(Path(__file__)),
            overlap=digest(overlap.__file__),
            routing=digest(routed.__file__),
        )

    def tables(self, items, mode):
        tables = super().tables(items, mode)
        first = next(iter(tables.values()))
        if self.config != "J":
            first.pop("split_coefficients")
        coefficients = self.full[:, :, :, 0]
        if self.config != "J":
            coefficients = np.concatenate(
                [coefficients, self.full[:, :, :, curves.PROFILES.index(self.config)]], axis=-1
            )
        first["radial_readout"] = coefficients.tolist()
        return tables


def adjusted(r, a, b, electric, *, taper, cut):
    checked(
        len(a) in (11, 15) and len(b) == 7 and k.STOP < taper < cut,
        "Unexpected native radial table",
    )
    energy, force = pair_export.pair_value(r, a[:7], b, electric, taper=taper, cut=cut)
    c = np.asarray(a[7:])
    base, gradient = curves.basis(r)
    energy = energy + base @ c[:4]
    force = force + gradient @ c[:4]
    if len(c) > 4:
        pose, slope = overlap.basis(r)
        energy = energy + pose @ c[4:]
        force = force + slope @ c[4:]
    return energy, force


def write_curves(folder, tables, on, *, taper, cut):
    checked(
        len(tables) == 2 and on and (taper, cut) == finite.GAS_WINDOWS["gas16"],
        "Only paired points",
    )
    l, r = tables.values()
    co = np.asarray(l["radial_readout"])
    na, nb = len(l["z"]), len(r["z"])
    checked(
        co.shape in ((na, nb, 4), (na, nb, 8)) and np.isfinite(co).all(),
        "Wrong active coefficients",
    )
    lines, keys = [], {}
    with (folder / "system.table").open("w") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: dual radial readout\n")
        for i, j in np.ndindex((na, nb)):
            x, y = (l, i), (r, j)
            a = np.r_[finite.pair(x, y), co[i, j]]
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


def analytic(xyz, n, co):
    x = torch.tensor(xyz, dtype=torch.float64, requires_grad=True)
    r = torch.linalg.vector_norm(x[:, None, n:] - x[:, :n, None], dim=-1)
    w = torch.tensor(co, dtype=x.dtype)
    tables = k.radial(r, k.constants()[0])[0]
    if w.shape[-1] == 8:
        extra = overlap.radial(r, x.new_tensor(overlap.RATES))[0]
        tables = torch.cat([tables, extra], dim=-1)
    energy = (w.unsqueeze(0) * tables).sum((1, 2, 3))
    gradient = -torch.autograd.grad(energy.sum(), x)[0]
    return energy.detach().numpy(), gradient.detach().numpy()
