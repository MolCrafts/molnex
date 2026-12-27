"""Fold the selected R1 site-pair readout into the native gas16 table.

The native integration contract stays unchanged. Only the value at a radial
knot and its derivative change. No table is assigned to an internal pair.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cloud_fit import sites
from coupled_fit import deck
from native_release import finite
from nonbonded import pair_export
from nonbonded.identity import digest
from split_readout import kernel as k
from split_readout.kernel import checked

PROFILES = ("J", "S", "P")


def combine(configuration, parts):
    checked(
        configuration in PROFILES
        and parts.ndim == 4
        and parts.shape[2:] == (len(k.CENTERS), 3)
        and np.isfinite(parts).all(),
        "Mismatched native heads",
    )
    return (
        parts[:, :, :, 0]
        if configuration == "J"
        else parts[:, :, :, 0] + parts[:, :, :, PROFILES.index(configuration)]
    )


def basis(r):
    # Use analytic positive r for both values and forces at the same spacing.
    buf = np.ascontiguousarray(np.asarray(r, dtype=np.float64))
    value, force = k.radial(torch.from_numpy(buf), torch.tensor(k.CENTERS, dtype=torch.float64))
    return value.numpy(), force.numpy()


def adjusted(r, a, b, electric, *, taper, cut):
    checked(len(a) == 7 + len(k.CENTERS) and len(b) == 7 and k.STOP < taper < cut, "Invalid curve")
    energy, force = pair_export.pair_value(r, a[:7], b, electric, taper=taper, cut=cut)
    w = np.asarray(a[7:])
    e, f = basis(r)
    return energy + e @ w, force + f @ w


def write_curves(folder, tables, on, *, taper, cut):
    checked(
        len(tables) == 2 and on and (taper, cut) == finite.GAS_WINDOWS["gas16"], "Only gas16 dimers"
    )
    left, right = tables.values()
    coefficients = np.asarray(left["split_coefficients"])
    na, nb = len(left["z"]), len(right["z"])
    checked(
        coefficients.shape == (na, nb, len(k.CENTERS)) and np.isfinite(coefficients).all(),
        "Missing radial coefficient",
    )
    lines = []
    keys = {}
    with (folder / "system.table").open("w") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: gas16 with split pair coefficients\n")
        for i in range(na):
            for j in range(nb):
                x, y = (left, i), (right, j)
                a = np.r_[finite.pair(x, y), coefficients[i, j]]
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


def sample_values(xyz, n, coefficients):
    """Re-evaluate the additional potential and forces for each atom using autograd."""
    x = torch.tensor(xyz, dtype=torch.float64, requires_grad=True)
    coef = torch.as_tensor(coefficients, dtype=torch.float64)
    d = x[:, None, n:, :] - x[:, :n, None, :]
    r = torch.linalg.vector_norm(d, dim=-1)
    e = k.radial(r, k.constants()[0])[0]
    energy = (coef[None] * e).sum((1, 2, 3))
    force = -torch.autograd.grad(energy.sum(), x)[0]
    return energy.detach().numpy(), force.detach().numpy()


class Generator:
    """Keep one graph cache across repeated poses and all three controls."""

    def __init__(self, base, config, matrix, transform, stamp, cache):
        checked(
            config in PROFILES
            and base.model == "60A"
            and base.origin["branch"] == "r2_joint"
            and base.origin["arm"] == "r2_k_joint"
            and base.origin["approved"]
            and len(stamp) == 64
            and matrix.shape == (k.FEATURES, 3)
            and np.isfinite(matrix).all(),
            "Unpaired corrections",
        )
        self.base = base
        self.config = config
        self.model = "off" if config == "J" else "60A"
        self.transform = transform
        self.site_cache = cache
        self.w = torch.tensor(matrix, dtype=torch.float64)
        self.info = dict(
            base=base.info,
            profile=config,
            model="split_readout",
            readout=stamp,
            parents=["R1", "72A/r2_k_joint"] + ([] if config == "J" else ["60A/" + self.mode]),
            centers=list(k.CENTERS),
            switch=[k.START, k.STOP],
            code=digest(Path(__file__)),
            kernel=digest(Path(k.__file__)),
            emitter=digest(Path(pair_export.__file__)),
            render=digest(Path(deck.__file__)),
            heads=["permanent"] + ([] if config == "J" else ["other_" + config.lower()]),
            calls_per_frame=0,
        )
        self.full = None

    @property
    def mode(self):
        return "mutual" if self.config == "P" else "static"

    def embedding(self, s):
        if s not in self.site_cache:
            original, site, h = self.base.isolated(s)
            descriptor, fields = sites.table_input(original[0], h, self.base.t)
            np.testing.assert_allclose(fields[:, 0], site["q"], atol=1e-11, rtol=0)
            self.site_cache[s] = k.arrays(site["z"], fields[:, 0], descriptor, self.transform)
        return self.site_cache[s]

    def tables(self, items, mode):
        checked(mode == self.mode and len(items) == 2, "Profile or fragment mismatch")
        tables = self.base.tables(items, mode)
        if self.config == "J":
            for t in tables.values():
                for label in ("abcd", "category", "blocks"):
                    t.pop(label, None)
                checked("alpha" not in t, "Polarization in permanent-only table")
        left, right = [torch.tensor(self.embedding(s)) for s, _ in items.values()]
        _, i, j, norm = k.constants()
        full = k.coefficients(left[:, None], right[None], self.w, i, j, norm)
        self.full = full.reshape(len(left), len(right), len(k.CENTERS), 3).numpy()
        first = next(iter(tables.values()))
        first["split_coefficients"] = combine(self.config, self.full).tolist()
        return tables


def prepare(path, row, gen):
    return deck.prepare(path, row, gen, gen.mode, write_curves=write_curves)
