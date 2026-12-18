"""Dipoles and electrostatic potentials of each independent exported physical profile."""

from __future__ import annotations

from dataclasses import dataclass, replace

import molpy as mp
import numpy as np
import torch

import axes
from deformation import response
from field_response.common import require
from reference import COULOMB, DEBYE
from verify_permanent import single_esp

RADII = ("1.6", "2.0")
TYPES = ("effective", "point", "dipole", "quad", "density")
SHIFTED = ("dipole", "quad", "density")
METHODS = tuple(k + "_" + t for k in ("r1", "prior") for t in TYPES) + tuple(
    k + "_shape_" + t for k in ("r1", "shared", "physical") for t in SHIFTED
)


@dataclass(frozen=True)
class Moments:
    q: np.ndarray
    mu: np.ndarray
    theta: np.ndarray
    shell: np.ndarray | None


def moments(x, recipe, tables, extra):
    local, mask = axes.basis(torch.as_tensor(x), torch.as_tensor(recipe))
    items = {}
    for name, table in tables.items():
        a, b = axes.moments(torch.as_tensor(table[:, 2:7]), local, mask)
        mu, theta = a.numpy(), b.numpy()
        q = table[:, 1]
        zeros = np.zeros_like(mu)
        none = np.zeros_like(theta)
        items[name + "_effective"] = Moments(table[:, 0], zeros, none, None)
        items[name + "_point"] = Moments(q, zeros, none, None)
        items[name + "_dipole"] = Moments(q, mu, none, None)
        items[name + "_quad"] = Moments(q, mu, theta, None)
        items[name + "_density"] = Moments(q, mu, theta, table[:, 7:17])
    for name, update in extra.items():
        alt = "r1" if name == "r1" else "prior"
        for kind in SHIFTED:
            old = items[alt + "_" + kind]
            items[name + "_shape_" + kind] = replace(old, mu=old.mu + update)
    require(list(items) == list(METHODS), "Profile order")
    return items


def geometry(x, g, w):
    t = response.export(g, w, w["all"])
    return response.corrections(t, x)


def potential(x, grid, moments):
    """Buckingham convention with the per-profile shell populations and net charge."""
    probes = mp.ff.charge.EspGrid(grid, x, coulomb=COULOMB)
    columns = []
    for item in moments.values():
        multipoles = mp.ff.charge.AtomicMultipoles(item.mu, item.theta)
        core, shells = item.q, None
        if item.shell is not None:
            populations, widths = np.split(item.shell, 2, axis=1)
            shells = mp.ff.charge.SlaterShells(populations, widths)
            core = shells.core_charges(item.q)
        columns.append(probes.density_potential(core, shells, multipoles))
    return np.column_stack(columns)


def dipole(x, moments):
    charges = np.stack([item.q for item in moments.values()])
    physical = np.stack([item.mu for item in moments.values()])
    return mp.ff.charge.molecular_dipoles(x, charges, physical) * DEBYE


def crosscheck(x, grid, z, moments):
    """Independent unfactored tensor expression in the original field code."""
    oracle = []
    pos, pts, atomic = (torch.as_tensor(t) for t in (x, grid, z))
    for m in moments.values():
        if m.shell is None:
            # Infinite width limit with finite exponent. No finite density near probes.
            pop = (atomic - torch.as_tensor(m.q))[:, None]
            width = torch.full_like(pop, 1024.0)
        else:
            pop, width = torch.as_tensor(m.shell).chunk(2, dim=1)
        oracle.append(
            single_esp(
                pos, pts, atomic, pop, width, torch.as_tensor(m.mu), torch.as_tensor(m.theta)
            ).numpy()
        )
    gap = float(abs(np.column_stack(oracle) - potential(x, grid, moments)).max())
    require(gap < 1e-8, "Inconsistent potential")
    return gap
