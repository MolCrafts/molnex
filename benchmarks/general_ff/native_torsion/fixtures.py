"""Four preselected host topologies. Only the host supplies bonded parameters."""

from __future__ import annotations

from functools import lru_cache

import molpy as mp
import numpy as np

import chemistry
from native_flexible import fixtures as stars
from native_torsion import topology
from nonbonded.identity import parse
from nonbonded.pair_export import MASS

ORGANIC = {
    "methanol": ("CO", ("c3", "oh", "h1", "h1", "h1", "ho")),
    "ethane": ("CC", ("c3", "c3", *["hc"] * 6)),
    "dme": ("COC", ("c3", "os", "c3", *["h1"] * 6)),
    "ethanol": ("CCO", ("c3", "c3", "oh", "hc", "hc", "hc", "h1", "h1", "ho")),
}


def host(path):
    return stars.check(path)


@lru_cache(maxsize=None)
def template(name):
    if name == "water":
        s, terms, x = stars.row(name)
        return s, dict(terms, dihedrals=[]), mp.op.center_points(x)[0]
    raw, types = ORGANIC[name]
    m = mp.perceive.add_hydrogens(chemistry.read_graph(raw))
    chemistry.relax(m, 137, max_steps=1000)
    mp.core.AtomMap.identity(m.n_atoms).assign(m)
    s = mp.io.smiles.write_smiles(
        m, canonical=False, hydrogens="organic_subset", include_stereo=True
    )
    x = m.coords
    x, _ = mp.op.center_points(x)
    return s, stars.valence(m, types, topology.paths(s, x[None], 2)), x


def sample(name, mode, *, shift=False, steps=0, omit=False, dt=0.05):
    short, rank, mutual = stars.export.MODES[mode]
    positions = [[0.28, 14.5, 13.1], [6.05, 14.1, 13.3], [0.11, 9.9, 13.2], [4.8, 10.0, 13.0]]
    coords = []
    masses = []
    terms = {}
    templates = []
    for label in (name, "water"):
        s, terms[label], x = template(label)
        copies = []
        for _ in range(2):
            i = len(coords)
            rotate = mp.op.rotvec_to_matrix(
                np.array([0.07, 0.27, -0.54]) + i * np.array([0.91, -0.21, 0.49])
            )
            distortion = 0.004 * np.sin(0.3 + np.arange(x.size).reshape(x.shape) + 2.37 * i)
            y = mp.op.transform_points(x + distortion, rotate.T, positions[i])
            coords.append(y)
            masses.extend(MASS[z] for z in parse(s)["z"])
            if shift:
                y = mp.op.transform_points(y, np.eye(3), [25.72, -31.32, 9.133])
            copies.append(y.tolist())
        templates.append(dict(name=label, smiles=s, copies=copies))
    vel = np.asarray(
        mp.md.MaxwellBoltzmann(110.0, units="real", seed=137, remove_com=True).velocities(
            np.concatenate(coords), np.asarray(masses)
        )
    )
    at = 0
    parts = {}
    for item in templates:
        m = np.array(item["copies"]).shape
        size = m[0] * m[1]
        parts[item["name"]] = vel[at : at + size].reshape(m).tolist()
        at += size
    return dict(
        templates=templates,
        box_A=28.0,
        velocity_A_fs=parts,
        steps=steps,
        save_every=steps // 8 if steps else 1,
        short_range=short,
        penetration=True,
        permanent_rank=rank,
        polarization=mutual,
        timestep_fs=dt,
        harmonic=terms,
        scale14=dict(topology.OMITTED if omit else topology.SCALED),
    )
