"""Public, locally generated rigid conformers independent of training and label files."""

from __future__ import annotations

from functools import lru_cache

import molpy as mp
import numpy as np

import chemistry
from extended_box import export
from nonbonded.identity import parse

PILOT = ("methanol", "ethanol", "butane")
BASE = {
    "methanol": "CO",
    "ethanol": "CCO",
    "butane": "CCCC",
    "ether": "CCOCC",
    "benzene": "c1ccccc1",
    "nma": "CC(=O)NC",
    "dmso": "CS(=O)C",
    "dmp": "COP(=O)(O)OC",
    "halo": "ClCCF",
}
SETTINGS = {
    "P0": ("30A", 0, True),
    "P1": ("30A", 1, True),
    "S1": ("30A", 1, False),
    "S2": ("60A", 2, False),
    "P2": ("60A", 2, True),
}
BOX = 28.0


@lru_cache(maxsize=None)
def molecule(name):
    if name == "water":
        sm = "[O:1]([H:2])[H:3]"
        x = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.927297, 0.0]])
    else:
        m = mp.perceive.add_hydrogens(chemistry.read_graph(BASE[name]))
        chemistry.relax(m, 137, max_steps=1000)
        mp.core.AtomMap.identity(m.n_atoms).assign(m)
        sm = mp.io.smiles.write_smiles(
            m, canonical=False, hydrogens="organic_subset", include_stereo=True
        )
        if parse(sm)["z"] != [v["atomic_number"] for v in m.atoms]:
            raise ValueError("Template order")
        x = m.coords
    return sm, mp.op.center_points(x)[0]


def geometry(name):
    sym, dry = molecule(name)
    water, wet = molecule("water")
    center = np.array([0.11, 12.8, 11.35])
    mol1 = mp.op.transform_points(dry, np.eye(3), center)
    mol2 = mp.op.transform_points(
        dry, mp.op.rotvec_to_matrix([0.6, -0.31, 0.82]), [8.05, 14.56, 14.12]
    )
    drop = mp.op.transform_points(
        wet, mp.op.rotvec_to_matrix([-0.5, 0.7, -1.2]), center + [0.0, 0.5, -0.75]
    )
    for k in np.arange(2.2, 12.0, 0.025):
        first = mp.op.transform_points(drop, np.eye(3), [-k, 0.0, 0.0])
        if mp.Box(mp.core.Cell.undefined()).pairwise_distances(mol1, first).min() > 2.10:
            break
    else:
        raise ValueError("No well-separated solvent geometry")
    last = mp.op.transform_points(
        wet, mp.op.rotvec_to_matrix([0.8, 0.28, -0.21]), [11.45, 3.18, 14.23]
    )
    return [
        dict(name=name, smiles=sym, copies=np.stack([mol1, mol2]).tolist()),
        dict(name="water", smiles=water, copies=np.stack([first, last]).tolist()),
    ]


def sample(name, mode, *, steps=0, transform="initial"):
    short, rank, polar = SETTINGS[mode]
    if (short, rank, polar) not in export.MODES:
        raise ValueError("Undeclared comparison")
    groups = geometry(name)
    speeds = {
        name: [[0.0025, 0.001, -0.0018], [-0.0025, -0.001, 0.0018]],
        "water": [[0.0012, -0.003, 0.0022], [-0.0012, 0.003, -0.0022]],
    }
    if transform == "translate":
        for row in groups:
            row["copies"] = (
                np.asarray(row["copies"]) + [BOX + 0.71, -BOX - 0.62, 0.94]
            ).tolist()
    elif transform == "reorder":
        groups.reverse()
        for row in groups:
            row["copies"].reverse()
            speeds[row["name"]].reverse()
    elif transform != "initial":
        raise ValueError("Unknown symmetry operation")
    return dict(
        templates=groups,
        box_A=BOX,
        steps=steps,
        save_every=max(1, steps // 4),
        permanent_rank=rank,
        polarization=polar,
        penetration=True,
        short_range=short,
        velocity_A_fs=speeds,
    )
