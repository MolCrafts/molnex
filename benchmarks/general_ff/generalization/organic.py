"""Deterministic, isolated, small organic graphs and directed orientations.

No benchmark geometries, energies or force-field predictions are used. Only
the known graph identities enter the collision filter.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from cross_domain.reserve import skeleton_id
from generalization.shef import prior
from nonbonded.identity import hashtext, key, native_key, parse, read
from nonbonded.sources import inventory

FRAGMENTS = "0f3f840871d85280034021e5b10ed99226101957f7c046caa229dd303bf1055e"
SHEF = "94cd2342dc6f7623007197e0ec10a1c737da24c3ef20685ed7a071a5d3e28d1f"
RADII = {1: 1.20, 6: 1.70, 7: 1.60, 8: 1.55, 9: 1.50, 15: 1.95, 16: 1.8, 17: 1.8}
SEED = "general-ff-27|"


def choice(label):
    return int(hashtext(SEED + label)[:8], 16)


def unit(x):
    if mp.op.vector_lengths(np.asarray(x, dtype=float)) < 1e-8:
        raise ValueError("Undefined axis")
    return mp.op.normalize(x)


def structure(s):
    mol = mp.perceive.add_hydrogens(chemistry.read_graph(s))
    if any(mol.atoms["sdf_radical"]) or chemistry.net_charge(mol) != 0:
        raise ValueError(s)
    k = key(mol)
    seed = choice("geometry|" + k) % (2**31 - 1)
    try:
        chemistry.relax(mol, seed)
        relax = "MMFF94s"
    except chemistry.TypingError:
        chemistry.relax(mol, seed, method="UFF", max_steps=4000)
        relax = "UFF"
    x = mol.coords.copy()
    bonds, contacts = mp.Box(mp.core.Cell.undefined()).covalent_ratio_bounds(
        x, mol.topology(), mol.covalent_radii()
    )
    if bonds is None:
        raise ValueError(("No bonds", s))
    low, hi = bonds
    other = min(9.0, contacts[0]) if contacts is not None else 9.0
    if low < 0.68 or hi > 1.32 or other < 1.11:
        raise ValueError(("Implausible bonds", s, low, hi, other))
    mp.core.AtomMap.identity(mol.n_atoms).assign(mol)
    text = mp.io.smiles.write_smiles(
        mol, canonical=True, hydrogens="explicit_all", include_stereo=True
    )
    data = parse(text)
    if (
        data["key"] != k
        or data["z"] != chemistry.numbers(mol)
        or not np.isfinite(x).all()
    ):
        raise ValueError(("Topology changed", s))
    return dict(
        smiles=text,
        key=k,
        z=data["z"],
        x=mp.op.transform_points(x, np.eye(3), -mp.op.centroid(x)),
        relax=relax,
        raw=s,
        bonds=data["bonds"],
        check=[low, hi, other],
    )


def mono():
    names = read(Path(__file__).with_name("fragments.json"), FRAGMENTS)
    records = {}
    for label, values in names.items():
        for s in values:
            r = structure(s)
            slug = "u" + hashtext(r["smiles"])[:24]
            if slug in records or r["key"] in {t["key"] for t in records.values()}:
                raise ValueError("Repeated fragment " + s)
            records[slug] = dict(r, category=label)
    return records


def prior_monomers(base):
    d, _ = inventory(base)
    from nonbonded.packing import MANIFEST

    ids = set(read(base / "cache/fitting.json", MANIFEST)["records"])
    return {native_key(s) for k in ids for s in d["labels"][k].split("\n")}


def excluded(a):
    locked = read(a.root / "records/shef.json", SHEF)
    deny = prior(a.parent, a.earlier, a.atlas) | set(locked["labels"].values())
    return {skeleton_id(k) for k in deny}


if __name__ == "__main__":
    m = mono()
    print(
        mp.__version__,
        len(m),
        Counter(v["relax"] for v in m.values()),
        Counter(len(v["z"]) for v in m.values()),
    )
