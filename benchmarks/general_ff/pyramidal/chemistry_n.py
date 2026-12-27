"""Covalent sites with a unique heavy neighbour and exchangeable hydrogen pair."""

from __future__ import annotations

from typing import NamedTuple

import molpy as mp

from chemistry import features, mapped_mol

FAMILIES = ("amide", "conjugated", "amine")


class Site(NamedTuple):
    family: str
    nitrogen: int
    heavy: int
    h1: int
    h2: int


PRIMARY = mp.perceive.SmartsPattern("[#7;!a;D3](~[#1])(~[#1])-[!#1]")
AMIDE = mp.perceive.SmartsPattern("[#7;!a;D3](~[#1])(~[#1])-[#6;D3]=[#8,#16;D1]")


def sites(mol, eq):
    atoms = mol.atoms
    if mol.formal_charges().any() or any(atoms["isotope"]) or any(atoms["sdf_radical"]):
        return []
    candidates = PRIMARY.find_matches(mol)
    if not candidates:
        return []
    amides = {match.atoms[0].row for match in AMIDE.find_matches(mol)}
    conjugated = mp.perceive.perceive_conjugated_bonds(mol)
    found = []
    for match in candidates:
        n, h1, h2, other = match.atoms
        # The two SMARTS embeddings that exchange the H atoms define one site.
        if h1.row > h2.row or eq[h1.row] != eq[h2.row]:
            continue
        if n.row in amides:
            key = "amide"
        elif conjugated[mol.bond_between(n, other).row]:
            key = "conjugated"
        else:
            key = "amine"
        found.append(Site(key, n.row, other.row, h1.row, h2.row))
    return sorted(found, key=lambda site: site.nitrogen)


def parse(smiles):
    mol = mapped_mol(smiles)
    # Frozen R1 and compact exports use the same single-basis features as
    # the signed multi-frame panels in deformation.frozen.
    g = features(mol, ring_basis="minimum")
    return mol, g, sites(mol, g["equivalent"])
