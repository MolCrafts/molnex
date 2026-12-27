"""Normalize explicit atom maps for inference and retain the exact return permutation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement

import molpy as mp
import numpy as np

import chemistry
from chemistry import mapped_mol
from native_release import finite
from split_readout import routed
from split_readout.kernel import checked

PLAN = "67441b9aea7fef96f231a0327deae87f4021f21249742281fb3146ae36fe99c2"


def mapped_template(smiles):
    mol = mapped_mol(smiles)
    checked(chemistry.net_charge(mol) == 0, "Expected a neutral graph")

    def key(a):
        return mp.io.smiles.write_smiles(
            a, canonical=True, hydrogens="explicit_all", include_stereo=True
        )

    normal = key(mol)
    query = chemistry.read_graph(normal)
    checked(
        query is not None
        and key(query) == normal
        and query.n_atoms == mol.n_atoms
        and query.n_bonds == mol.n_bonds,
        "Cannot preserve graph in canonical explicit-H form",
    )
    order = chemistry.correspondence(query, mol)
    checked(sorted(order) == list(range(mol.n_atoms)), "Inexact atom or stereo match")
    checked(key(chemistry.reorder(mol, order)) == normal, "Canonical graph changed")
    for i, j in enumerate(order):
        node = query.atoms[i]
        src = mol.atoms[j]
        checked(
            (src["atomic_number"], src.get("formal_charge", 0), src.get("isotope", 0))
            == (node["atomic_number"], node.get("formal_charge", 0), node.get("isotope", 0)),
            "Element or formal charge changed",
        )
    mp.core.AtomMap.identity(query.n_atoms).assign(query)
    for bond in query.bonds:
        b = mol.bond_between(mol.atoms[order[bond.itom.row]], mol.atoms[order[bond.jtom.row]])
        checked(b is not None and b["bond_type"] == bond["bond_type"], "Bond order changed")
    canonical = mp.io.smiles.write_smiles(
        query, canonical=False, hydrogens="explicit_all", include_stereo=True
    )
    packed = mapped_mol(canonical)
    checked(key(packed) == normal, "Atom map transfer failed")
    return canonical, np.asarray(order, dtype=int), [a["atomic_number"] for a in packed.atoms]


@dataclass(frozen=True)
class Request:
    arm: str
    elements: list[int]
    items: dict
    records: list
    templates: tuple[str, ...]
    types: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]
    offsets: tuple[int, ...]

    def plan(self):
        return dict(
            spec=PLAN,
            profile="gas16",
            branch=self.arm,
            elements=self.elements,
            graphs=len(self.templates),
            copies=len(self.items),
            atoms=self.offsets[-1],
            template_pairs=[list(v) for v in self.pairs],
            molecule_pairs=len(self.items) * (len(self.items) - 1) // 2,
            active=routed.sizes(self.elements, self.arm),
            network_calls_per_step=0,
            steps=0,
        )

    def blocks(self):
        for a, b in combinations(range(len(self.types)), 2):
            i, j = self.types[a], self.types[b]
            yield a, b, (min(i, j), max(i, j)), i > j

    def order(self):
        return np.concatenate([np.asarray(rec["input_ids"], int) - 1 for rec in self.records])

    def restore(self, v):
        x = np.asarray(v)
        checked(
            x.ndim >= 1 and len(x) == self.offsets[-1],
            "Expected a per-atom quantity in engine order",
        )
        return x[mp.core.AtomMap(self.order() + 1).rows]


def decode(req):
    checked(
        isinstance(req, dict)
        and set(req) == {"molecules", "branch", "profile", "steps"}
        and isinstance(req["branch"], str)
        and req["branch"] in routed.MODES
        and req["profile"] == "gas16"
        and type(req["steps"]) is int
        and req["steps"] == 0,
        "Supply a gas16 J, S or P single point",
    )
    mode = routed.MODES[req["branch"]] or "static"

    def validated(groups):
        return finite.decode(
            dict(mode=mode, profile="gas16", steps=0, molecules=groups), dinitrogen=True
        )

    raw = validated(req["molecules"])
    source = []
    records = []
    elements = set()
    offsets = [0]
    for name, (s, x) in raw.items():
        canonical, order, z = mapped_template(s)
        elements.update(z)
        source.append(dict(smiles=canonical, xyz=x[0][order].tolist()))
        start = offsets[-1]
        offsets.append(start + len(order))
        records.append(
            dict(
                name=name,
                input_smiles=s,
                template=canonical,
                input_ids=(order + start + 1).tolist(),
                engine_first=start + 1,
                z=z,
            )
        )
    items = validated(source)
    graphs = tuple(sorted(set(row["template"] for row in records)))
    ids = tuple(graphs.index(row["template"]) for row in records)
    count = Counter(ids)
    pairs = tuple(
        (i, j)
        for i, j in combinations_with_replacement(range(len(graphs)), 2)
        if i != j or count[i] > 1
    )
    result = Request(
        req["branch"], sorted(elements), items, records, graphs, ids, pairs, tuple(offsets)
    )
    routed.subset(result.elements)
    model = np.concatenate([x[0] for _, x in items.values()])
    original = np.concatenate([x[0] for _, x in raw.values()])
    np.testing.assert_array_equal(original, result.restore(model))
    checked(
        set(result.order()) == set(range(len(model)))
        and set(result.pairs) == {tag for _, _, tag, _ in result.blocks()},
        "Missing or duplicated graph contacts",
    )
    return result
