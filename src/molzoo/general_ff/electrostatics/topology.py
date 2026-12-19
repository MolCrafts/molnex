"""Map-ordered MolPy graphs for the isolated electrostatic model family."""

from __future__ import annotations

import hashlib
import re
from copy import copy
from dataclasses import dataclass

import molpy as mp
import numpy as np

from .. import chemistry
from ..schedule import Source
from ..validation import encode, require
from .spec import Mode

_LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{0,79}")
_FRAMES = mp.ff.charge.MultipoleFrames


def flags(rank):
    return dict(
        permanent_rank=rank, nh2=False, polarization=False, penetration=False, short_range="off"
    )


def _identity(mol):
    """Match the signed compact graph key, retaining stereo and map numbers."""
    graph = copy(mol)
    mp.core.AtomMap.identity(graph.n_atoms).assign(graph)
    mapped = mp.io.smiles.write_smiles(
        graph, canonical=True, hydrogens="explicit_all", include_stereo=True
    )
    return hashlib.sha256(encode(mapped).rstrip(b"\n")).hexdigest()


@dataclass(slots=True)
class GraphSet:
    sources: dict[str, Source]
    references: dict[str, str]
    elements: list[int]

    def context(self, rank):
        return dict(
            flags=flags(rank),
            references=self.references.copy(),
            templates={key: src.smiles for key, src in self.sources.items()},
        )


def prepare(request: dict, modes: tuple[Mode, ...]) -> GraphSet:
    """A minimal templates request may branch. A full request fixes the rank."""
    require(modes and all(isinstance(m, Mode) for m in modes), "Provide electrostatic modes")
    require(len(modes) == len(set(modes)), "Repeated electrostatic mode")
    require(type(request) is dict and "templates" in request, "Expected templates")
    given = {k: v for k, v in request.items() if k != "templates"}
    if given:
        require(
            all(encode(given) == encode(flags(m.rank)) for m in modes),
            "Topology switches conflict with the requested electrostatics",
        )
    templates = request["templates"]
    require(type(templates) is dict and templates, "Missing molecule templates")
    texts, sources, refs = {}, {}, {}
    elements = set()
    for name, text in templates.items():
        require(isinstance(name, str) and _LABEL.fullmatch(name), "Invalid compact label")
        require(type(text) is str and text, "Expected explicit mapped molecular SMILES")
        if text not in texts:
            mol = chemistry.mapped_mol(text)
            z = mol.atomic_numbers()
            degrees = mol.topology().neighbor_counts()
            require(
                2 <= mol.n_atoms <= 80
                and not mol.formal_charges().any()
                and not any(mol.atoms["isotope"])
                and (degrees <= 6).all()
                and (degrees[z == 1] == 1).all(),
                "Expected a neutral explicit molecule with 2 to 80 atoms and degree at most six",
            )
            elements.update(z.tolist())
            key = _identity(mol)
            if key not in sources:
                sources[key] = Source(text, mol)
            texts[text] = key
        refs[name] = texts[text]
        sources[refs[name]].names.append(name)
    return GraphSet(sources, refs, sorted(elements))


@dataclass(slots=True)
class SiteGraph:
    """One block's graph features and, only for nonzero rank, local axis recipes."""

    key: str
    z: np.ndarray
    features: dict
    recipe: np.ndarray | None

    @classmethod
    def create(cls, graphs, src, axes):
        mol = src.molecule
        # The compact electrostatic fits were trained on one minimum cycle basis.
        # The classical tables use all relevant rings, including tied minima.
        features = chemistry.features(mol, ring_basis="minimum")
        recipe = None
        z = mol.atomic_numbers()
        if axes:
            node = features["node"]
            recipe = _FRAMES.from_topology(
                mol.topology(),
                z,
                features["equivalent"],
                linear=node[:, 21].astype(bool),
                planar=node[:, 22].astype(bool),
            ).recipes
            require(not np.any(recipe[:, 0] == _FRAMES.THREE), "Unsupported three-site axis")
        return cls(graphs.references[src.names[0]], z, features, recipe)
