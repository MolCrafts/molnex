"""Validate explicit mapped molecule templates and group identical mapped graphs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import molpy as mp

import axes
from field_response.common import require
from predict import axes_for, graph
from pyramidal import chemistry_n as cn

SPEC = "524474df59a9a5e2bdc91f629967a86482dae580db10039857944b3c09fd8bae"
R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
GAMMA = "4e6ee42194c955ecdfdb82fe8b55298cd28fa044f0bb11cbf41af33cfb2274c9"
BRANCHES = ("point", "dipole", "quadrupole")
FLAGS = {"permanent_rank", "nh2", "polarization", "penetration", "short_range"}
UNITS = dict(
    charge="e",
    dipole="e angstrom",
    gamma="e angstrom",
    quadrupole="e angstrom^2",
    convention="Buckingham",
)
LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{0,79}\Z")


def unique(pairs):
    v = dict(pairs)
    require(len(v) == len(pairs), "Duplicate key")
    return v


def finite_only(value):
    raise ValueError(f"Nonfinite value {value}")


def load(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique, parse_constant=finite_only)


def key(obj):
    b = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(b).hexdigest()


@dataclass
class Template:
    graph: dict
    sites: list
    recipe: list
    smiles: str


@dataclass
class Topology:
    flags: dict
    refs: dict
    templates: dict

    @property
    def rank(self):
        return self.flags["permanent_rank"]

    @property
    def enabled(self):
        return self.flags["nh2"]

    @property
    def profile(self):
        return BRANCHES[self.rank]

    @property
    def elements(self):
        return sorted({z for t in self.templates.values() for z in t.graph["z"].tolist()})

    def record(self):
        return dict(
            flags=self.flags,
            templates={k: v.smiles for k, v in self.templates.items()},
            references=self.refs,
        )


def decode(obj):
    require(
        type(obj) is dict and set(obj) == FLAGS | {"templates"},
        "Provide the five switches and templates only",
    )
    flags = {k: obj[k] for k in sorted(FLAGS)}
    rank = flags["permanent_rank"]
    require(
        type(rank) is int
        and rank in (0, 1, 2)
        and type(flags["nh2"]) is bool
        and (rank > 0 or not flags["nh2"])
        and flags["polarization"] is False
        and flags["penetration"] is False
        and flags["short_range"] == "off",
        "Permanent rank 0, 1, or 2 only. NH2 requires at least rank 1.",
    )
    require(
        type(obj["templates"]) is dict and obj["templates"], "Expected named molecular templates"
    )
    records = {}
    refs = {}
    cache = {}
    for name, s in obj["templates"].items():
        require(
            isinstance(name, str)
            and LABEL.fullmatch(name)
            and type(s) is str
            and s
            and not any(a.isspace() for a in s),
            "Expected a label and one mapped SMILES",
        )
        if s in cache:
            refs[name] = cache[s]
            continue
        mol, features, sites = cn.parse(s)
        degree = mol.topology().neighbor_counts()
        numbers = mol.atomic_numbers()
        require(
            2 <= mol.n_atoms <= 80
            and not mol.formal_charges().any()
            and not any(mol.atoms["isotope"])
            and (degree <= 6).all()
            and (degree[numbers == 1] == 1).all(),
            "Expected a neutral closed-shell mapped molecule with 2 to 80 atoms",
        )
        z = numbers.tolist()
        mp.core.AtomMap.identity(mol.n_atoms).assign(mol)
        mapped = mp.io.smiles.write_smiles(
            mol, canonical=True, hydrogens="explicit_all", include_stereo=True
        )
        token = key(mapped)
        cache[s] = refs[name] = token
        if token not in records:
            g = graph(z, features)
            rule = axes_for(g).tolist() if rank else []
            if flags["nh2"]:
                for site in sites:
                    t, j, u, v = rule[site.nitrogen]
                    require(
                        t == axes.PAIR and j == site.heavy and {u, v} == {site.h1, site.h2},
                        "NH2 needs a unique heavy anchor and an equivalent H pair",
                    )
            records[token] = Template(g, sites if flags["nh2"] else [], rule, s)
    require(
        not flags["nh2"] or any(t.sites for t in records.values()),
        "No eligible NH2 sites in this request",
    )
    return Topology(flags, refs, records)


def provenance(t):
    return dict(
        spec=SPEC,
        topology=key(t.record()),
        r1=R1,
        nh2=GAMMA if t.enabled else None,
        units=UNITS,
        production=False,
    )
