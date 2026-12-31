"""Bind an exported charge table to a real-unit LAMMPS full-style data file.

No model or engine is loaded. Supply an explicit numeric type-to-atomic-number
map. Molecule IDs, atom IDs, elements and covalent connectivity must match.
Bond orders, stereochemical identity, potential settings and units still need
verification by the owner of the input deck.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import tempfile
from pathlib import Path

import molpy as mp

import chemistry
from chemistry import mapped_mol

MODELS = {
    "lammps-real-reference-charge-v1": {"b8mg"},
    "lammps-real-fixed-table-v1": {"b8m", "b8m-physical"},
}


def pairs(values):
    d = dict(values)
    if len(d) != len(values):
        raise ValueError("Duplicate JSON key")
    return d


def load(raw):
    return json.loads(raw, object_pairs_hook=pairs)


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def read_record(table, name, expected):
    path = table / "records" / name
    raw = path.read_bytes()
    if checksum(raw) != expected["records"][name]:
        raise ValueError("File differs from export receipt " + name)
    return raw


def mapping(table):
    receipt = (table / "export.json").read_bytes()
    summary = load(receipt)
    req = load(read_record(table, "request.json", summary))
    definitions = load(read_record(table, "templates.json", summary))
    if (
        summary["profile"] != req["profile"]
        or summary["model"] not in MODELS.get(req["profile"], set())
        or req["electrostatics"]
        != {"permanent_rank": 0, "polarization": False, "penetration": False}
        or set(summary["native"]) != {"charges.in"}
        or type(req["net_charge"]) is not int
        or type(req["electrostatics"]["permanent_rank"]) is not int
        or req["electrostatics"]["polarization"] is not False
        or req["electrostatics"]["penetration"] is not False
        or summary.get("units", "real") != "real"
        or summary.get("neural_calls_per_step", 0) != 0
    ):
        raise ValueError("Expected a static charge export")
    sites = {}
    edges = set()
    seen = set()
    copies = 0
    for item in req["templates"]:
        name = item["name"]
        mol = mapped_mol(item["smiles"])
        info = definitions[name]
        q = info["q_e"]
        z = info["z"]
        if (
            name in seen
            or (
                "canonical" in info
                and info["canonical"]
                != mp.io.smiles.write_smiles(
                    mol, canonical=True, hydrogens="organic_subset", include_stereo=True
                )
            )
            or z != [a["atomic_number"] for a in mol.atoms]
            or len(q) != len(z)
            or not all(type(v) in (float, int) and math.isfinite(v) for v in q)
            or info["molecules"] != len(item["ids"])
            or chemistry.net_charge(mol) != info["formal"]
            or abs(math.fsum(q) - info["formal"]) > 1e-10
        ):
            raise ValueError("Inconsistent molecule " + name)
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_+.-]+", name)
            or not item["ids"]
        ):
            raise ValueError("Invalid template identifier or empty template")
        seen.add(name)
        local_edges = [(b.itom.row, b.jtom.row) for b in mol.bonds]
        for n, ids in enumerate(item["ids"], 1):
            copies += 1
            for i, (k, v, u) in enumerate(zip(ids, z, q, strict=True), 1):
                if type(k) is not int or k in sites or k <= 0:
                    raise ValueError("Repeated or bad mapped site")
                sites[k] = (v, u, name, n, i)
            for i, j in local_edges:
                left, right = ids[i], ids[j]
                edges.add((left, right) if left < right else (right, left))
    if (
        not sites
        or copies != summary["molecules"]
        or max(sites) != len(sites)
        or summary.get("atoms", len(sites)) != len(sites)
        or set(definitions) != seen
        or not abs(summary.get("charge_sum", req["net_charge"]) - req["net_charge"])
        <= 1e-10 * copies
        or abs(math.fsum(v[1] for v in sites.values()) - req["net_charge"]) > 1e-10 * copies
    ):
        raise ValueError("Incomplete site mapping")
    # Validate each opened file against its receipt and iterate the two rows in lockstep.
    tsv = table / "records/charges.tsv"
    script = table / "native/charges.in"
    with tsv.open("rb") as t, script.open("rb") as engine:
        validated(t, summary["records"]["charges.tsv"])
        validated(engine, summary["native"]["charges.in"])
        if (
            t.readline().rstrip(b"\r\n") != b"id\tatomic_number\tq_e\ttemplate\tcopy\tmap"
            or not engine.readline().startswith(b"#")
            or engine.readline().rstrip(b"\r\n")
            != f'if "$(count(all)) != {len(sites)}" then "quit 1"'.encode("ascii")
        ):
            raise ValueError("Wrong charge table or include header")
        for k, line, command in zip(range(1, len(sites) + 1), t, engine, strict=True):
            atom, z, q, name, n, i = line.rstrip(b"\r\n").split(b"\t")
            if (
                int(atom) != k
                or sites[k] != (int(z), float(q), name.decode("ascii"), int(n), int(i))
                or command.rstrip(b"\r\n") != f"set atom {k} charge {float(q):.17g}".encode("ascii")
            ):
                raise ValueError("Charge table and template disagree")
    return sites, edges, checksum(receipt)


def validated(stream, expected):
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError("File differs from export receipt " + Path(stream.name).name)
    stream.seek(0)


class DataBinding:
    """Bind a model's independent atom and molecule map to MolPy's source rows."""

    def __init__(self, sites, edges, types):
        if (
            not isinstance(types, dict)
            or not types
            or any(
                not isinstance(k, str)
                or not re.fullmatch(r"[1-9]\d*", k)
                or type(v) is not int
                or v < 1
                for k, v in types.items()
            )
        ):
            raise ValueError("Supply numeric atom types mapped to positive atomic numbers")
        if not sites or set(sites) != set(range(1, len(sites) + 1)):
            raise ValueError("Expected a complete map of atom IDs")
        self.types = {int(k): v for k, v in types.items()}
        self.sites = sites
        self.edges = set(edges)

    def verify(self, frame):
        atoms = frame["atoms"]
        ids = atoms["id"].tolist()
        copies, molecules = {}, {}
        for i, mol, t in zip(ids, atoms["mol_id"].tolist(), atoms["type_id"].tolist(), strict=True):
            site = self.sites[i]
            if mol <= 0 or self.types.get(t) != site[0]:
                raise ValueError("Wrong molecule ID or element")
            key = site[2:4]
            if copies.setdefault(key, mol) != mol or molecules.setdefault(mol, key) != key:
                raise ValueError("Molecule IDs do not match the copies")
        remaining = self.edges.copy()
        if "bonds" in frame:
            bonds = frame["bonds"]
            for i, j in zip(bonds["atomi"], bonds["atomj"], strict=True):
                link = tuple(sorted((ids[i], ids[j])))
                if link not in remaining:
                    raise ValueError("Duplicate or unmapped bond")
                remaining.remove(link)
        if remaining:
            raise ValueError("Covalent connectivity differs from the map")

    def rewrite(self, source, dest):
        edit = mp.io.lammps.LammpsChargeEditor({k: site[1] for k, site in self.sites.items()})
        source_hash = hashlib.sha256()
        for line in source:
            source_hash.update(line)
            dest.write(edit.rewrite(line))
        self.verify(edit.finish())
        return source_hash.hexdigest()


def apply(raw, sites, edges, types):
    dest = io.BytesIO()
    DataBinding(sites, set(edges), types).rewrite(io.BytesIO(raw), dest)
    return dest.getvalue()


def bind(table, source, types, target):
    if target.exists() or target.is_symlink():
        raise ValueError("Choose an unused path for the new data file")
    sites, edges, receipt = mapping(table)
    spec = types.read_bytes()
    binding = DataBinding(sites, edges, load(spec))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        file = Path(tmp) / "data"
        with source.open("rb") as stream, file.open("xb") as dest:
            original = binding.rewrite(stream, dest)
        with file.open("rb") as output:
            stamp = hashlib.file_digest(output, "sha256").hexdigest()
        os.link(file, target)
    return dict(
        receipt=receipt,
        source=original,
        types=checksum(spec),
        atoms=len(sites),
        bonds=len(binding.edges),
        output=stamp,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("table", "source", "types", "target"):
        parser.add_argument(key, type=Path)
    opts = parser.parse_args()
    try:
        print(json.dumps(bind(opts.table, opts.source, opts.types, opts.target), indent=2))
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, OverflowError) as exc:
        parser.error(str(exc))
