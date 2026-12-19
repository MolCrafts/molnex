"""Infer neutral molecular graphs from the public coordinates and check public identity metadata.

The integers in this particular archive are opaque keys. Require a stable
explicit-H graph and independent connectivity criteria. Never construct a
force field from a PubChem record with a disagreeing formula.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from long_range.quality import DATA, PROTOCOL
from nonbonded.descriptors import DEFAULTS
from nonbonded.identity import digest, key, parse, read, save

TERMINAL_O = mp.perceive.SmartsPattern("[#7;+1]~[#8;D1]")
QUALITY = "e9105d524a527076209e7de0397d42c0a8af9129c35bd615e41d81dff76f624c"
API = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/"
PROPERTIES = "/property/Charge,MolecularFormula,SMILES/JSON"


def build(item, scale=1.30):
    mol = chemistry.geometry_graph(item["z"], item["x"], scale)
    chemistry.localize(mol, charge=0)
    if chemistry.numbers(mol) != item["z"]:
        raise ValueError("Element order changed")
    terminals = defaultdict(list)
    for match in TERMINAL_O.find_matches(mol):
        nitrogen, oxygen = match.atoms
        order = mol.bond_between(nitrogen, oxygen)["bond_number"]
        terminals[nitrogen.row].append((order, oxygen.row))
    nitro = False
    charges = mol.formal_charges()
    space = mp.Box(mp.core.Cell.undefined())
    for center, atoms in terminals.items():
        if len(atoms) != 2:
            continue
        (first, short), (second, long) = sorted(atoms, reverse=True)
        a, b = space.bond_lengths(mol.coords, [(center, short), (center, long)])
        if not (
            (first, second) == (2, 1)
            and 1.10 < a <= b < 1.40
            and charges[short] + charges[long] == -1
        ):
            raise ValueError("Inconsistent nitro geometry or formal charge")
        nitro = True
    return mol, nitro


def graph(item):
    m, repair = build(item)
    adj = chemistry.adjacency(m)
    for factor in (1.20, 1.25):
        other, again = build(item, factor)
        if (
            key(other) != key(m)
            or repair != again
            or not np.array_equal(adj, chemistry.adjacency(other))
        ):
            raise ValueError("Ambiguous connectivity")
    raw = mp.io.smiles.write_smiles(
        mp.perceive.remove_hydrogens(m),
        canonical=True,
        hydrogens="organic_subset",
        include_stereo=False,
    )
    if key(m) != key(chemistry.read_graph(raw)):
        raise ValueError("Canonical representation")
    formal = bool(m.formal_charges().any())
    mp.core.AtomMap.identity(m.n_atoms).assign(m)
    mapped = mp.io.smiles.write_smiles(
        m, canonical=False, hydrogens="explicit_all", include_stereo=True
    )
    obj = parse(mapped)
    if obj["z"] != item["z"] or obj["net"] or obj["key"] != key(m):
        raise ValueError("Graph serialization changed")
    return dict(raw=raw, formal=formal, nitro=repair, graph=obj)


def same_formula(item, record):
    """Compare all explicit atoms, allowing a registry's element order."""
    text = record.get("MolecularFormula")
    if not isinstance(text, str) or not text:
        return False
    frame = mp.Frame(blocks={"atoms": {"atomic_number": np.asarray(item["z"], dtype=np.int64)}})
    return mp.Atomistic.from_frame(frame).matches_formula(text)


def public(src, url):
    if not src.exists():
        for k in range(5):
            time.sleep(0.35)
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "MolNex geometry quality check"}
                )
                with urllib.request.urlopen(req, timeout=20) as stream:
                    b = stream.read()
                if "PropertyTable" not in json.loads(b):
                    raise ValueError("Response is not a property record")
                src.write_bytes(b)
                break
            except urllib.error.HTTPError as e:
                if e.code in {400, 404}:
                    save(src, dict(missing=e.code))
                    break
                if k == 4:
                    raise
            except OSError:
                if k == 4:
                    raise
            time.sleep(2**k)
    return read(src).get("PropertyTable", {}).get("Properties", [])


def run(root):
    info = read(root / "records/quality.json", QUALITY)
    if info["data"] != DATA or info["protocol"] != PROTOCOL or info["worst_internal"] > 1e-6:
        raise ValueError("Changed molecular geometry")
    inputs = info["inputs"]
    folder = root / "resources"
    by_id = {}
    weights = {}
    for start in range(0, len(inputs), 20):
        members = sorted(inputs)[start : start + 20]
        path = folder / f"cid-{start}.json"
        records = public(path, API + "cid/" + ",".join(members) + PROPERTIES)
        if set(members) != {str(r["CID"]) for r in records}:
            raise ValueError("Missing identifiers")
        weights[path.name] = digest(path)
        for r in records:
            uid = str(r["CID"])
            by_id[uid] = same_formula(inputs[uid], r)
    print("identifier formula match", len(by_id), sum(by_id.values()), flush=True)
    table = {}
    for uid, item in inputs.items():
        bad = sorted(set(item["z"]) - set(DEFAULTS))
        if bad:
            table[uid] = dict(unsupported=bad)
            continue
        try:
            table[uid] = graph(item)
        except ValueError as error:
            table[uid] = dict(unresolved=str(error))
            print(uid, table[uid], flush=True)
    print(Counter("graph" in x for x in table.values()), flush=True)
    for i, (uid, d) in enumerate(table.items()):
        if "graph" not in d:
            continue
        query = urllib.parse.quote(d["raw"], safe="")
        dst = folder / f"smiles-{uid}.json"
        results = public(dst, API + "smiles/" + query + PROPERTIES)
        weights[dst.name] = digest(dst)
        hits = []
        for v in results:
            if (
                same_formula(inputs[uid], v)
                and int(v.get("Charge", 1)) == 0
                and key(chemistry.read_graph(v["SMILES"])) == d["graph"]["key"]
            ):
                hits.append(v["CID"])
        d["registry"] = hits
        if not hits or d["formal"] or i % 10 == 0:
            print(i, uid, d["raw"], hits, d["formal"], flush=True)
    good = [d for d in table.values() if "graph" in d]
    stats = dict(
        verified=sum(bool(x["registry"]) and not x["formal"] for x in good),
        from_geometry=len(good),
        formal=sum(x["formal"] for x in good),
        nitro=sum(x["nitro"] for x in good),
        missing=sum(not x["registry"] for x in good),
        raw_id_match=sum(by_id.values()),
    )
    print(
        stats,
        save(
            root / "records/graphs.json",
            dict(
                quality=QUALITY,
                stats=stats,
                code=digest(Path(__file__)),
                molpy=mp.__version__,
                cid_formula=by_id,
                files=weights,
                table=table,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
