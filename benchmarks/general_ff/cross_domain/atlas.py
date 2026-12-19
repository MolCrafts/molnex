"""Read the pinned NCI Atlas. Bond graphs are reconstructed from checked name templates.

The 'system_names' columns are unordered in parts of the archive. Assigning the
first name to fragment A would silently exchange a number of molecules. All
matches below use the printed charge and the molecular graph of each actual
selection. The numerical reference is never used to resolve a name or bond.
"""

from __future__ import annotations

import argparse
import tarfile
from collections import Counter, defaultdict
from copy import copy
from functools import lru_cache
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from nonbonded.identity import adj, digest, hashtext, pair, parse, read, register, save
from nonbonded.panel_des import bare

ARCHIVE = "59d23432a1273b4a796d1efb2d99b7dd744ac40cb430a755ecd35cea68e9288c"
NAMES = "b1bfcba77a4f98dbb07d64a9434f6b8150c27ea4e6e144364428e56f0b946a49"
SPEC = "d6bd1ffac44f737715848a195957d8154b3fcc010493c358ee5361067b23d675"
VERSION = "1816bfc72609d7deb1d4f93ab9e27eb13bb44bec"
SETS = {
    "D1200": (1200, 1),
    "D442x10": (442, 10),
    "HB300SPXx10": (300, 10),
    "HB375x10": (375, 10),
    "IHB100x10": (100, 10),
    "R739x5": (739, 5),
    "SH250x10": (250, 10),
}
DOMAIN = frozenset(("H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"))


def unpack(archive):
    if (
        digest(archive) != ARCHIVE
        or (archive.parent / "version").read_text().strip() != VERSION
    ):
        raise ValueError("Different NCIAtlas version")
    data = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            k = member.name
            if (
                member.isfile()
                and k.startswith(("geometries/", "tables/"))
                and k.endswith(
                    (".xyz", "_benchmark.txt", "_system_names.txt", "_DFT_results.txt")
                )
            ):
                if k in data:
                    raise ValueError(k)
                data[k] = tar.extractfile(member).read().decode()
    if sum(k.endswith(".xyz") for k in data) != 19565:
        raise ValueError("Unexpected archive coverage")
    return data


def entries(v):
    return [
        line.strip().split("\t") for line in v.splitlines() if line and not line.startswith("#")
    ]


def fields(inputs, label):
    name = "NCIA_" + label
    stem = f"tables/{name}/{name}"
    vals = entries(inputs[stem + "_benchmark.txt"])
    refs = {k: float(v) for k, v in vals if k != "system"}
    names = {k: v.split(" ... ") for k, v in entries(inputs[stem + "_system_names.txt"])}
    counts = Counter(k.split("_")[0] for k in names)
    n, m = SETS[label]
    if set(refs) != set(names) or len(counts) != n or set(counts.values()) != {m}:
        raise ValueError(("Curve count", label, len(names), Counter(counts.values())))
    dft = {}
    if label in ("R739x5", "D1200", "D442x10", "SH250x10"):
        data = inputs[stem + "_DFT_results.txt"]
        head, *rows = entries(data)
        if "def2-QZVP" not in data or head[0] != "system":
            raise ValueError(name)
        c = head.index("wB97M-V")
        dft = {r[0]: float(r[c]) for r in rows}
        if set(dft) != set(refs):
            raise ValueError("Missing DFT")
    return names, refs, dft


def selection(text):
    a = text.split("-")
    if len(a) > 2:
        raise ValueError(text)
    return tuple(range(int(a[0]) - 1, int(a[-1])))


def frame(raw, tag, ref):
    with mp.io.xyz.XyzReader(mp.io.Text(raw)) as reader:
        reader.set_plain(True)
        (structure,) = reader
    head = structure.meta["comment"]
    rec = dict(v.split("=") for v in head.split())
    n = structure["atoms"].n_rows
    names = [selection(rec["selection_" + j]) for j in "ab"]
    net = tuple(int(rec["charge_" + j]) for j in "ab")
    if (
        names[0] + names[1] != tuple(range(n))
        or not all(names)
        or sum(net) != int(rec["charge"])
    ):
        raise ValueError(("Fragment selection", tag, head))
    label = float(rec["benchmark_Eint"])
    if rec["benchmark_unit"] != "kcal/mol" or abs(label - ref) > 0.000501:
        raise ValueError(("Inconsistent energy", tag, label, ref))
    scale = float(rec["scaling"])
    if abs(int(tag.split("_")[1]) * 0.01 - scale) > 1e-7:
        raise ValueError(("Scale", tag, scale))
    symbols = tuple(structure["atoms"]["element"].tolist())
    x = structure.coords
    if x.shape != (n, 3) or not np.isfinite(x).all() or not np.isfinite(label):
        raise ValueError(tag)
    if mp.Box(mp.core.Cell.undefined()).pair_distance_bounds(x)[0] < 0.35:
        raise ValueError(("Overlapping sites", tag))
    return dict(
        symbols=symbols,
        x=x,
        net=net,
        n=len(names[0]),
        group=rec["group"],
        scale=scale,
        delta=abs(label - ref),
    )


@lru_cache(None)
def template(smiles):
    m = mp.perceive.add_hydrogens(chemistry.read_graph(smiles))
    topology = m.topology()
    orig = topology.bonds().tolist()
    frame = m.to_frame()
    mp.Element.fill_symbols(frame)
    syms = tuple(frame["atoms"]["element"].tolist())
    if topology.n_components != 1 or any(m.atoms["sdf_radical"]):
        raise ValueError(("Unresolved valence", smiles))
    return m, orig, syms, bare(syms, orig)


@lru_cache(None)
def match(smiles, symbols, net, edges):
    m, orig, syms, query = template(smiles)
    if (
        chemistry.net_charge(m) != net
        or Counter(syms) != Counter(symbols)
        or len(edges) != len(orig)
    ):
        return None
    order = chemistry.correspondence(query, bare(symbols, edges), stereo=False)
    if not order:
        return None
    if sorted(order) != list(range(len(symbols))):
        raise ValueError("Missing atom")
    mapped = copy(m)
    mp.core.AtomMap([i + 1 for i in order]).assign(mapped)
    s = mp.io.smiles.write_smiles(
        mapped, canonical=True, hydrogens="explicit_all", include_stereo=True
    )
    raw = parse(s)
    frame = mp.Frame({"atoms": {"atomic_number": np.asarray(raw["z"])}})
    mp.Element.fill_symbols(frame)
    if (
        raw["net"] != net
        or frame["atoms"]["element"].tolist() != list(symbols)
        or adj(edges) != adj(raw["bonds"])
    ):
        raise ValueError("Graph round trip")
    return s


def match_one(name, mapping, symbols, net, x):
    if name not in mapping:
        return None
    s = mapping[name]
    mol, orig, z, _ = template(s)
    if net != chemistry.net_charge(mol) or Counter(symbols) != Counter(z):
        return None
    sites = bare(symbols, ())
    sites.coords = np.asarray(x, dtype=float)
    graph = mp.perceive.perceive_connectivity_by_count(sites, len(orig))
    bonds, contacts = mp.Box(mp.core.Cell.undefined()).covalent_ratio_bounds(
        sites.coords, graph, sites.covalent_radii()
    )
    if bonds is None:
        return None
    top = bonds[1]
    bottom = contacts[0] if contacts is not None else 9.0
    if top > 1.34 or bottom < 1.12:
        return None
    edges = tuple(map(tuple, graph.bonds().tolist()))
    key = match(s, symbols, net, edges)
    return None if key is None else (key, top, bottom)


def assign(names, row, mapping):
    net, x, z, n = row["net"], row["x"], row["symbols"], row["n"]
    options = {}
    for swapped in (False, True):
        u, v = names[::-1] if swapped else names
        a = match_one(u, mapping, z[:n], net[0], x[:n])
        b = match_one(v, mapping, z[n:], net[1], x[n:])
        if a and b:
            k = (parse(a[0])["key"], parse(b[0])["key"])
            options.setdefault(k, (swapped, a, b))
    if len(options) != 1:
        return None
    return next(iter(options.values()))


def extract(root, base):
    if digest(root / "evidence/acceptance.md") != SPEC:
        raise ValueError("Wrong analysis plan")
    mapping = read(Path(__file__).with_name("templates.json"), NAMES)
    inputs = unpack(base / "repo.tar.gz")
    record = []
    misses = []
    npz = []
    cat = {}
    pos = 0
    checks = defaultdict(list)
    identity = {}
    for label, (n, m) in SETS.items():
        names, refs, dft = fields(inputs, label)
        types = Counter()
        for tag, pair_names in sorted(names.items()):
            path = "geometries/NCIA_" + label + "/" + tag + ".xyz"
            row = frame(inputs[path], tag, refs[tag])
            checks["reference"].append(row["delta"])
            if len(pair_names) != 2:
                raise ValueError(tag)
            reason = None
            missing = sorted(set(row["symbols"]) - DOMAIN)
            if missing:
                reason = "element:" + ",".join(missing)
            elif min(row["n"], len(row["symbols"]) - row["n"]) < 2:
                reason = "monatomic"
            else:
                assignment = assign(pair_names, row, mapping)
                if not assignment:
                    reason = "topology"
            if reason:
                types[reason] += 1
                misses.append(dict(label=label, tag=tag, names=pair_names, reason=reason))
                continue
            flipped, a, b = assignment
            left, right = [register(cat, t[0]) for t in (a, b)]
            k = pair(cat[left]["key"], cat[right]["key"])
            group = label + "/" + tag.split("_")[0]
            if identity.setdefault(group, k) != k:
                raise ValueError(("Different identity on one curve", group))
            types["kept"] += 1
            checks["longest"].append(max(a[1], b[1]))
            checks["shortest"].append(min(a[2], b[2]))
            checks["reversed"].append(flipped)
            x = row["x"]
            record.append(
                dict(
                    label=label,
                    tag=tag,
                    group=row["group"],
                    curve=group,
                    scale=row["scale"],
                    names=pair_names,
                    reversed=flipped,
                    left=left,
                    right=right,
                    pair=hashtext(k),
                    start=pos,
                    atoms=len(x),
                    n=row["n"],
                )
            )
            npz.append((x, refs[tag], dft.get(tag, 0.0), tag in dft))
            pos += len(x)
        print(label, dict(types), flush=True)
    if len(record) + len(misses) != 19565 or any(
        not np.isfinite(v).all() for v in checks.values()
    ):
        raise ValueError("Incomplete extraction")
    out = root / "records"
    file = out / "atlas.npz"
    x, y, z, mask = zip(*npz, strict=True)
    np.savez(
        file,
        coords=np.concatenate(x),
        cc=np.asarray(y),
        dft=np.asarray(z),
        dft_valid=np.asarray(mask),
    )
    if any(not np.isfinite(v).all() for v in (np.asarray(y), np.asarray(z))):
        raise ValueError("Non-finite labels")
    summary = dict(
        kept=len(record),
        excluded=len(misses),
        max_reference=max(checks["reference"]),
        max_bond=max(checks["longest"]),
        min_nonbond=min(checks["shortest"]),
        mapped_in_reverse=sum(checks["reversed"]),
        catalog=len(cat),
        pairs=len(set(identity.values())),
        curves=len(identity),
    )
    stamp = save(
        out / "atlas.json",
        dict(
            summary=summary,
            templates=NAMES,
            version=VERSION,
            source=ARCHIVE,
            program=digest(Path(__file__)),
            catalog=cat,
            records=record,
            missing=misses,
            arrays=digest(file),
        ),
    )
    print(summary, stamp, flush=True)
    print(
        "topology",
        Counter(tuple(v["names"]) for v in misses if v["reason"] == "topology").most_common(15),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    extract(a.root, a.base)
