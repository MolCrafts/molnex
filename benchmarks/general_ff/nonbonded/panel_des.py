"""Read the DES370K CSV and verify every geometry against its companion V2000 file."""

from __future__ import annotations

import argparse
import csv
import io
import time
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from nonbonded.identity import adj, digest, explicit, flush, key, parse, register

SOURCE = "34e36d0a6a19e67b51d17e466dc2cd98200101e4f42768c23f8c774edb94f5a0"
SAPT = (
    "sapt_es",
    "sapt_ex",
    "sapt_ind",
    "sapt_exind",
    "sapt_delta_HF",
    "sapt_disp",
    "sapt_exdisp_os",
    "sapt_exdisp_ss",
    "sapt_all",
)
GROUPS = ("qm_opt_dimer", "md_dimer", "md_nmer", "md_solvation")


def bare(elements, edges):
    """Element-labelled connectivity, ignoring all chemical and stereo labels."""
    n = len(elements)
    frame = mp.Frame({"atoms": {"element": list(elements), "h_count": np.zeros(n, np.int32)}})
    mp.Element.fill_atomic_numbers(frame)
    mol = mp.Atomistic.from_frame(frame)
    if len(edges):
        pairs = np.asarray(edges)
        if (
            pairs.shape != (len(edges), 2)
            or pairs.dtype.kind not in "iu"
            or pairs.min() < 0
            or pairs.max() >= n
        ):
            raise ValueError("Invalid fragment connectivity")
        topology = mp.Topology(n)
        topology.add_bonds(pairs)
        if topology.n_bonds != len(edges):
            raise ValueError("Repeated fragment bond")
        mol.assign_connectivity(topology)
    return mol


@lru_cache(maxsize=None)
def mapped(s, charge, elements, edges):
    m = mp.perceive.add_hydrogens(explicit(s))
    orig = m.topology().bonds().tolist()
    frame = m.to_frame()
    mp.Element.fill_symbols(frame)
    source = frame["atoms"]["element"].tolist()
    if len(source) != len(elements) or len(orig) != len(edges) or chemistry.net_charge(m) != charge:
        raise ValueError(("Different graph", s, charge, elements, edges))
    if tuple(source) == elements and adj(orig) == adj(edges):
        order = tuple(range(len(source)))
    else:
        order = chemistry.correspondence(bare(source, orig), bare(elements, edges), stereo=False)
    if len(set(order)) != len(source) or adj([(order[i], order[j]) for i, j in orig]) != adj(edges):
        raise ValueError(("Nonisomorphic", s, charge, elements, edges))
    mp.core.AtomMap([i + 1 for i in order]).assign(m)
    smiles = mp.io.smiles.write_smiles(
        m, canonical=True, hydrogens="explicit_all", include_stereo=True
    )
    check = parse(smiles)
    target = mp.Frame({"atoms": {"element": list(elements)}})
    mp.Element.fill_atomic_numbers(target)
    if (
        check["key"] != key(m)
        or check["z"] != target["atoms"]["atomic_number"].tolist()
        or adj(check["bonds"]) != adj(edges)
    ):
        raise ValueError(("Mapped round trip", s, smiles))
    return smiles


def check_geometry(z, r):
    g = int(r["geom_id"])
    raw = z.read("geometries/" + r["system_id"] + "/DES370K_" + str(g) + ".mol")
    frame = mp.io.read_sdf(raw)
    mp.Element.fill_atomic_numbers(frame)
    mol = mp.Atomistic.from_frame(frame)
    n, m = int(r["natoms0"]), int(r["natoms1"])
    if mol.n_atoms != n + m or b"V2000" not in raw.splitlines()[3]:
        raise ValueError(g)
    el = tuple(r["elements"].split())
    xyz = np.fromstring(r["xyz"], sep=" ").reshape(mol.n_atoms, 3)
    expected = mp.Frame({"atoms": {"element": list(el)}})
    mp.Element.fill_atomic_numbers(expected)
    if not np.array_equal(mol.atomic_numbers(), expected["atoms"]["atomic_number"]):
        raise ValueError(("Elements", g))
    q = mol.coords
    if not np.isfinite(q).all() or not np.isfinite(xyz).all():
        raise ValueError(("Non-finite coordinates", g))
    if np.max(np.abs(q - xyz)) > 5.00001e-5:
        raise ValueError(("Coordinates", g, np.max(np.abs(q - xyz))))
    edges = [[], []]
    for i, j in mol.topology().bonds().tolist():
        if (i < n) != (j < n):
            raise ValueError(("Wrong fragment", g))
        if i < n:
            edges[0].append((i, j))
        else:
            edges[1].append((i - n, j - n))
    sm = [
        mapped(r["smiles" + k], int(r["charge" + k]), e, tuple(b))
        for k, e, b in zip("01", (el[:n], el[n:]), edges, strict=True)
    ]
    return sm, xyz


def extract(root, path, limit):
    t = time.monotonic()
    if digest(path) != SOURCE:
        raise ValueError("Wrong archive")
    z = zipfile.ZipFile(path)
    meta = {
        a["column"]: a["units"]
        for a in csv.DictReader(io.TextIOWrapper(z.open("DES370K_meta.csv")))
    }
    if meta["xyz"] != "angstrom" or any(meta[s] != "kcal/mol" for s in ("cbs_CCSD(T)_all", *SAPT)):
        raise ValueError("Units")
    catalog = {}
    accum = defaultdict(list)
    seen = set()
    drift = [0.0, 0.0]
    for i, r in enumerate(csv.DictReader(io.TextIOWrapper(z.open("DES370K.csv"))), 1):
        g = int(r["geom_id"])
        if g in seen:
            raise ValueError(("Duplicate", g))
        seen.add(g)
        sm, x = check_geometry(z, r)
        l, u = [register(catalog, s) for s in sm]
        q = float(r["cbs_CCSD(T)_all"])
        available = all(r[k] for k in SAPT)
        if not available and any(r[k] for k in SAPT):
            raise ValueError(("Partial SAPT", g))
        parts = [float(r[k]) for k in SAPT] if available else [0.0] * len(SAPT)
        drift[0] = max(drift[0], abs(q - (float(r["cbs_MP2_all"]) + float(r["cc_delta_CCSD(T)"]))))
        drift[1] = max(drift[1], abs(sum(parts[:-1]) - parts[-1]))
        accum[l, u, int(r["system_id"])].append(
            (
                x,
                q,
                parts,
                available,
                g,
                GROUPS.index(r["group_orig"]),
                int(r["group_id"]),
                int(r["k_index"]),
            )
        )
        if not i % 25000:
            print(i, len(catalog), len(accum), drift, round(time.monotonic() - t, 3), flush=True)
        if limit and i == limit:
            print(i, len(catalog), len(accum), drift)
            return
    print(mapped.cache_info(), drift)
    if len(seen) != 370959 or max(drift) > 1e-3:
        raise ValueError(("Coverage or units", len(seen), drift))
    entries = []
    pos = 0
    names = ("coords", "total", "sapt", "sapt_valid", "geom", "source", "group", "k")
    cols = {k: [] for k in names}
    for (l, u, s), rows in sorted(accum.items()):
        entries.append(dict(left=l, right=u, system=s, n=len(rows), start=pos))
        pos += len(rows)
        for k, v in zip(names, zip(*rows, strict=True), strict=True):
            cols[k].append(np.concatenate(v) if k == "coords" else np.asarray(v))
    flush(root, "des", entries, catalog, {k: np.concatenate(v) for k, v in cols.items()}, SOURCE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("file", type=Path)
    p.add_argument("--check", type=int, default=0)
    a = p.parse_args()
    extract(a.root, a.file, a.check)
