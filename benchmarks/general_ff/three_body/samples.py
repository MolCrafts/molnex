"""Parse 3B-69 from the two published supplements, independent of predictions."""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from nonbonded.identity import digest, read, save

SPEC = "6cb9e439702fc509e8850a2b7f76774ea6823f9db5ec6132221c75b2b1c7570d"
PDF = "aacf3aa41c1505f24079bc2dedcd8926dccb19face1c198dfdebc0cb95729655"
ARCHIVE = "d682d9fc83b74135ab6dff75d61bac1451ce8b149feecb90ca4340df041b2a8f"
COPY = "fcfaa71b0db8462fbb6361314c4c810bf586749b866234138cee49624e6c7cd9"
ALTERNATE = {
    "12c_pyrazole.xyz": "8ca9f5ade9c4f16e19e8dbe35e69b3be6075dd9de90e48a54d72f4fea99553ac",
    "19a_benzene.xyz": "929ecd6868256f023e8bd64e70005acf8402fd571ab628bc725de7a2cde5d889",
}
TEMPLATES = (
    "O",
    "C=O",
    "CO",
    "CC#N",
    "C[N+](=O)[O-]",
    "CC(=O)O",
    "O=C(O)C(=O)O",
    "O=c1occo1",
    "CC(N)=O",
    "c1c[nH]cn1",
    "Oc1ccon1",
    "c1cn[nH]c1",
    "c1ncncn1",
    "N#CCC(N)=O",
    "N#CN=C(N)N",
    "O=c1[nH][nH]c(=O)[nH]1",
    "O=C1NCCO1",
    "O=C1CCC(=O)O1",
    "c1ccccc1",
    "O=C(O)C=CC(=O)O",
    "O=C1C=CC(=O)C=C1",
    "O=c1cc[nH]c(=O)[nH]1",
    "c1occ2c1CC2",
)
ORDER = tuple(f"{i:02d}{s}" for i in range(1, 24) for s in "abc")
GROUPS = ((0, 1, 2), (0, 1), (1, 2), (2, 0))
LABELS = ("abc", "ab", "bc", "ca")


def reference(pdf, din, stems):
    from pypdf import PdfReader

    if digest(pdf) != PDF or digest(din) != COPY:
        raise ValueError("Changed 3B-69 files")
    pages = PdfReader(pdf).pages
    lines = [
        x.strip() for x in din.read_text().splitlines() if x.strip() and not x.startswith("#")
    ]
    trimer = []
    for i in range(2, 10):
        page = pages[i].extract_text(extraction_mode="layout")
        vals = re.findall(r"(-?\d+\.\d+) kcal/mol", page)
        if len(vals) != (6 if i == 2 else 9):
            raise ValueError(("Invalid reference column", i))
        trimer.extend(map(float, vals))
    pairs = "\n".join(pages[i].extract_text() for i in (10, 11)).replace("−", "-")
    rows = [row.split() for row in pairs.splitlines() if row.strip().endswith("%")]
    if len(rows) != 69 or len(lines) != 16 * 69 or len(stems) != 69:
        raise ValueError("Missing row")
    records = []
    for i, (tag, name, t, row) in enumerate(zip(ORDER, stems, trimer, rows, strict=True)):
        alt = lines[16 * i : 16 * i + 16]
        expected = [
            name,
            name + "_di12",
            name + "_di13",
            name + "_di23",
            name + "_mon1",
            name + "_mon2",
            name + "_mon3",
        ]
        coeff = [int(n) for n in alt[:15:2]]
        if (
            alt[1:14:2] != expected
            or coeff != [1, -1, -1, -1, 1, 1, 1, 0]
            or float(alt[-1]) != t
        ):
            raise ValueError(("Disagreement", tag))
        prefix = [str(i // 3 + 1), "a"] if i % 3 == 0 else [tag[-1]]
        if row[: len(prefix)] != prefix:
            raise ValueError(("Pair order", tag))
        pair = list(map(float, row[-4:-1]))
        ratio = float(row[-1][:-1])
        if abs(100 * t / (sum(pair) + t) - ratio) > 0.15:
            raise ValueError(("Mismatch to published fraction", tag))
        records.append(dict(tag=tag, e3=t, e2=pair, relative_percent=ratio))
    return records


def decode(source):
    with mp.io.xyz.XyzReader(source) as reader:
        reader.set_plain(True)
        (frame,) = reader
    symbols = tuple(frame["atoms"]["element"].tolist())
    if not symbols or not set(symbols) <= {"C", "H", "N", "O"}:
        raise ValueError("Invalid coordinates")
    return frame.meta["comment"], symbols, frame.coords


def coordinates(source, archive, path, tag):
    filename = Path(path).name
    raw = archive.read(path)
    mismatch = None
    if filename in ALTERNATE:
        # These two registered archive members lack the final atom. Ask
        # MolPy to read the exact prefix and require the signed replacement
        # to contain the same atoms plus one additional row.
        alternate = source / filename
        if digest(alternate) != ALTERNATE[filename]:
            raise ValueError("Unexpected backup")
        _, z, second = decode(alternate)
        count, _, rows = raw.partition(b"\n")
        if int(count) != len(z):
            raise ValueError("Wrong trimer atom count")
        head, symbols, xyz = decode(f"{len(z) - 1}\n".encode() + rows)
        mismatch = float(np.abs(xyz - second[:-1]).max())
        if mismatch > 1.0e-5 or symbols != z[:-1]:
            raise ValueError("Coordinates do not match")
        symbols, xyz = z, second
    else:
        head, symbols, xyz = decode(raw)
    if not head.startswith(tag.lstrip("0") + "."):
        raise ValueError("Trimer identity mismatch")
    return symbols, xyz, mismatch


def graphs(tag, symbols, x, catalog):
    from cross_domain.atlas import match
    from nonbonded.identity import key, register

    frame = mp.Frame({"atoms": {"element": list(symbols)}})
    mp.Element.fill_atomic_numbers(frame)
    elements = frame["atoms"]["atomic_number"].tolist()
    mol = chemistry.geometry_graph(elements, x, 1.20, confirm=(1.26,))
    topology = mol.topology()
    if topology.n_components != 3:
        raise ValueError(("Ambiguous graph connectivity", tag))
    labels = topology.connected_components()
    pieces = [np.flatnonzero(labels == i).tolist() for i in range(3)]
    edges = topology.bonds().tolist()
    if [j for g in pieces for j in g] != list(range(len(x))):
        raise ValueError(("Noncontiguous fragments", tag))
    ids = []
    for i, sites in enumerate(pieces):
        template = TEMPLATES[int(tag[:2]) - 1]
        if tag in ("03b", "03c") and i == 2:
            template = "C#C"
        bonds = tuple((a - sites[0], b - sites[0]) for a, b in edges if a in sites)
        z = tuple(symbols[j] for j in sites)
        smiles = match(template, z, 0, bonds)
        if not smiles:
            raise ValueError(("Topology", tag, i, template, z))
        uid = register(catalog, smiles)
        separate = mol.induced_subgraph([mol.atoms[j] for j in sites])[0]
        chemistry.localize(separate, charge=0, stereo=False)
        if key(separate) != catalog[uid]["key"] or chemistry.net_charge(separate) != 0:
            raise ValueError(("Valence mismatch", tag, i))
        ids.append(uid)
    return ids


def build(root, source):
    path = source / "ct5b00281_si_002.zip"
    if digest(path) != ARCHIVE or digest(root / "evidence/acceptance.md") != SPEC:
        raise ValueError("Source or spec mismatch")
    entries = []
    catalog = {}
    with zipfile.ZipFile(path) as z:
        names = sorted(k for k in z.namelist() if k.count("/") == 1 and k.endswith(".xyz"))
        for name, tag in zip(names, ORDER, strict=True):
            stem = Path(name).stem
            if stem[:3] != tag:
                raise ValueError("Missing case")
            symbols, x, delta = coordinates(source, z, name, tag)
            uids = graphs(tag, symbols, x, catalog)
            entries.append(
                dict(
                    tag=tag, stem=stem, geometry=x.tolist(), labels=uids, alternate_delta=delta
                )
            )
    ref = reference(
        source / "ct5b00281_si_001.pdf", source / "cross.din", [e["stem"] for e in entries]
    )
    h = save(root / "reference/energies.json", ref)
    stamp = save(root / "inputs/graphs.json", dict(spec=SPEC, catalog=catalog, entries=entries))
    report = dict(
        sources=dict(pdf=PDF, zip=ARCHIVE, cross=COPY, alternates=ALTERNATE),
        graphs=stamp,
        energies=h,
        program=digest(Path(__file__)),
        keys=len({r["key"] for r in catalog.values()}),
        mapped=len(catalog),
        n=len(entries),
        atoms=sum(len(v["geometry"]) for v in entries),
    )
    print(report)
    print(save(root / "evidence/samples.json", report))


def load(root, stamp):
    h = read(root / "evidence/samples.json", stamp)
    data = read(root / "inputs/graphs.json", h["graphs"])
    if (
        not stamp
        or data["spec"] != SPEC
        or digest(root / "evidence/acceptance.md") != SPEC
        or digest(Path(__file__)) != h["program"]
    ):
        raise ValueError("Unverified input")
    return data


def subsets(item, catalog, reverse=False):
    x = np.array(item["geometry"], dtype=np.float64)
    names = item["labels"]
    parts = np.split(x, np.cumsum([len(catalog[k]["z"]) for k in names[:-1]]))
    if [len(v) for v in parts] != [len(catalog[k]["z"]) for k in names]:
        raise ValueError("Incorrect grouping")
    for label, indices in zip(LABELS, GROUPS, strict=True):
        idx = indices[::-1] if reverse else indices
        yield label, [names[i] for i in idx], np.concatenate([parts[i] for i in idx])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    build(**vars(p.parse_args()))
