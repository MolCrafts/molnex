"""Reserve neutral sigma-hole complexes. Inventory has no energy output.

Cartesian files have six gaps relative to the CSV. Join on Fileindex and
check both atom ranges and the designated donor--acceptor distance in every row.
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from cross_domain.atlas import match_one
from cross_domain.frames import RESERVE
from cross_domain.reserve import skeleton_id
from nonbonded.identity import digest, hashtext, native_pair, pair, read, register, save
from nonbonded.sources import inventory
from nonbonded.split import known

COORDS = "430d6f315f6230ab4e2861e7bf3be172ff168dc651347e2c2d8e2b1cf5c712ef"
LABELS = "cdca74bca64261976af010c362a8e4dec729aa464cba61eebf83c4889d3afd87"
PROTOCOL = "175afcb5e357b61c51b75763f992e8b71fb086224191031d4ae4d5808166faa5"
DOMAIN = set("H C O N F P S Cl Br I".split())
TEMPLATES = {
    "aniline": "Nc1ccccc1",
    "dioxane": "O1CCOCC1",
    "furan": "o1cccc1",
    "imidazole": "c1c[nH]cn1",
    "ncch3": "CC#N",
    "nch": "C#N",
    "nch3_3": "CN(C)C",
    "nh3": "N",
    "o2nme": "C[N+](=O)[O-]",
    "ocme2": "CC(C)=O",
    "oh2": "O",
    "opme3": "CP(C)(C)=O",
    "ph3": "P",
    "pme3": "CP(C)C",
    "pyridine": "n1ccccc1",
    "pyridine-n-oxide": "[O-][n+]1ccccc1",
    "scme2": "CC(C)=S",
    "spme3": "CP(C)(C)=S",
    "thiophene": "s1cccc1",
    "cn_2mep": "CP(C#N)C#N",
    "cn_2s": "N#CSC#N",
    "cn_3p": "P(C#N)(C#N)C#N",
    "f2cs": "FC(F)=S",
    "fh2p": "FP",
    "me3p": "CP(C)C",
    "ncmes": "CSC#N",
    "nme_2me_2p": "CN(C)P(C)C",
    "nme_2mes": "CN(C)SC",
    "ocs": "O=C=S",
    "thiazole": "s1cncc1",
    "thiophene-3-one": "O=C1CSC=C1",
}
for halogen in ("Cl", "Br", "I"):
    g = halogen.lower()
    TEMPLATES.update(
        {
            g + "cc" + g: halogen + "C#C" + halogen,
            "c6f3h2" + g: halogen + "c1c(F)cc(F)cc1F",
            "c6h5" + g: halogen + "c1ccccc1",
            "cf3" + g: halogen + "C(F)(F)F",
            "ch3" + g: "C" + halogen,
            "hcc" + g: "C#C" + halogen,
            "suc-" + g: halogen + "N1C(=O)CCC1=O",
        }
    )


def geometry(f, row):
    with mp.io.xyz.XyzReader(f.read("SHEF1552_geoms/" + row["Fileindex"])) as frames:
        frames.set_plain(True)
        (frame,) = frames
    symbols = tuple(frame["atoms"]["element"].tolist())
    x = frame.coords
    l, r = [
        np.array([int(i) - 1 for i in row[k + " range"].split(",")])
        for k in ("Donor", "Acceptor")
    ]
    if not np.array_equal(np.r_[l, r], np.arange(len(symbols))):
        raise ValueError("Different order")
    a = [i for i in l if symbols[i] == row["Donor_Atom"]]
    b = [i for i in r if symbols[i] == row["Acceptor_Atom"]]
    d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[a], x[b])
    err = np.min(abs(d - float(row["Distance"])))
    if err > 1e-8:
        raise ValueError((row["Complex"], "Distance", err))
    return symbols, x, len(l), float(err)


def prior(base, old, atlas):
    db = read(atlas / "records/reserve.json", RESERVE)
    p, _ = inventory(base)
    return known(old) | {
        native_pair(item) for data in (p, db) for item in data["labels"].values()
    }


def stage(a):
    csvfile = a.src / "scores.csv"
    coords = a.src / "SHEF1552_geoms.zip"
    if (
        digest(csvfile) != LABELS
        or digest(coords) != COORDS
        or digest(a.root / "evidence/acceptance.md") != PROTOCOL
    ):
        raise ValueError("Source or protocol changed")
    with csvfile.open() as f:
        rows = list(csv.DictReader(f))
    files = {r["Fileindex"] for r in rows}
    before = prior(a.base, a.old, a.atlas)
    broad = {skeleton_id(v) for v in before}
    cat = {}
    records = []
    labels = {}
    bad = Counter()
    coords_list = []
    start = 0
    error = 0.0
    with zipfile.ZipFile(coords) as archive:
        members = {
            u.split("/")[1]
            for u in archive.namelist()
            if u.startswith("SHEF1552_geoms/") and u.endswith(".xyz")
        }
        if (
            len(rows) != 1552
            or len(files) != 1552
            or len(members) != 1558
            or not files <= members
        ):
            raise ValueError("Unexpected supplement")
        for j, row in enumerate(rows):
            symbols, x, n, err = geometry(archive, row)
            error = max(error, err)
            extra = sorted(set(symbols) - DOMAIN)
            if extra:
                bad[" ".join(extra)] += 1
                continue
            a1 = match_one(row["Donor"], TEMPLATES, symbols[:n], 0, x[:n])
            b1 = match_one(row["Acceptor"], TEMPLATES, symbols[n:], 0, x[n:])
            if not (a1 and b1):
                bad["mapping " + str(row["Donor"] if not a1 else row["Acceptor"])] += 1
                continue
            l, r = register(cat, a1[0]), register(cat, b1[0])
            name = pair(cat[l]["key"], cat[r]["key"])
            uid = hashtext(name)
            if labels.setdefault(uid, name) != name:
                raise ValueError("Collision")
            overlap = (
                "used"
                if name in before
                else "skeleton"
                if skeleton_id(name) in broad
                else "independent"
            )
            records.append(
                dict(
                    left=l,
                    right=r,
                    n=n,
                    atoms=len(x),
                    start=start,
                    donor=row["Donor"],
                    acceptor=row["Acceptor"],
                    label=row["Donor_Atom"],
                    pair=uid,
                    role=overlap,
                    file=row["Fileindex"],
                    index=j,
                )
            )
            start += len(x)
            coords_list.append(x)
    summary = dict(
        unsupported=dict(bad),
        distance=error,
        support=dict(Counter(v["label"] for v in records)),
        roles=dict(Counter(v["role"] for v in records)),
        unique=len(labels),
        templates=len(cat),
        unpaired=sorted(members - files),
    )
    print(summary, flush=True)
    if len(records) != 621 or any(k.startswith("mapping") for k in bad):
        raise ValueError("Unresolved graphs")
    base = a.root / "records"
    np.save(base / "coords.npy", np.concatenate(coords_list), allow_pickle=False)
    catalog = save(base / "catalog.json", cat)
    record = dict(
        atlas=RESERVE,
        spec=PROTOCOL,
        csv=LABELS,
        zip=COORDS,
        catalog=catalog,
        coords=digest(base / "coords.npy"),
        records=records,
        labels=labels,
        summary=summary,
        source=digest(Path(__file__)),
    )
    print(save(base / "shef.json", record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "src", "base", "old", "atlas"):
        p.add_argument(k, type=Path)
    stage(p.parse_args())
