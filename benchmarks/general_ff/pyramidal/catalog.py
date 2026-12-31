"""Versioned topology-only census of primary nitrogen probes."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import molpy as mp

import chemistry
import scaffold_registry as registry
from field_response import common as c
from pyramidal import chemistry_n as cn

SPEC = "60159b03c4af316383c6774f5eade66f14dda3cb32708cbbf513d1da6cba5669"
PINS = {
    0: [
        "17dafac1df2f70cf41c51cdc7c1f8609882e34df3c4af3a324e63ec682a67831",
        "50937898212acfb1b694a18971e0524b1acf422ce67d1a69599a1568a6507683",
        "5846865ddf22983fbc204042a28765eac7a1a016e63f6b75d1af2e6eea673943",
    ],
    1: [
        "4acc3cf77d13001105b5d70631295ff24e3974310fdd87ef1926803791c7b3cb",
        "4845ae2d91744028b2b6738ebf0b9e152e306837fd6a690bce98e0875ff1f2a7",
    ],
    2: [
        "1e032f9d565dfa2d44f7f0448f66fa943c1fc20ec5c1df3f4112db12f680e416",
        "370b072e1aae518d97e0d014cd9377d25a88c520ca895c3fd5002eb9990e6781",
    ],
    3: [
        "47a47b4aef3ed98b9522a842b833415d369de5e9a841371d7c89bd3a8b6f0b88",
        "8de46f290db356b6310ab7d2e8bc8ffdb3fdfe9ff7a5c4162504a65707dac84b",
    ],
    4: [
        "36cf69131f1038260dd6d9733d9e087f3d5c74b4aa626ca7fae1850ea6c1315c",
        "f23abc4833f9c9cf0ac7cdce810cf7f31f004caf930fd48a12d1b3b38fb44a74",
    ],
    5: [
        "ffb9c47def1e64ddb74997aabb7bf3078b8e318355158965015c6f94b38e4bfc",
        "b45bc4df6035e0e14ccaec0cb69ab826f22d8e596a164bb38d978a4277a37cee",
    ],
}
VERSION = "e029fa677b2638b29efa5930a1173d4e41abcab8"
LIMIT = {"train": 2400, "held": 500}
SCAN = mp.perceive.SmartsPattern("[#7;D3](-[#1])(-[#1])-[!#1]")


def metadata(data, i):
    path = data / str(i)
    src = c.read(path / "source.json", PINS[i][0])
    c.require(
        src["revision"] == VERSION
        and src["subset"] == "MBIS"
        and c.digest(path / "index.csv") == src["index_sha256"],
        "Different source",
    )
    if i:
        book = c.read(path / "manifest.json", PINS[i][1])
        c.require(
            book["files"] == c.digest(path / "census.tsv")
            and book["shard"] == i
            and book["index"] == src["index_sha256"]
            and registry.original_census(book)
            and not book["rejected"],
            "Changed groups",
        )
    else:
        c.require(
            [c.digest(path / name) for name in ("split.tsv", "census.tsv")] == PINS[i][1:],
            "Changed first shard split",
        )
    return src


def lines(data, i):
    path = data / str(i)
    for file in ["census.tsv"] if i else ["split.tsv", "census.tsv"]:
        with (path / file).open() as f:
            for line in f:
                uid, key, status, charge, n, *_ = line.split()
                if file == "split.tsv":
                    status = "train" if status == "0" else "excluded"
                yield uid, key, status, int(charge), int(n)


def eligible(smiles):
    return SCAN.has_match(chemistry.read_graph(smiles))


def signature(code=c.digest):
    return dict(
        program=code(__file__),
        rules=code(cn.__file__),
        chemistry=code(chemistry.__file__),
        spec=SPEC,
        revision=VERSION,
    )


def run(a):
    c.require(c.digest(a.root / "evidence/spec.md") == SPEC, "Changed hypothesis")
    train = a.part == "train"
    cap = LIMIT[a.part]
    prior = set()
    if not train:
        for i in (0, 1, 2):
            metadata(a.data, i)
            prior.update(r[1] for r in lines(a.data, i))
    prior = registry.project(prior)
    seen = set()
    rows = []
    totals = Counter()
    accepted = Counter()
    for i in (0, 1) if train else (3, 4, 5):
        src = metadata(a.data, i)
        count = Counter()
        candidates = []
        ids = set()
        with (a.data / str(i) / "index.csv").open() as f:
            for r, item in zip(csv.DictReader(f), lines(a.data, i), strict=True):
                count["total"] += 1
                uid, key, status, charge, n = item
                c.require(uid == r["uuid"] and uid not in ids, "Changed row order")
                ids.add(uid)
                if charge != 0 or n > 80:
                    continue
                if train and status != "train":
                    continue
                if not train and (
                    status not in ("known_held", "new_held") or registry.native(key) in prior
                ):
                    continue
                c.require((int(key[:8], 16) / 2**32 < 0.8) == train, "Wrong scaffold split")
                count["candidate"] += 1
                smi = r["mapped_isomeric_smiles"]
                if not eligible(smi):
                    continue
                candidates.append((uid, key, smi, n))
        for uid, key, smi, n in sorted(candidates):
            count["match"] += 1
            mol, g, sites = cn.parse(smi)
            if not sites:
                continue
            c.require(mol.n_atoms == n and registry.matches(mol, key), "Wrong graph")
            count["molecules"] += 1
            native = registry.eligible(key, registry.FIT if train else registry.HELD)
            if native is None or native in seen:
                continue
            seen.add(native)
            families = {s.family for s in sites}
            if len(families) != 1:
                count["mixed"] += 1
                continue
            family = families.pop()
            count[family] += 1
            if accepted[family] >= cap:
                continue
            accepted[family] += 1
            rows.append(
                dict(
                    uid=uid,
                    group=key,
                    part=a.part,
                    shard=i,
                    smiles=smi,
                    sites=sites,
                    family=family,
                    atoms=n,
                )
            )
        c.require(count["total"] == src["nominations"], "Incomplete split")
        totals.update(count)
        print(i, dict(count), dict(accepted))
    c.require(
        set(accepted) == set(cn.FAMILIES)
        and len(rows) == len({r["group"] for r in rows})
        and len(rows) == len({r["uid"] for r in rows}),
        "Groups absent or repeated",
    )
    print(
        c.save(
            a.output,
            dict(
                **signature(),
                molpy=mp.__version__,
                extension=c.digest(mp._core.__file__),
                part=a.part,
                cap=cap,
                excluded=len(prior),
                totals=dict(totals),
                accepted=dict(accepted),
                rows=rows,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("part", choices=LIMIT)
    run(p.parse_args())
