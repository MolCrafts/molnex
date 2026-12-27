"""Restore signed monomer and paired energy records without loading a dimer force."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from medium_coulomb import basis, batch
from medium_coulomb.approval import require
from rigid_force.references import digest, read

INDEX = dict(
    fit="b779c0a480dcffd6826a0633f96e61f0dce272d47930b1b01e489159ad261148",
    dev="71e438ecb5594fc44791380fdc7dad00df43cfadca48817b843dd68f7f2bb9dd",
    confirm="03ab946a6f7b6cb06a4bc19efa852a0661cd8b805863b87be37e0211a8c8393d",
)


class Data:
    def __init__(self, source, contacts, split):
        self.roster = basis.Roster(source, contacts, split)
        self.path = source / "qm" / split
        self.link = INDEX[split]
        self.index = read(self.path / "index.json", self.link)
        self.signature = {
            k: self.index[k] for k in ("split", "program", "approval", "plan", "spec", "receipt")
        }
        require(
            self.index["split"] == split
            and set(self.index["pairs"]) == set(map(str, self.roster.indices))
            and set(self.index["own"]) == self.roster.allowed
            and self.index["program"] == digest(Path(batch.__file__))
            and self.index["plan"] == basis.PLAN
            and self.index["spec"] == basis.SPEC
            and self.index["source"] == basis.ISOLATED,
            "Mismatched density and projection source",
        )
        self.own = functools.lru_cache(maxsize=256)(self._own)
        self.pair = functools.lru_cache(maxsize=3)(self._pair)

    def _own(self, key):
        site = read(self.path / "own" / (key + ".json"), self.index["own"][key])
        batch.validate_own(self.roster, key, site, self.signature)
        return site["source"], np.array(site["projection"])

    def _pair(self, i):
        raw = read(self.path / "pairs" / f"{i}.json", self.index["pairs"][str(i)])
        batch.verify_record(
            raw,
            self.roster.doc["records"][i],
            i,
            batch.inputs(self.roster, i, self.index["own"]),
            self.signature,
        )
        return raw

    def frame(self, i, j):
        record = self.pair(i)["values"][j]
        a, b, mol = self.roster.frame(i, j)
        la, l = self.own(record["a"])
        rb, r = self.own(record["b"])
        require(a["source"] == la and b["source"] == rb, "Mismatched self projections")
        return a, b, mol, l, r, record
