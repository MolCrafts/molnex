"""Parameterize reserved graphs once, independently of partners and conformations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cross_domain.reserve import ATLAS
from nonbonded.descriptors import graph_features
from nonbonded.identity import digest, read, save
from nonbonded.tables import predict

RESERVE = "5cf24242d8aeaeb7e2b43a98c938dec693348c41e6cfb99444fa6a3cd839ad91"


def main(a):
    folder = a.root / "records"
    data = read(folder / "reserve.json", RESERVE)
    if data["atlas"] != ATLAS:
        raise ValueError("Changed catalog")
    cat = read(folder / "catalog.json", data["catalog"])
    answers = predict(a, cat)
    for uid, v in answers["tables"].items():
        if "failed" in v or v["smiles"] != cat[uid]["smiles"]:
            raise ValueError((uid, v))
        t, b = graph_features(v)
        if not np.isfinite(t).all() or np.min(b) <= 0:
            raise ValueError(uid)
    answers.update(program=digest(Path(__file__)), input=RESERVE)
    print(save(folder / "r1.json", answers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    main(p.parse_args())
