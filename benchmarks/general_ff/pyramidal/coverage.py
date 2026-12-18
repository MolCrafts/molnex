"""Post-score composition and selection audit. Keep primary scores and fixed weights intact."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from chemistry import mapped_mol
from field_response import common as c
from pyramidal import metrics, observations, readout, score

HELD = "39a347c5614cb2fc6502d4a644a6202b388ada26030f7d8ad04b5e911aec0756"
RESULT = "66e9133e59739dbbb032ae86c09e42a0f4e3b1c6f702a3318bf276efa87f9f44"


def checked(root):
    info = c.read(root / "records/results.json", RESULT)
    c.require(
        info["lock"] == score.LOCK
        and info["source"] == HELD
        and info["program"] == c.digest(score.__file__),
        "Wrong study",
    )
    return score.sealed(root)


def entries(root):
    rows = observations.lookup(root, "held")
    d = readout.load(root, root / "evidence/held", HELD, "held")
    c.require(len(rows) == len(d.rows), "Missing geometry audit")
    return rows, d


def run(root):
    info = checked(root)
    selected = info["chosen"]
    rows, d = entries(root)
    errors, terms, t, _ = metrics.values(d, info["weights"])
    elements = [{a["atomic_number"] for a in mapped_mol(r["smiles"]).atoms} for r in rows]
    rng = np.random.default_rng(117139)
    result = {}
    for fam in readout.FAMILIES:
        k = np.array([r["family"] == fam for r in rows])
        result[fam] = {}
        for name, which in {
            "Si": [14 in z for z in elements],
            "B_only": [5 in z and 14 not in z for z in elements],
            "other": [not {14, 5}.intersection(z) for z in elements],
        }.items():
            pick = k & np.array(which)
            if not pick.any():
                continue
            g = metrics.assess(errors[pick], terms[pick], selected, rng)
            g["raised"] = int((t[pick] >= 0.1).sum())
            result[fam][name] = g
            print(
                fam,
                name,
                g["n"],
                np.round(g["mean"][0], 4),
                np.round(g["mean"][metrics.METHODS.index(selected)], 4),
                g["harm"],
            )
        c.require(sum(g["n"] for g in result[fam].values()) == k.sum(), "Bad composition split")
    print(
        c.save(
            root / "records/coverage.json",
            dict(program=c.digest(__file__), score=RESULT, post_score=True, subsets=result),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
