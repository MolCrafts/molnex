"""Re-evaluate the locked #128 pairs after excluding all mixed MBIS scaffolds.

This is an exploratory subset analysis. It never rewrites the locked panels,
scores or decisions. Each bootstrap draw keeps the observed charge counts.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import scaffold_registry as registry
from charge_projection import challenge_score
from deformation_check import additional, score
from field_response.common import digest, read, require, save
from surface_profiles import assess

PINS = {
    "scores": "935dabc7de4d365ff8a9f423e9edfaaa85f934c02397b5fdf6add8363f16f103",
    "additional": "fae3d9ad1b80529773cf6fcc18ef258f9fd3872327354cceebf37f3d8fc0af1d",
    "challenge_scores": "5cb731f4bff83be5195d40cb2ec60092d2ee338e1218572c5f6336b6356e8a0c",
    "new_scores": "e6f9fc5a3035839f0ff293c434d1bc05803b341b0c81dc890ff086e5fccf120f",
}


# These four reports were sealed before the MolPy migration. Their code
# digests identify the historical producers, independently of today's reader.
PRODUCERS = {
    "scores": "f732582ebd67199d87282e49937f897c21354cec99307e312149655c290ae196",
    "additional": "fe9cc9b5b9541638062a792260d9318539af5d3969b8877e495664809f6dfc11",
    "challenge_scores": "fef34c90ce3445b50f91e648e496d409ad7e255185af7673cc626e49105b7c69",
    "new_scores": "b225782a28e9e7ef87bd1b45ffc07e9a314bce7a61130c1af4ea2596277dfdc3",
}


def arrays(root, name):
    path = root / "records" / name
    meta = read(path.with_suffix(".json"), PINS[name])
    data = path.with_suffix(".npz")
    require(
        meta["program"] == PRODUCERS[name] and meta["arrays"] == digest(data),
        "Changed analysis code or scores",
    )
    with np.load(data, allow_pickle=False) as archive:
        return meta, dict(archive)


def select(panel):
    names = [registry.native(t["group"]) for t in panel]
    keep = np.asarray([registry.separate(t["group"], registry.HELD) for t in panel])
    require(len(set(names)) == len(names) == 153 and keep.sum() == 148, "Unexpected native cohort")
    return keep


def merge(a, net):
    methods = {}
    for root, name in (
        (a.panel, "scores"),
        (a.panel, "additional"),
        (a.charge, "challenge_scores"),
    ):
        meta, data = arrays(root, name)
        np.testing.assert_array_equal(data["net"], net)
        require(
            meta["columns"] == list(score.METRICS)
            and len(meta["methods"]) == len(set(meta["methods"])),
            "Wrong columns",
        )
        for method, row in zip(meta["methods"], data["values"].transpose(1, 0, 2), strict=True):
            np.testing.assert_allclose(methods.setdefault(method, row), row, atol=1e-11, rtol=1e-11)
    require(len(methods) == 27, "Missing paired predictions")
    return list(methods), np.stack(list(methods.values()), axis=1)


def surfaces(root, keep, net, methods, values):
    meta, data = arrays(root, "new_scores")
    require(
        meta["methods"] == list(assess.p.METHODS)
        and meta["columns"] == list(assess.KEYS)
        and meta["primary"] == PINS["scores"],
        "Wrong surface controls",
    )
    np.testing.assert_array_equal(data["net"], np.repeat(net, 2))
    np.testing.assert_array_equal(data["fold"], np.tile([0, 1], len(net)))
    out = {}
    for i, name in enumerate(("first", "second")):
        scores = data["scores"][i::2]
        for key, target in (
            ("r1_density", "r1"),
            ("prior_density", "prior"),
            ("r1_shape_density", "all"),
        ):
            expected = values[:, methods.index(target)][:, [5 + i, 7 + i, i]]
            np.testing.assert_allclose(scores[:, assess.INDEX[key]], expected, rtol=0, atol=1e-8)
        out[name] = dict(
            **assess.overview(scores[keep]), paired=assess.paired(scores[keep], net[keep])
        )
    return out


def run(a):
    panel = score.forecast.panel(a.panel)
    keep = select(panel)
    net = np.asarray([r["net"] for r in panel])
    keys, values = merge(a, net)
    figures = surfaces(a.surface, keep, net, keys, values)
    y, charge = values[keep], net[keep]
    report = score.report(y, charge, keys)
    comparisons = additional.contrast(y, charge, keys, additional.PAIRS + challenge_score.COMPARE)
    for k, row in report["overall"]["methods"].items():
        v = row["motion_D"]
        print(k, round(v["mean"], 6), v["ci95"])
    print(Counter(charge.tolist()))
    print(
        save(
            a.out,
            dict(
                exploratory=True,
                program=digest(__file__),
                panel=score.forecast.PANEL,
                inputs=PINS,
                producers=PRODUCERS,
                readers={
                    m.__name__: digest(m.__file__)
                    for m in (score, additional, challenge_score, assess)
                },
                index=registry.INDEX,
                roles="MBIS held only",
                pairs=len(keep),
                kept=int(keep.sum()),
                excluded=[t["uid"] for t, flag in zip(panel, keep, strict=True) if not flag],
                charge={str(k): int((charge == k).sum()) for k in (-1, 0, 1)},
                seed=score.SEED,
                reps=score.REPS,
                surface_seed=assess.SEED,
                surface_reps=assess.REPS,
                methods=keys,
                motion=report,
                paired=comparisons,
                surfaces=figures,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "charge", "surface", "out"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
