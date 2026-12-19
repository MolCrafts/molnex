"""Post-hoc audit of NCIAtlas cases lacking official polarizable parameters."""

from __future__ import annotations

import numpy as np

from cross_domain import comparison, frames
from nonbonded.identity import digest, read, save
from rank_transfer import panel, score


def partitions(used, common, ids, elements, expected):
    excluded = used & ~common
    heavy = np.array([bool(z & {35, 53}) for z in elements])
    np.testing.assert_array_equal(expected, ~heavy)
    np.testing.assert_array_equal(excluded, used & heavy)
    if np.intersect1d(ids[common], ids[excluded]).size:
        raise ValueError("Partial graph coverage")
    iodine = np.array([53 in z for z in elements])
    bromine = np.array([35 in z for z in elements])
    return dict(
        excluded=excluded,
        bromine=excluded & ~iodine,
        iodine=excluded & ~bromine,
        both=excluded & iodine & bromine,
    )


def groups(a, d, m):
    _, catalog, rows, _ = frames.roster(a.root)
    support = read(a.root / "records/catalog-official.json", frames.EXTERNAL)
    if set(catalog) != set(support):
        raise ValueError("Changed graph support")
    for key, v in support.items():
        entry = v["pol"]
        missing = sorted(set(catalog[key]["z"]) & {35, 53})
        if entry.get("missing", []) != missing or ("params" in entry) == bool(missing):
            raise ValueError("Unsupported cause of missing prediction")
    elements = [set(catalog[r["left"]]["z"] + catalog[r["right"]]["z"]) for r in rows]
    masks = partitions(m["primary"], m["common"], d["pid"], elements, np.isfinite(d["pol_total"]))
    excluded = masks["excluded"]
    for k in (
        "lt2",
        "ge2",
        "ion",
        "neutral",
        "attractive",
        "weak",
        "repulsive",
        "above",
        "phosphorus",
        "sulfur",
        "unique",
    ):
        if k in m:
            masks[k] = excluded & m[k]
    for label in sorted({r["label"] for r in rows}):
        masks[label] = excluded & m[label]
    return masks


def review(a, d, m, prev, extra=()):
    masks = groups(a, d, m)
    new = tuple((k, ref) for k in extra for ref in (k[0] + "60r2", k[0] + "30r2"))
    results = {}
    for key, mask in masks.items():
        if mask.any():
            results[key] = comparison.summarize(
                d, mask, True, methods=(*score.TOTAL, *extra), tests=score.PAIRS + new
            )
    main = prev["total"]["primary"]
    common = prev["total"]["common"]
    more = results["excluded"]
    if (
        main["pairs"] != common["pairs"] + more["pairs"]
        or main["rows"] != common["rows"] + more["rows"]
        or "pol_total" in more["metrics"]
        or (more["pairs"], more["rows"]) != (407, 2927)
    ):
        raise ValueError("Unexpected unsupported count")
    # This is an exact identity at pair level, not a frame-weighted approximation.
    for key, value in main["metrics"].items():
        for metric in ("pair_mae", "mean_pair_rmse", "pair_bias"):
            weighted = (
                sum(s["pairs"] * s["metrics"][key][metric] for s in (more, common)) / main["pairs"]
            )
            if not abs(weighted - value[metric]) < 1.0e-10:
                raise ValueError(("Mismatch", key, metric))
    for key, r in results.items():
        print(
            key,
            r["pairs"],
            r["rows"],
            {k: round(t["pair_mae"], 5) for k, t in r["metrics"].items() if k.startswith("p")},
        )
    return dict(source=digest(__file__), results=results, official=frames.EXTERNAL)


def run(a):
    if a.name != "atlas" or a.shards != 1:
        raise ValueError("Requires the frozen NCIAtlas panel")
    prev = read(a.dest / "records/atlas-60A.json", a.stamp)
    d, m, _, _, live = panel.inputs(a)
    evidence = score.combine(a, d, live, prev["evidence"]["shards"])
    if prev["evidence"] != evidence or prev["source"] != digest(score.__file__):
        raise ValueError("Changed predictions")
    x = review(a, d, m, prev)
    print(save(a.dest / "records/coverage-60A.json", dict(x, prior=a.stamp)))


if __name__ == "__main__":
    p = panel.parser()
    p.add_argument("stamp")
    run(p.parse_args())
