"""Paired energy comparisons on previously inspected sets. Does not select parameters."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from compare.precision_results import attribution, boot_mean
from generalization import paired
from native_rank import selection
from nonbonded.identity import digest, read, save
from nonbonded.results import describe, pair_columns
from rank_public import replay

TESTS = (
    ("p60r2", "pol"),
    ("p60r2", "p30"),
    ("p60r2", "p30r2"),
    ("p60r2", "p27"),
    ("p60r2", "ff"),
    ("p60r2", "s60r2"),
    ("p30", "pol"),
    ("p27", "pol"),
    ("p30r2", "p30"),
    ("p30r2", "pol"),
    ("s30r2", "s30"),
    ("s60r2", "s30"),
    ("s60r2", "s30r2"),
    ("s60r2", "pol"),
    ("s60r2", "ff"),
    ("pol", "ff"),
)


def report(ids, names, target, models, tests=TESTS):
    n = len(target)
    shape = (n,)
    counts = np.unique(ids)
    if (
        ids.shape != shape
        or not np.issubdtype(ids.dtype, np.integer)
        or len(counts) < 2
        or min(ids) < 0
        or len(counts) != len(names)
        or not np.isfinite(target).all()
        or target.shape != shape
        or not (target <= 100.0).any()
    ):
        raise ValueError("Invalid labels or grouping")
    if len({tuple(sorted((x, y))) for x, y in names}) != len(counts):
        raise ValueError("Multiple IDs for the same unordered pair")
    desc = [dict(first=x, second=y) for x, y in names]
    stats, cols, paper, bands = {}, {}, {}, {}
    all_rows = np.ones(n, bool)
    d = dict(pid=ids, total=target, good=all_rows, mono=~all_rows, pol_total=models["pol"])
    for k, y in models.items():
        if y.shape != shape or not np.isfinite(y).all():
            raise ValueError("Unpaired output " + k)
        r = y - target
        cols[k] = pair_columns(r, ids)
        stats[k] = describe(r, cols[k])
    for k, y in models.items():
        p = target <= 100.0
        local = dict(d, mutual=y)
        difference = stats[k]["pair_mae"] - stats["pol"]["pair_mae"]
        bins = attribution(local)
        np.testing.assert_allclose(
            sum(t["contribution"] for t in bins.values()), difference, atol=1e-10, rtol=0
        )
        bands[k] = bins
        paper[k] = dict(
            pooled_mae=float(np.abs(y[p] - target[p]).mean()), vs_pol=boot_mean(local, p)
        )
    contrasts = paired.paired(cols, tests, desc, "monomers")
    if len(contrasts) != len(tests):
        raise ValueError("Missing contrasts")
    return dict(
        rows=n,
        pairs=len(counts),
        metrics=stats,
        paper=paper,
        paper_rows=int((target <= 100).sum()),
        contributions=bands,
        paired=contrasts,
        seed=paired.SEED,
        samples=paired.SAMPLES,
    )


def score(a):
    if a.control:
        raise ValueError("Cannot score a geometry preflight")
    d, masks = replay.inputs(a, a.name)
    keep = masks["common"]
    path = a.dest / "records/final" / (a.name + ".npz")
    meta = read(path.with_suffix(".json"), a.stamp)
    keys = {"s30r2", "p30r2", "s60r2", "p60r2"}
    if (
        meta["spec"] != replay.SPEC
        or meta["previous"] != replay.PREVIOUS[a.name]
        or meta["name"] != a.name
        or meta["control"]
        or meta["arrays"] != digest(path)
        or set(meta["plans"]) != keys
        or meta["sources"]["replay"] != digest(Path(replay.__file__))
    ):
        raise ValueError("Wrong replay")
    for k, info in meta["plans"].items():
        if info != selection.plan(a.weights, replay.data.setting(k), info["elements"]):
            raise ValueError("Changed weights")
    with np.load(path, allow_pickle=False) as z:
        models = {k: z[k] for k in sorted(keys)}
        names = z["identities"]
        ids = z["pid"]
    np.testing.assert_array_equal(ids, d["pid"][keep])
    endpoints = {}
    for sl, g, *_ in replay.roster(a, a.name, d, masks):
        endpoints[int(d["pid"][sl.start])] = g["endpoints"]
    np.testing.assert_array_equal(names, [endpoints[i] for i in sorted(endpoints)])
    models.update({k: d[k][keep] for k in replay.OLD})
    models.update(pol=d["pol_total"][keep], ff=d["ff_total"][keep])
    metrics = report(ids, names, d["total"][keep], models)
    old = read(a.previous / "retrospective" / (a.name + "-results.json"))
    if old["readout"] != meta["previous"]:
        raise ValueError("Inconsistent context")
    for k in (*replay.OLD, "ff", "pol"):
        key = k + "_total" if k in ("ff", "pol") else k
        for field in ("pair_mae", "mean_pair_rmse", "pooled_mae"):
            np.testing.assert_allclose(
                metrics["metrics"][k][field],
                old["total"]["common"]["metrics"][key][field],
                rtol=0,
                atol=1e-12,
            )
    dest = a.dest / "records" / (a.name + "-results.json")
    if dest.exists():
        raise FileExistsError(dest)
    print(
        save(
            dest,
            dict(
                **metrics,
                predictions=a.stamp,
                source=digest(Path(__file__)),
                protocol=replay.SPEC,
                history=digest(a.previous / "retrospective" / (a.name + "-results.json")),
            ),
        )
    )


if __name__ == "__main__":
    parser = replay.cli()
    parser.add_argument("stamp")
    score(parser.parse_args())
