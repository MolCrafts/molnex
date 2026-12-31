"""Retrospective comparison on the exact historical 62 geometries and support.

A change of the static short-range matrix can only change the radial term.
Reconstruct the fixed remainder independently from both 30A and 60A before
adding a newly sealed 65A radial prediction. No label is used for selection.
"""

from __future__ import annotations

import numpy as np
import torch
from spherical import cross_distances

from cross_domain import context
from fixed_fit.contract import require
from medium_fit import freeze, geometry, predictions
from nonbonded.identity import digest, read, save
from rank_public import replay, score

PAST = {
    "fig": "63934c604fa1e2458cf23a0c6d34eefeccc5e9eeb9b4d7922883aaeb2d38602d",
    "des": "9c6e828c3ac43f83fe1f07ebdf3385c81ad873e648e911ff4b3e3efa223d0be3",
}
ADDED = {"p65r2": "mutual", "s65r2": "static", "p65c": "control_mutual", "s65c": "control_static"}
TESTS = (
    *score.TESTS,
    *((k, op) for k in ("p65r2", "s65r2") for op in ("ff", "pol", k[0] + "60r2", k[0] + "65c")),
    ("p65r2", "p30"),
    ("p65r2", "s65r2"),
    ("p65c", "p60r2"),
    ("s65c", "s60r2"),
)


def source(a):
    d, masks = replay.inputs(a, a.name)
    active = masks["common"]
    past = read(a.dest / "records" / (a.name + "-results.json"), PAST[a.name])
    folder = a.dest / "records/final"
    h = read(folder / (a.name + ".json"), past["predictions"])
    path = folder / (a.name + ".npz")
    require(
        h["spec"] == past["protocol"] == replay.SPEC
        and past["source"] == digest(score.__file__)
        and h["sources"]["replay"] == digest(replay.__file__)
        and h["arrays"] == digest(path)
        and h["previous"] == replay.PREVIOUS[a.name]
        and h["name"] == a.name
        and not h["control"],
        "Changed historical model or evaluation",
    )
    with np.load(path, allow_pickle=False) as f:
        ids = f["pid"]
        names = f["identities"]
        models = {k: f[k] for k in h["plans"]}
    np.testing.assert_array_equal(ids, d["pid"][active])
    models.update(
        {k: d[k][active] for k in replay.OLD}, pol=d["pol_total"][active], ff=d["ff_total"][active]
    )
    rows = replay.roster(a, a.name, d, masks)
    elements = sorted({z for *_, x, y in rows for site in (x, y) for z in site["z"]})
    reader = replay.Reader(a.weights, elements, False)
    require(
        h["plans"] == reader.sign and reader.sign["p60r2"]["short_range"] == geometry.BASE,
        "Different reference readouts",
    )
    return d, active, ids, names, models, past, rows, reader


def radial(reader, rows, d, active, ids, names, models, extra):
    end = {}
    values = {k: np.full(len(ids), np.nan) for k in extra}
    require(
        len(reader.cache) == 0 and not set(reader.tables) & set(extra),
        "Cannot change an active table",
    )
    reader.tables.update(extra)
    pos = 0
    worst = 0.0
    for j, (sl, record, x, sa, sb) in enumerate(rows):
        where = slice(pos, pos + len(x))
        np.testing.assert_array_equal(ids[where], d["pid"][sl])
        require(active[sl].all() and np.all(ids[where] == ids[pos]), "Incomplete selection")
        p = int(ids[pos])
        require(
            end.setdefault(p, record["endpoints"]) == record["endpoints"], "Ambiguous graph pair"
        )
        a, one = reader.get(sa)
        _, two = reader.get(sb)
        r = cross_distances(x, len(a["z"]))
        np.testing.assert_allclose(r.min((1, 2)), d["nearest"][sl], atol=1e-10, rtol=0)
        fixed = {}
        for version in ("30r2", "60r2"):
            for label in ("s", "p"):
                k = label + version
                rep, disp = context.interaction(one[k], two[k], r)
                term = models[k][where] - rep - disp
                residual = abs(fixed.setdefault(label, term) - term).max()
                worst = max(worst, float(residual))
                require(residual < 1e-8, "Different fixed energy on historical scan")
        for k in extra:
            rep, disp = context.interaction(one[k], two[k], r)
            values[k][where] = fixed[k[0]] + rep + disp
        pos += len(x)
        if (j + 1) % 512 == 0:
            print(j + 1, len(rows), worst, flush=True)
    np.testing.assert_array_equal(names, [end[k] for k in sorted(end)])
    require(
        pos == len(ids) and all(np.isfinite(v).all() for v in values.values()), "Incomplete review"
    )
    return values, dict(
        maximum=worst, graphs=len(reader.cache), records=len(rows), pairs=len(names), frames=pos
    )


def review(a):
    torch.set_num_threads(1)
    d, active, ids, names, models, past, rows, reader = source(a)
    if a.control:
        # Timing and reconstruction check with the frozen earlier readouts only.
        values, stats = radial(
            reader,
            rows,
            d,
            active,
            ids,
            names,
            models,
            {"pcheck": reader.tables["p60r2"], "scheck": reader.tables["s60r2"]},
        )
        for k, v in values.items():
            np.testing.assert_allclose(v, models[k[0] + "60r2"], atol=1e-8, rtol=0)
        print(stats)
        return
    require(a.run and a.release, "Sealed transfer readouts required")
    manifest, _ = predictions.training(a.run, a.release)
    added = {k: freeze.recover(a.run, mode, a.release) for k, mode in ADDED.items()}
    values, stats = radial(reader, rows, d, active, ids, names, models, added)
    models.update(values)
    result = score.report(ids, names, d["total"][active], models, TESTS)
    for k in past["metrics"]:
        for column in ("pair_mae", "mean_pair_rmse", "pooled_mae"):
            np.testing.assert_allclose(
                result["metrics"][k][column], past["metrics"][k][column], rtol=0, atol=1e-12
            )
    require(
        result["paper_rows"] == past["paper_rows"]
        and result["pairs"] == past["pairs"]
        and result["rows"] == past["rows"],
        "Historical coverage changed",
    )
    path = a.run / "evaluation" / (a.name + ".npz")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **models, total=d["total"][active], pid=ids, identities=names)
    print(
        stats,
        save(
            path.with_suffix(".json"),
            dict(
                **result,
                physical=stats,
                protocol=geometry.PROTOCOL,
                parent=PAST[a.name],
                program=digest(__file__),
                arrays=digest(path),
                release=a.release,
                choice=manifest["choice"],
            ),
        ),
    )


if __name__ == "__main__":
    from pathlib import Path

    p = replay.cli()
    p.add_argument("--run", type=Path)
    p.add_argument("--release")
    review(p.parse_args())
