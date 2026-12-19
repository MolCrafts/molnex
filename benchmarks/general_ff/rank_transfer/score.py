"""Assemble panels by their original row indices, preserving partial official coverage."""

from __future__ import annotations

import numpy as np

from cross_domain import comparison
from generalization import history, history_stats
from nonbonded.identity import digest, read, save
from rank_transfer import panel, replay

ES = (*history_stats.ELECTRO, "dipole", "quad")
TOTAL = ("s30", "p30", *replay.RADIAL, "ff_total", "pol_total")
DIFF = (
    ("dipole", "cp"),
    ("quad", "dipole"),
    *(("quad", k) for k in history_stats.ELECTRO),
    ("cloud", "cp"),
    ("cloud", "pol"),
    ("cp", "pol"),
)
PAIRS = tuple(
    (j + "60r2", k) for j in "sp" for k in (j + "30", j + "30r2", "ff_total", "pol_total")
) + (("p60r2", "s60r2"), ("s30r2", "s30"), ("p30r2", "p30"), ("p30", "pol_total"))


def put(y, owner, arrays, index, shards, blocks, live):
    pos = arrays["pos"]
    group = arrays["group"]
    if (
        not np.issubdtype(pos.dtype, np.integer)
        or not np.issubdtype(group.dtype, np.integer)
        or pos.ndim != 1
        or group.shape != pos.shape
        or not np.array_equal(np.unique(group), np.arange(index, blocks, shards))
        or np.any(np.diff(group) < 0)
        or len(np.unique(pos)) != len(pos)
        or np.any(pos < 0)
        or np.any(pos >= len(live))
        or not live[pos].all()
        or (owner[pos] != -1).any()
    ):
        raise ValueError("Missing, duplicated or wrong row IDs")
    for k in y:
        if arrays[k].shape != pos.shape or not np.isfinite(arrays[k]).all():
            raise ValueError("Invalid prediction")
        y[k][pos] = arrays[k]
    owner[pos] = group


def combine(a, d, live, stamps):
    if len(stamps) != a.shards:
        raise ValueError("One receipt per shard required")
    graphs = set()
    owner = np.full(len(live), -1, dtype=int)
    y = {k: np.full(len(live), np.nan) for k in replay.KEYS}
    evidence = {}
    checks = []
    for index, receipt in enumerate(stamps):
        path = a.dest / "shards" / f"{a.name}-{a.shards}-{index}.npz"
        rec = read(path.with_suffix(".json"), receipt)
        if (
            rec["spec"] != panel.SPEC
            or rec["source"] != replay.source()
            or rec["pilot"]
            or rec["past"] != panel.PAST[a.name]
            or rec["index"] != index
            or rec["shards"] != a.shards
            or rec["name"] != a.name
            or rec["arrays"] != digest(path)
            or not rec["parity"] < 1.0e-10
        ):
            raise ValueError("Missing or invalid inputs")
        for k in ("source", "sign", "dipole", "readout"):
            if evidence.setdefault(k, rec[k]) != rec[k]:
                raise ValueError("Inconsistent readouts")
        graphs.update(rec["graphs"])
        checks.append(dict(rec["checks"], parity=rec["parity"]))
        with np.load(path, allow_pickle=False) as f:
            if len(f["pos"]) != rec["rows"] or set(f.files) != {"pos", "group", *y}:
                raise ValueError("Unexpected shard shape")
            put(y, owner, dict(f), index, a.shards, panel.SIZES[a.name][-1], live)
    if not np.array_equal(owner >= 0, live) or len(graphs) != panel.GRAPHS[a.name]:
        raise ValueError(("Coverage", len(graphs), int((owner >= 0).sum())))
    if a.name == "splinter":
        np.testing.assert_array_equal(owner, d["pid"])
    if set(d) & set(y):
        raise ValueError("Overwriting a baseline")
    d.update(y)
    return dict(evidence, shards=stamps, graphs=len(graphs), checks=checks)


def verify(previous, report, keys):
    if (report["pairs"], report["rows"]) != (previous["pairs"], previous["rows"]):
        raise ValueError("Changed comparison group")
    worst = 0.0
    for k in keys:
        old = previous["metrics"].get(k)
        now = report["metrics"].get(k)
        if (now is None) != (old is None):
            raise ValueError(("Changed coverage", k))
        if old is None:
            continue
        for metric, y in old.items():
            delta = abs(now[metric] - y)
            if not delta < 1.0e-10:
                raise ValueError(("Changed historical estimate", k, metric, delta))
            worst = max(worst, delta)
    return worst


def compare(d, groups, desc, old, kind, methods, tests, prior):
    scores = {}
    worst = 0.0
    for key, mask in groups.items():
        if not mask.any():
            continue
        core = key in history_stats.INTERVALS
        report = comparison.summarize(
            d, mask, core, desc, methods=methods, tests=tests if core else ()
        )
        worst = max(worst, verify(old[kind][key], report, prior))
        if not set(methods) - {"ff", "pol", "ff_total", "pol_total"} <= set(report["metrics"]):
            raise ValueError("Missing model")
        scores[key] = report
        if key in ("primary", "common"):
            print(
                kind,
                key,
                report["pairs"],
                report["rows"],
                {k: round(v["pair_mae"], 6) for k, v in report["metrics"].items()},
                flush=True,
            )
    if set(scores) != set(old[kind]):
        raise ValueError("Missing panel")
    return scores, worst


def report(a, d, m, desc, old, extra=()):
    final = tuple(
        (k, ref) for k in extra for ref in (k[0] + "60r2", k[0] + "30", "pol_total", "ff_total")
    )
    total, worst = compare(
        d,
        m,
        desc,
        old,
        "total",
        (*TOTAL, *extra),
        PAIRS + final,
        ("p30", "s30", "ff_total", "pol_total"),
    )
    out = dict(total=total, electrostatic={})
    if a.name in history.ES:
        matched = m["primary"] & np.isfinite(d["ff"]) & np.isfinite(d["pol"])
        groups = {k: v & d["es_valid"] for k, v in dict(m, common=matched).items() if k != "mono"}
        es, err = compare(
            dict(d, total=d["target"]),
            groups,
            desc,
            old,
            "electrostatic",
            ES,
            DIFF,
            history_stats.ELECTRO,
        )
        out["electrostatic"] = es
        worst = max(worst, err)
    return dict(
        out,
        panel=a.name,
        spec=panel.SPEC,
        prior=panel.PAST[a.name],
        seed=137,
        replicates=4096,
        source=digest(__file__),
        parity=worst,
    )


def run(a):
    d, m, desc, old, live = panel.inputs(a)
    evidence = combine(a, d, live, a.stamps)
    x = report(a, d, m, desc, old)
    print(save(a.dest / "records" / (a.name + "-60A.json"), dict(x, evidence=evidence)))


if __name__ == "__main__":
    p = panel.parser()
    p.add_argument("stamps", nargs="+")
    run(p.parse_args())
