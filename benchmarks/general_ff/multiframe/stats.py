"""One-shot, scaffold-paired 24A confirmation with separate common domains."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from compare import molecular_stats as molecular
from multiframe import confirm, diagnostic, external, freeze
from nonbonded.identity import digest, read, save
from production.statistics_r1 import COLUMNS, REPLICATES, SEED

OWN = ("m24", "b8m", "r1", "b7s")
BASE = ("b8m", "r1")
OTHER = ("ff", "pol_q", "pol")
DOMAINS = {"own": (), "ff": ("ff",), "common": OTHER}


def describe(rows, methods, contrasts):
    stats = molecular.compare(rows, methods, contrasts)
    for k in methods:
        x = np.asarray([r["scores"][k][:2] for r in rows])
        stats["metrics"][k].update(
            p95=np.quantile(x, 0.95, axis=0).tolist(),
            worst=[[rows[i]["uid"] for i in x[:, j].argsort()[::-1][:5]] for j in (0, 1)],
        )
    return stats


def panel(rows):
    result = {}
    for name, extra in DOMAINS.items():
        methods = (*OWN, *extra)
        take = [r for r in rows if set(methods) <= set(r["scores"])]
        exclusions = Counter()
        for r in rows:
            if not set(OWN) <= set(r["scores"]) <= set(OWN + OTHER) or (
                ("pol" in r["scores"]) != ("pol_q" in r["scores"])
            ):
                raise ValueError("Incomplete model coverage")
            if set(methods) - set(r["scores"]):
                exclusions[",".join(map(str, r["elements"]))] += 1
        if not take:
            result[name] = dict(n=0, excluded=exclusions)
            continue
        pairs = [("m24", v) for v in methods if v != "m24"] + [("r1", "b8m")]
        pairs += [(k, v) for v in extra for k in BASE]
        if name == "common":
            pairs += [("pol", "pol_q"), ("pol", "ff")]
        stats = describe(take, methods, pairs)
        stats["excluded"] = exclusions
        stats["net"] = {
            net: describe(selected, methods, pairs)
            for net in (-1, 0, 1)
            if (selected := [r for r in take if r["net"] == net])
        }
        stats["positive_homo"] = {
            flag: describe(selected, methods, [])
            for flag in ("yes", "no")
            if (selected := [r for r in take if bool(r["positive_homo"]) == (flag == "yes")])
        }
        result[name] = stats
    return result


def criteria(groups):
    primary = groups["second"]["own"]["paired"]
    better = {k: primary["m24-" + k]["both"] for k in BASE}
    worse = {}
    for window in ("independent", "second"):
        low = groups[window]["own"]["paired"]["m24-b8m"]["lower"]
        worse[window] = [name for name, v in zip(COLUMNS[:2], low, strict=True) if v > 0.0]
    return dict(
        improved_both=better,
        worse_vs_b8m=worse,
        passes_both_baselines=all(better.values()),
        reject_general=any(worse.values()),
    )


def summary(records, floors):
    a = [r for r in records if r["name"] == "independent"]
    b = [r for r in records if r["name"] == "alternate"]
    if (
        len(records) != 1257
        or set(floors) != {r["uid"] for r in b}
        or Counter(r["net"] for r in a) != {k: 256 for k in (-1, 0, 1)}
        or Counter(r["net"] for r in b) != {k: 163 for k in (-1, 0, 1)}
        or len({r["reference"] for r in records}) != len(records)
    ):
        raise ValueError("Panel inventory")
    matched, both = molecular.match(a, b)
    for u, v, row in zip(matched, b, both, strict=True):
        row["positive_homo"] = u["positive_homo"] or v["positive_homo"]
    profiles = dict(independent=a, matched=matched, second=b, both=both)
    groups = {tag: panel(rows) for tag, rows in profiles.items()}
    bounds = {
        tag: diagnostic.summary(
            [floors[r["uid"]] for r in b if tag == "all" or str(r["net"]) == tag]
        )
        for tag in ("all", "-1", "0", "1")
    }
    return dict(
        columns=COLUMNS,
        replicates=REPLICATES,
        seed=SEED,
        groups=groups,
        criteria=criteria(groups),
        bounds=bounds,
    )


def run(work, stamp):
    freeze.require(work)
    folder = work / "evaluation"
    doc = read(folder / "records.json", stamp)
    expected = dict(
        source=digest(Path(confirm.__file__)),
        protocol=external.CONFIRM,
        release=freeze.OUT,
        labels=confirm.LABELS,
        external=confirm.OTHER,
        tables=digest(folder / "tables.json"),
        diagnostic=digest(Path(diagnostic.__file__)),
    )
    if any(doc[k] != v for k, v in expected.items()) or not 0 <= doc["check"] < 1e-9:
        raise ValueError("Changed protocol or confirmation")
    report = summary(doc["records"], doc["floors"])
    report.update(
        source=digest(Path(__file__)),
        records=stamp,
        **{k: doc[k] for k in ("release", "protocol", "labels", "tables", "external")},
    )
    for name, p in report["groups"].items():
        for part in ("own", "ff", "common"):
            r = p[part]
            if r["n"]:
                print(
                    name,
                    part,
                    r["n"],
                    {k: np.round(v["mean"][:2], 6).tolist() for k, v in r["metrics"].items()},
                )
    print(report["criteria"])
    print(save(folder / "summary.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
