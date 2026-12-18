"""Describe training support on a published retrospective panel with unmodified scores."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from contact_check import story
from contact_coverage import distances as ds
from contact_coverage import screen
from nonbonded.identity import digest, read, save

INDEX = "d770467764cbe09c4e5f93a21191857967bd693a272905cac04d46473790cc89"
METHODS = ("p27", "s27", "ff", "pol")
FIELDS = ("number", "donor", "acceptor", "label", "seen", "nearest", "total", *METHODS)


def errors(sample, method):
    valid = [r for r in sample if r[method] is not None]
    diff = [r[method] - r["total"] for r in valid]
    if not diff:
        return {"n": 0}
    total = math.fsum(map(abs, diff))
    worst = max(range(len(diff)), key=lambda i: abs(diff[i]))
    return dict(
        n=len(diff),
        mae=total / len(diff),
        bias=math.fsum(diff) / len(diff),
        absolute_sum=total,
        positive=sum(x > 0 for x in diff),
        maximum=abs(diff[worst]),
        worst=valid[worst]["number"],
        wrong_sign=sum(r[method] * r["total"] < 0 for r in valid),
    )


def summary(records, level):
    data = {}
    base = {m: errors(records, m).get("absolute_sum", 0) for m in METHODS}
    groups = {"all": records}
    for name in ds.RANGES:
        groups[name] = [r for r in records if r[f"{level}_all_region"] == name]
    for name, subset in groups.items():
        result = data[name] = {"n": len(subset)}
        for m in METHODS:
            stat = result[m] = errors(subset, m)
            if base[m] > 0:
                stat["share"] = stat.get("absolute_sum", 0) / base[m]
    for k in ["n", *METHODS]:

        def value(tag):
            return data[tag]["n"] if k == "n" else data[tag][k]["n"]

        if sum(value(t) for t in ds.RANGES) != value("all"):
            raise ValueError("Incomplete partition")
    return data


def run(root, base, contacts):
    index = read(root / "evidence/index.json", INDEX)
    if (
        index["lookup"] != screen.REFERENCE
        or digest(Path(ds.__file__)) != index["query"]
        or digest(root / "records/distances.json") != screen.REFERENCE
        or index["panel"] != story.PLAN
    ):
        raise ValueError("Incorrect lookup")
    support = read(root / "records/coverage.json", index["cases"])
    ordered, _ = story.rows(base, contacts)
    records = []
    for t in ordered:
        meta = support[str(t["number"])]
        if (
            meta["closest"] != t["closest"]
            or abs(meta["distance"] - t["nearest"]) > 1e-10
            or any(
                t["z"][i] != screen.SYMBOLS[meta[v][0]]
                for i, v in zip(t["closest"], ("left", "right"), strict=True)
            )
        ):
            raise ValueError("Nearest pair mismatch")
        row = {k: t[k] for k in FIELDS}
        row.update(
            ties=meta["ties"],
            left_z=meta["left"][0],
            right_z=meta["right"][0],
            left_class=meta["left"][1],
            right_class=meta["right"][1],
            left_map=t["closest"][0] + 1,
            right_map=t["closest"][1] + 1 - t["n"],
        )
        for level in ds.LEVELS:
            for source in ds.SOURCES:
                for k, v in meta[level][source].items():
                    row[f"{level}_{source}_{k}"] = v
        records.append(row)
    if not len(support) == len({r["number"] for r in records}) == len(records) == 514:
        raise ValueError("Unexpected support")
    target = root / "records/coverage.csv"
    with target.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    domains = {
        "all": records,
        "Cl_S_P": [r for r in records if r["label"] in ("Cl", "S", "P")],
        "Br_I": [r for r in records if r["label"] in ("Br", "I")],
        **{z: [r for r in records if r["label"] == z] for z in ("Br", "I", "Cl", "S", "P")},
        "1325": [r for r in records if r["number"] == 1325],
    }
    results = {
        k: {level: summary(part, level) for level in ds.LEVELS} for k, part in domains.items()
    }
    print(
        save(
            root / "evidence/report.json",
            dict(
                index=INDEX,
                code=digest(Path(__file__)),
                csv=digest(target),
                energy="kcal/mol",
                distance="angstrom",
                results=results,
            ),
        )
    )
    for region, s in results["all"]["element"].items():
        print(region, s["p27"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("root", "base", "contacts"):
        p.add_argument(s, type=Path)
    run(**vars(p.parse_args()))
