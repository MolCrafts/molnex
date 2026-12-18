"""Molecule-weighted scores and paired intervals with scaffold-level resampling."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from conformers import evaluate, export, resample
from conformers.data import DATA
from multiframe import freeze
from nonbonded.identity import digest, read, save

BASE = ("m24", "b8m", "r1", "b8m_q", "b8m_mu", "r1_q", "r1_mu")
EXTRA = {"own": (), "ff": ("ff",), "common": ("ff", "pol_q", "pol")}


def panel(rows, extra=(), paired=True):
    if not rows:
        return dict(n=0)
    ordered = sorted(rows, key=lambda r: (r["group"], r["uid"]))
    n = len(ordered)
    methods = BASE + extra
    keys = [r["group"] for r in ordered]
    values = {k: np.array([r["scores"][k] for r in ordered]) for k in methods}
    metrics = {}
    for k, v in values.items():
        if (
            v.shape != (n, len(evaluate.COLUMNS))
            or not np.isfinite(v).all()
            or v.min() < 0.0
            or (v[:, 0] > v[:, 1] + 1e-10).any()
        ):
            raise ValueError("Missing or invalid scores")
        metrics[k] = dict(
            mean=v.mean(0).tolist(),
            median=np.median(v, 0).tolist(),
            p95=np.quantile(v, 0.95, axis=0).tolist(),
            maximum=v.max(0).tolist(),
            worst=[ordered[i]["uid"] for i in v[:, 1].argsort()[::-1][:5]],
        )
    result = dict(
        n=n, scaffolds=len(set(keys)), frames=sum(r["frames"] for r in rows), metrics=metrics
    )
    if paired:
        pairs = [("m24", "b8m"), ("m24", "r1"), ("r1", "b8m")]
        for base in ("b8m", "r1"):
            pairs.extend([(base + "_mu", base + "_q"), (base + "_mu", base)])
        if "ff" in methods:
            pairs.extend((k, "ff") for k in ("m24", "b8m", "r1", "r1_mu"))
        if "pol" in methods:
            pairs.extend((k, "pol") for k in ("m24", "b8m", "r1", "r1_mu"))
            pairs.extend([("pol", "pol_q"), ("pol", "ff")])
        delta = np.stack([values[a][:, :2] - values[b][:, :2] for a, b in pairs], axis=1)
        limits = resample.bootstrap(delta.reshape(n, -1), keys).reshape(2, len(pairs), 2)
        all_tests = {}
        for j, (a, b) in enumerate(pairs):
            d = delta[:, j]
            lo, hi = limits[:, j]
            all_tests[a + "-" + b] = dict(
                delta=d.mean(0).tolist(),
                lower=lo.tolist(),
                upper=hi.tolist(),
                fraction_better=(d < 0).mean(0).tolist(),
                both=bool((hi < 0).all()),
            )
        result["paired"] = all_tests
    return result


def stratified(rows):
    partitions = dict(
        previous=lambda r: str(r["previous"]),
        size=lambda r: "1-24" if r["n"] <= 24 else "25-34" if r["n"] <= 34 else "35+",
        charge=lambda r: str(r["net"]),
        source=lambda r: r["subset"],
        chemistry=lambda r: (
            "P"
            if 15 in r["elements"]
            else "S"
            if 16 in r["elements"]
            else "halogen"
            if set(r["elements"]) & {9, 17, 35, 53}
            else "other"
        ),
    )
    details = {}
    for name, source in partitions.items():
        parts = {}
        for r in rows:
            parts.setdefault(source(r), []).append(r)
        details[name] = {k: panel(v, paired=False) for k, v in parts.items()}
    details["contains"] = {
        z: panel([r for r in rows if z in r["elements"]], paired=False)
        for z in sorted({z for r in rows for z in r["elements"]})
    }
    return details


def summary(rows):
    if (
        len({r["uid"] for r in rows}) != 5397
        or len(rows) != 5397
        or sum(r["net"] == 0 for r in rows) != 5236
        or sum(r["frames"] for r in rows) != 269621
        or len({r["group"] for r in rows}) != 4303
    ):
        raise ValueError("Wrong roster")
    panels = {}
    for tag, zero in (("neutral", True), ("charged", False)):
        subset = [r for r in rows if (r["net"] == 0) == zero]
        group = {}
        for label, extra in EXTRA.items():
            selected = [r for r in subset if set(extra) <= set(r["scores"])]
            group[label] = panel(selected, extra)
            if label != "own":
                available = set(evaluate.DOMAINS[extra[-1]])
                group[label]["excluded"] = Counter(
                    ",".join(map(str, sorted(set(r["elements"]) - available)))
                    for r in subset
                    if not set(extra) <= set(r["scores"])
                )
            if label == "own":
                group[label]["strata"] = stratified(selected)
        panels[tag] = group
    primary = panels["neutral"]["own"]["paired"]
    return dict(
        panels=panels,
        seed=137,
        replicates=4096,
        passes=all(primary["m24-" + k]["both"] for k in ("b8m", "r1")),
    )


def run(root, work, stamp):
    export.require(root, work)
    f = root / "evaluation"
    obj = read(f / "scores.json", stamp)
    if (
        obj["input"] != DATA
        or obj["source"] != digest(Path(evaluate.__file__))
        or obj["release"] != freeze.OUT
        or obj["columns"] != list(evaluate.COLUMNS)
        or obj["official"] != digest(root / "external/models.json")
        or obj["ours"] != digest(f / "models.json")
    ):
        raise ValueError("Unrecognized model scores")
    results = summary(obj["results"])
    for tag, sections in results["panels"].items():
        for name, s in sections.items():
            print(
                tag,
                name,
                s["n"],
                {k: np.round(v["mean"][:2], 5).tolist() for k, v in s.get("metrics", {}).items()},
            )
    results.update(
        release=freeze.OUT,
        input=DATA,
        scores=stamp,
        columns=evaluate.COLUMNS,
        source=digest(Path(__file__)),
        bootstrap=digest(Path(resample.__file__)),
    )
    print(results["passes"], save(f / "summary.json", results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
