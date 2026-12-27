"""Aggregate per-system medians before any cross-system timing comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from native_sections import tables
from nonbonded.identity import digest, read, save

# The signed pilot and complete roster bind the original timing code.
PILOT_DRIVER = "d58bf9f18786df7c80cae293c11693967950e934ac62d6e333ad6501c48b41a7"
PILOT_CONVERTER = "6ef57ddeadb021a142d36f93d475608a69b2ee12589b7b47d2fa07a26a3ffed6"
PILOT = "dcb9d8b538119876995b0abd907e308eaaa5e23eae60245c4128091aecf66f14"
SAMPLES = (5, 41, 42, 66, 73, 76, 78, 100, 105, 129, 137, 146, 152, 157, 223, 260)
TIMES = ("native", "staged", "user", "system", "compile", "loop", "total", "rss_kib")


def category(tag):
    if tag.startswith(("p60r2-", "s60r2-")):
        return "dimer"
    if tag.startswith("03b-"):
        return "trimer"
    return tag.split("-")[0]


def summarize(rows):
    modes = {r["mode"] for r in rows}
    if (
        len({r["dump"] for r in rows}) != 1
        or len({r["frames"] for r in rows}) != 1
        or len({r["pairs"] for r in rows}) != 1
        or len({r["curves"] for r in rows}) != 1
    ):
        raise ValueError("Different trajectories or input coverage")
    if modes not in ({"original", "both"}, {"original", *tables.MODES}):
        raise ValueError("Unexpected mode")
    out = {}
    for m in sorted(modes):
        q = [dict(r, total=r["compile"] + r["staged"]) for r in rows if r["mode"] == m]
        if sorted(v["replica"] for v in q) != [0, 1, 2]:
            raise ValueError("Incomplete time comparison")
        fixed = {}
        for k in ("pairs", "curves", "commands", "count", "size", "steps", "frames"):
            (fixed[k],) = {r[k] for r in q}
        values = {k: float(np.median([r[k] for r in q])) for k in TIMES}
        if (
            not np.isfinite(list(values.values())).all()
            or not values["native"] > 0.0
            or not values["total"] >= values["native"]
            or not values["rss_kib"] > 0
        ):
            raise ValueError("Invalid resource data")
        out[m] = dict(values, **fixed)
    return out


def group(data):
    before, after = ([v[k] for v in data] for k in ("original", "both"))
    out = dict(n=len(data))
    for metric in ("native", "staged", "total", "rss_kib", "commands", "size", "loop"):
        x, y = (np.array([r[metric] for r in s]) for s in (before, after))
        if metric == "loop" and not before[0]["steps"]:
            continue
        out[metric] = dict(
            before=float(np.median(x)),
            after=float(np.median(y)),
            ratio=float(np.median(x / y)),
            min=float((x / y).min()),
            max=float((x / y).max()),
            fewer=int((y < x).sum()),
            aggregate=float(x.sum() / y.sum()),
        )
    return out


def run(root, checks, stamp):
    first = read(root / "records/pilot.json", PILOT)
    ref = read(root / "records/cases.json", stamp)
    signature = ref["sign"]
    expected = {f"{arm.lower()}60r2-{number:04d}" for number in SAMPLES for arm in "SP"}
    expected.update(f"{b}-60A-{s}" for b in ("cluster", "mix", "water") for s in "SP")
    expected.update(("03b-S60", "03b-P60"))
    if (
        signature != dict(first["sign"], pilot=False)
        or signature["converter"] != PILOT_CONVERTER
        or signature["program"] != PILOT_DRIVER
        or signature["protocol"] != digest(root / "evidence/spec.md")
        or signature["timer"] != digest(checks / "native_table_timer.py")
        or set(ref["cases"]) != expected
    ):
        raise ValueError("Case roster or engine signature changed")
    sources = {}
    details = {}
    calls = frames = steps = 0
    for tag, receipt in ref["cases"].items():
        x = read(root / "cases" / (tag + ".json"), receipt)
        if x["sign"] != signature or x["tag"] != tag:
            raise ValueError("Unverified case")
        entries = x["entries"]
        details[tag] = summarize(entries)
        if len(details[tag]) != (
            4 if tag.endswith("0100") or category(tag) == "cluster" else 2
        ):
            raise ValueError("Incorrect timing variants")
        sources[tag] = x["parent"]
        calls += len(entries)
        frames += sum(r["frames"] for r in entries)
        steps += sum(r["steps"] for r in entries)
    groups = {}
    for k in ("dimer", "trimer", "cluster", "water", "mix"):
        groups[k] = group([r for name, r in details.items() if category(name) == k])
        print(k, groups[k]["native"], groups[k]["total"])
    summary = dict(
        program=digest(__file__),
        trace=stamp,
        parent=sources,
        groups=groups,
        cases=details,
        calls=calls,
        steps=steps,
        frames=frames,
        signature=signature,
    )
    print(save(root / "records/summary.json", summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("checks", type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
