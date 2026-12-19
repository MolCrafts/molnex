"""Seal scope and graph comparisons before evaluating any interaction in 29."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from cross_domain.reserve import skeleton_id
from generalization.audit import POSES
from generalization.organic import SHEF
from generalization.shef import prior
from long_range.graphs import QUALITY
from long_range.quality import DATA, PROTOCOL
from nonbonded.descriptors import graph_features
from nonbonded.identity import digest, hashtext, pair, read, save
from nonbonded.tables import predict

GRAPHS = "4ca32404b1bb3661444301f7ff35bb0f54c94685b5f85b3078cb0b8b1673737c"


def blocked(args):
    locked = read(args.organic / "records/shef.json", SHEF)
    book = read(args.organic / "data/poses.json", POSES)
    old = prior(args.base, args.previous, args.atlas) | set(locked["labels"].values())
    for row in book["records"]:
        left, right = [book["monomers"][row[k]]["key"] for k in ("left", "right")]
        old.add(pair(left, right))
    return {skeleton_id(k) for k in old}


def assign(graphs, curves, deny):
    cat = {k: v["graph"] for k, v in graphs.items() if "graph" in v}
    keys = sorted({v["key"] for v in cat.values()}, key=lambda k: hashtext("general-ff-29|" + k))
    if len(keys) != len(cat):
        raise ValueError("Need to group repeated monomer aliases")
    side = {v: ("A" if i % 2 == 0 else "B") for i, v in enumerate(keys)}
    output = []
    for row in curves:
        a, b = row["a"], row["b"]
        meta = dict(index=row["index"], left=a, right=b, frames=row["frames"], group=row["group"])
        if a not in cat or b not in cat:
            output.append(dict(**meta, reason="unsupported_or_unresolved"))
            continue
        name = pair(cat[a]["key"], cat[b]["key"])
        if skeleton_id(name) in deny:
            output.append(dict(**meta, reason="previous"))
            continue
        i, j = side[cat[a]["key"]], side[cat[b]["key"]]
        classes = set()
        if not (graphs[a]["registry"] and graphs[b]["registry"]):
            classes.add("unconfirmed")
        if graphs[a]["formal"] or graphs[b]["formal"]:
            classes.add("formal")
        support = not (set(cat[a]["z"] + cat[b]["z"]) & {35, 53})
        output.append(
            dict(
                **meta,
                reason=None,
                partition=i if i == j else "X",
                pair=hashtext(name),
                label="_".join(sorted(classes)) if classes else "main",
                polar_elements=support,
                self_pair=a == b,
            )
        )
    return cat, output


def run(args):
    root = args.root
    status = read(root / "records/graphs.json", GRAPHS)
    if (
        status["quality"] != QUALITY
        or digest(root / "evidence/audit.md") != PROTOCOL
        or any(
            digest(root / "resources" / name) != stamp for name, stamp in status["files"].items()
        )
    ):
        raise ValueError("Changed graph provenance")
    curves = read(root / "records/data.json", DATA)["records"]
    graphs = status["table"]
    excluded = blocked(args)
    cat, output = assign(graphs, curves, excluded)
    entries = [r for r in output if r["reason"] is None]
    if (
        len(output) != len(curves)
        or len({r["pair"] for r in entries}) != len(entries)
        or any(r["index"] != i for i, r in enumerate(output))
    ):
        raise ValueError("Incomplete curves or aliases")
    catalog = save(root / "records/catalog.json", cat)
    model = predict(args, cat)
    for s in model["tables"].values():
        graph_features(s)
    source = save(root / "records/r1.json", model)
    counts = Counter(str(r["reason"]) for r in output)
    stats = Counter((r["partition"] + "_" + r["label"]) for r in entries)
    matched = Counter(r["partition"] for r in entries if r["polar_elements"])
    print("graph", len(cat), counts, stats, "pol", matched, "drift", model["max_drift"], flush=True)
    print(
        save(
            root / "records/reserve.json",
            dict(
                counts=counts,
                groups=stats,
                pol=matched,
                records=output,
                geometry=DATA,
                graphs=GRAPHS,
                excluded=hashtext("\n".join(sorted(excluded))),
                catalog=catalog,
                r1=source,
                code=digest(Path(__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "previous", "atlas", "organic", "model"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
