"""Post hoc size and direction of static corrections and two-frame LS lower bounds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from consensus.distinct import SEAL
from consensus.error_budget import NAMES, aggregate, delta
from consensus.measure import FROZEN
from consensus.prepare import PREVIOUS
from consensus.target_qm import PANEL, SELECTED, SOURCE
from medium.point_bounds import decompose, frame
from medium.validate_reference import checked, digest, read
from train import load_weights, save_json

PLAN = "52f0bc868d12005d3be63176e7b53ca13477507091a24bf938b21e71dfa8f3e3"


def design(folder, grids, row, stamp):
    key = row["uid"] + "_base"
    path = checked(folder / "probes" / (key + ".npz"), stamp)
    points = {"1.6": grids[key + "_1.6"]}
    with np.load(path) as ref:
        return frame(row["x"], points, ref)


def changes(system, table, scores):
    return {
        k: delta(system, table["b8m"], v, scores[k], scores["b8m"])
        for k, v in table.items()
        if k != "b8m"
    }


def primary(a, static, source, selection):
    other = a.ensemble / "analysis"
    frozen = read(checked(other / "frozen.json", FROZEN))
    extra = read(checked(other / "charges.json", frozen["charges"]))
    c = read(other / "primary.json")
    check = {
        r["uid"]: r["base"]["scores"]
        for r in read(checked(other / "primary-records.json", c["records"]))
    }
    parent = a.geometry / "analysis"
    first = read(parent / "primary.json")
    scored = read(checked(parent / "primary-records.json", first["results"]))
    scores = {r["uid"]: r["scores"] for r in scored}
    ledger = read(checked(parent / "primary-references.json", first["references"]))
    # The charge generated with seed 137 is only used by this single-frame audit.
    data = load_weights(checked(parent / "tables.pt", PREVIOUS), "cpu")
    dist = {r["uid"]: r["source"] for r in selection["all_valid"]}
    result = []
    with np.load(checked(a.geometry / "probes/points.npz", source["points_sha256"])) as grid:
        for s in source["records"]:
            uid = s["uid"]
            if uid not in scores:
                continue
            system = design(a.geometry, grid, s, ledger[uid + "_base"]["sha256"])
            table = {k: np.asarray(extra[uid][k]) for k in ("b8m", "c8", "mean8")}
            table["single"] = data[uid]["matched"].numpy()
            values = dict(check[uid], single=scores[uid]["matched"])
            if uid in dist:
                table["generated"] = data[uid]["generated"].numpy()
                table["c8a"] = np.asarray(static[uid]["c8a"])
                values["generated"] = scores[uid]["generated"]
                values["c8a"] = [
                    float(np.linalg.norm(b @ table["c8a"] - y))
                    for b, y in (system[k] for k in NAMES)
                ]
            result.append(
                dict(
                    uid=uid,
                    group=s["group"],
                    source=changes(system, table, values),
                    source_distance=dist.get(uid),
                )
            )
    return result


def transfer(a, static, source, selection):
    folder = a.root / "analysis"
    report = read(folder / "transfer.json")
    pairs = {
        r["uid"]: r
        for r in read(checked(folder / "transfer-records.json", report["records"]))
        if "target" in r
    }
    original = {r["uid"]: r for r in source["records"]}
    panel = read(checked(a.root / "probes/panel.json", PANEL))
    eligible = {r["uid"]: r["symmetry"] for r in selection["records"]}
    if report["frozen"] != SEAL or pairs.keys() != eligible.keys():
        raise ValueError("Different predictions")
    rows = []
    with (
        np.load(checked(a.geometry / "probes/points.npz", source["points_sha256"])) as first,
        np.load(checked(a.root / "probes/points.npz", panel["points_sha256"])) as other,
    ):
        for t in panel["records"]:
            uid = t["uid"]
            s = original[uid]
            record = pairs[uid]
            systems = [
                design(a.geometry, first, s, record["source"]["reference"]),
                design(a.root, other, t, record["target"]["reference"]),
            ]
            table = {k: np.asarray(v) for k, v in static[uid].items()}
            if set(table) != {"b8m", "single", "mean8", "c8", "c8a"}:
                raise ValueError("Unknown table on the isolated target")
            labels = np.asarray(s["graph"]["equivalent"])
            bounds = {k: decompose(systems, labels, s["net"], table, k) for k in NAMES}
            row = dict(uid=uid, group=s["group"], symmetric_distance=eligible[uid], bounds=bounds)
            for name, system in zip(("source", "target"), systems, strict=True):
                row[name] = changes(system, table, record[name]["scores"])
            rows.append(row)
    return rows


def run(a):
    checked(a.root / "diagnostics.md", PLAN)
    path = a.root / "analysis"
    seal = read(checked(path / "frozen.json", SEAL))
    static = read(checked(path / "static.json", seal["charges"]))
    source = read(checked(a.geometry / "probes/panel.json", SOURCE))
    picked = read(checked(a.root / "probes/selection.json", SELECTED))
    paired = a.mode == "paired"
    rows = (transfer if paired else primary)(a, static, source, picked)
    result = aggregate(rows, paired)
    records = path / ("budget-" + a.mode + "-records.json")
    save_json(rows, records)
    report = dict(
        protocol=PLAN,
        source=SOURCE,
        seal=SEAL,
        code=digest(Path(__file__)),
        mode=a.mode,
        columns=["base_squared", "step_squared", "twice_overlap", "predicted_squared"],
        metrics=NAMES,
        records=digest(records),
        **result,
    )
    save_json(report, path / ("budget-" + a.mode + ".json"))
    for label, group in result["groups"].items():
        print(
            label,
            next(iter(group.values()))["count"],
            {k: np.round(v["cosine"], 3).tolist() for k, v in group.items()},
        )
    if paired:
        print(result["bounds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "geometry", "ensemble"):
        p.add_argument(name, type=Path)
    p.add_argument("--mode", choices=("primary", "paired"), required=True)
    run(p.parse_args())
