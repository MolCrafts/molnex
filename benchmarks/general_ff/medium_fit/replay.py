"""Verify all candidate optima from graph-only features and raw development labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fixed_fit import publish, selection
from fixed_fit.contract import digest, read, require, save
from generalization.geometry import pull
from medium_contacts import ledger
from medium_fit import geometry, kernel, reference, training
from rank_fit import replay as legacy
from rigid_force import replay as radial_replay


def starts(previous):
    info = publish.header(previous, geometry.BASE, "60A")
    require(info["origin"]["permanent_rank"] == 2, "Different warm start")
    return {
        m: publish.weights(previous, info, info["choice"][m], {(1024, 4)}) for m in kernel.MODES
    }


def metrics(item):
    return np.array([item[k] for k in training.METRICS])


def check_score(item, control):
    rec = training.report(metrics(item), control)
    np.testing.assert_allclose(rec["relative"], item["relative"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(rec["score"], item["score"], rtol=0, atol=1e-11)


def choose(root, previous):
    start = starts(previous)
    records, sources = selection.audit(
        root,
        kernel.ARMS,
        kernel.TOTAL,
        kernel.REPORT,
        (1024, 4),
        lambda item: float(training.IMPORTANCE @ item["relative"]),
    )
    data = read(root / "cache/fitting.json", sources["data"])
    history = read(root / "results/history.json", sources["history"])
    for k in kernel.ARMS:
        mode = k.split("_")[-1]
        s = metrics(data["controls"]["metrics"][k])
        for row in history["history"]:
            check_score(row["validation"][k], s)
        records[k]["weights"] += start[mode]
    return records, sources


def winners(records):
    require(set(records) == set(kernel.ARMS), "Incomplete optimization arms")
    out = {}
    for m in kernel.MODES:
        options = [k for k in kernel.ARMS[2:] if k.endswith("_" + m)]
        out[m] = min(
            options, key=lambda k: (records[k]["score"], records[k]["step"], kernel.ARMS.index(k))
        )
        out["control_" + m] = "control_" + m
    return out


def gates(choice, report):
    return {
        m: bool(report[choice[m]]["score"] < 1 and max(report[choice[m]]["relative"][:3]) <= 1.12)
        for m in kernel.MODES
    }


def join(root, previous, contacts, weights, base, des, production, small, matrices, h):
    original = read(previous / "cache/fitting.json", geometry.PARENT)
    a, records, encoder = legacy.recover(base, des, production, small, weights, matrices, original)
    b, plan = reference.evaluate(root, contacts, weights, "dev", matrices)
    ids, e, f = ledger.load(contacts, "dev", h["labels"]["dev"], h["reference"])
    require(
        ids == plan["indices"] and plan["graphs"] == 64 and len(records) == 752,
        "Changed dev roster",
    )
    b.update(
        group=np.repeat(np.arange(752, 1072), 3),
        domain=np.ones(960, bool),
        y=e.ravel(),
        force=f.reshape(-1, 3),
    )
    require(set(a) - {"pivot", "solve"} == set(b), "Missing reference columns")
    arrays = {k: np.concatenate((a[k], b[k])) for k in b}
    arrays["medium"] = np.arange(len(arrays["group"])) >= 22760
    require(len(arrays["group"]) == 23720 and len(plan["pairs"]) == 320, "Incomplete graph replay")
    return arrays, records + plan["pairs"], dict(legacy=encoder, extra=plan)


def summarize(a, key):
    # Independent per-pair evaluation without the batch scheduler or development reducer.
    domains = (~a["domain"], a["domain"] & ~a["medium"], a["medium"])
    force = np.linalg.norm(a["f_" + key] - a["force"], axis=1)
    energy = abs(a[key] - a["y"])
    values = []
    for field, d in ((energy, 0), (energy, 1), (force, 1), (energy, 2), (force, 2)):
        group = a["group"][domains[d]]
        residual = field[domains[d]]
        ids, counts = np.unique(group, return_counts=True)
        require(len(ids) == (240, 512, 320)[d] and (np.diff(group) >= 0).all(), "Pair ordering")
        if d:
            require(np.all(counts == 3), "Missing three-pose curve")
        rows = np.split(residual, np.cumsum(counts)[:-1])
        values.append(np.mean([(r.mean(), np.sqrt(np.mean(r * r))) for r in rows], axis=0))
    return np.stack(values)


def compare(result, expected):
    for k in ("score", "relative", *training.METRICS):
        np.testing.assert_allclose(result[k], expected[k], atol=1e-9, rtol=1e-13)


def run(root, previous, contacts, weights, base, des, production, small, stamp):
    torch.set_num_threads(1)
    checked = read(root / "evidence/readiness.json")
    h, d = pull(root / "cache", "fitting", stamp)
    selected, sources = choose(root, previous)
    require(
        h["protocol"] == geometry.PROTOCOL == checked["protocol"]
        and h["initial"] == geometry.BASE
        and sources["data"] == checked["inputs"] == stamp,
        "Changed development protocol or inputs",
    )
    init = starts(previous)
    for i, m in enumerate(kernel.MODES):
        np.testing.assert_array_equal(d["start"][:, i], init[m])
    matrices = {k: rec["weights"] for k, rec in selected.items()} | init
    arrays, records, encoder = join(
        root, previous, contacts, weights, base, des, production, small, matrices, h
    )
    radial_replay.check(arrays, h, d, records)
    np.testing.assert_array_equal(arrays["medium"], d["medium"][d["dev"]])
    norm = {k: summarize(arrays, k) for k in init}
    expected = read(root / "evidence/calibration.json")["initial"]
    report = {}
    for k, rec in selected.items():
        m = k.split("_")[-1]
        initial = training.report(norm[m], norm[m])
        compare(initial, expected[k])
        compare(initial, h["controls"]["metrics"][k])
        row = training.report(summarize(arrays, k), norm[m])
        compare(row, rec["metrics"])
        report[k] = dict(**row, step=rec["step"])
        print(k, report[k], flush=True)
    choice = winners(selected)
    require(winners(report) == choice, "Independent replay changed selection")
    status = gates(choice, report)
    path = root / "results/development.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez(path, **arrays)
    print(
        choice,
        status,
        save(
            path.with_name("replay.json"),
            dict(
                sources=sources,
                protocol=geometry.PROTOCOL,
                base=geometry.BASE,
                program=digest(Path(__file__)),
                readiness=digest(root / "evidence/readiness.json"),
                native=checked["native"],
                choice=choice,
                eligible=status,
                scores=report,
                arrays=digest(path),
                records=records,
                encoder=encoder,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "contacts", "weights", "base", "des", "production", "small"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
