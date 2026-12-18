"""Read-only selection audit for the packed fits. No test-set inputs or fitting routines."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from fixed_fit.contract import digest, read, require


def state(folder, step, key):
    path = folder / f"state-{step}.pt"
    payload = torch.load(path, weights_only=True, map_location="cpu")
    require(payload["key"] == key and payload["step"] == step, "Wrong snapshot")
    return payload


def audit(root, arms, steps, report, shape, score, *, data_key="inputs"):
    records = root / "results"
    latest = read(records / "latest.json")
    selected = read(records / "selected.json")
    curves = read(records / "history.json", selected["history"])
    ev = root / "evidence"
    go = read(ev / "approval.json")
    task = go["config"]["task"]
    key = go["key"]
    require(
        go["decision"] == "GO"
        and key == curves["key"] == selected["key"]
        and task[data_key] == digest(root / "cache/fitting.json")
        and task["steps"] == steps
        and task["report"] == report
        and task["arms"] == list(arms),
        "Different fit",
    )
    require(all(digest(ev / p) == h for p, h in go["evidence"].items()), "Stale approval")
    require(
        latest["step"] == steps
        and latest["file"] == f"state-{steps}.pt"
        and latest["digest"] == digest(records / latest["file"]),
        "Invalid terminal checkpoint",
    )
    final = state(records, steps, key)
    rows = curves["history"]
    require(
        [r["step"] for r in rows] == list(range(report, steps + 1, report))
        and rows == final["history"]
        and set(arms) == set(selected["candidates"]) == set(final["selected"]),
        "Incomplete fit",
    )
    for row in rows:
        require(
            set(row["validation"]) == set(arms)
            and len(row["loss"]) == len(arms)
            and np.isfinite(row["loss"]).all()
            and min(row["mean_grad"]) > 0,
            "Invalid training report",
        )
        for arm in arms:
            item = row["validation"][arm]
            require(
                math.isfinite(item["score"]) and abs(item["score"] - score(item)) < 1.0e-11,
                "Selection rule",
            )
    result = {}
    stamps = {}
    for i, arm in enumerate(arms):
        row = min(rows, key=lambda rec: rec["validation"][arm]["score"])
        metric = row["validation"][arm]
        n = row["step"]
        choice = selected["candidates"][arm]
        snapshot = final["selected"][arm]
        require(
            n == choice["step"] == snapshot["step"]
            and choice["score"] == snapshot["score"] == metric["score"],
            "Changed optimum",
        )
        w = np.array(choice["weights"], dtype=np.float64)
        require(w.shape == shape and np.isfinite(w).all(), "Invalid matrix")
        np.testing.assert_array_equal(w, snapshot["weights"].numpy())
        run = state(records, n, key)
        require(
            run["history"] == rows[: n // report]
            and tuple(run["state"][0].shape) == (shape[0], len(arms), shape[1]),
            "Stale snapshot",
        )
        np.testing.assert_array_equal(w, run["state"][0][:, i].numpy())
        stamps[str(n)] = digest(records / f"state-{n}.pt")
        result[arm] = dict(weights=w, step=n, score=choice["score"], metrics=metric)
    sources = dict(
        approval=digest(ev / "approval.json"),
        history=selected["history"],
        selection=digest(records / "selected.json"),
        snapshots=stamps,
        terminal=latest["digest"],
        key=key,
        data=task[data_key],
        program=digest(Path(__file__)),
    )
    return result, sources


def verify(root, stamp, protocol):
    h = read(root / "results/replay.json", stamp)
    require(
        digest(root / "evidence/training.md") == protocol,
        "Stale replay or protocol",
    )
    refs = h["sources"]
    for p, k in (
        ("results/history.json", "history"),
        ("results/selected.json", "selection"),
        ("evidence/approval.json", "approval"),
        ("cache/fitting.json", "data"),
    ):
        require(digest(root / p) == refs[k], "Changed source " + k)
    require(digest(Path(__file__)) == refs["program"], "Different audit")
    return h
