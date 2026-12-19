"""After scoring, separate the uncorrectable transverse error from the signed correction."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import reference
from field_response import common as c
from nitrogen_transfer import control, forecast, restart


def split(normal, errors):
    """Use a common oriented normal for both geometries and both readouts."""
    n = np.asarray(normal, dtype=float)
    e = np.asarray(errors, dtype=float)
    c.require(
        n.shape == (3,) and e.shape == (2, 3) and np.isfinite(e).all() and abs(n @ n - 1) < 1e-11,
        "Expected normal and two errors",
    )
    parallel = e @ n
    rest = e - np.outer(parallel, n)
    np.testing.assert_allclose(rest[0], rest[1], rtol=0, atol=1e-11)
    size = float(np.linalg.norm(rest[0]))
    np.testing.assert_allclose(parallel**2 + size**2, (e * e).sum(1), rtol=0, atol=1e-11)
    update = float(parallel[1] - parallel[0])
    category = (
        "unchanged"
        if update == 0
        else (
            "wrong"
            if update * parallel[0] >= 0
            else "short"
            if parallel[0] * parallel[1] > 0
            else "exact"
            if parallel[1] == 0
            else "overshoot"
        )
    )
    return dict(
        signed_D=parallel.tolist(),
        delta_D=update,
        transverse_D=size,
        category=category,
        fraction=float(-update / parallel[0]) if parallel[0] != 0 else None,
    )


def report(rows):
    c.require(rows, "Empty diagnostic")
    return dict(
        n=len(rows),
        counts={
            k: sum(r["category"] == k for r in rows)
            for k in ["unchanged", "wrong", "short", "exact", "overshoot"]
        },
        mean_normal_D=np.abs([r["signed_D"] for r in rows]).mean(0).tolist(),
        mean_transverse_D=float(np.mean([r["transverse_D"] for r in rows])),
        fraction_quartiles=np.quantile(
            [r["fraction"] for r in rows if r["fraction"] is not None], [0.25, 0.5, 0.75]
        ).tolist(),
    )


def analyze(root):
    info, rows, exception = control.inputs(root)
    frame = {r["uid"]: r for r in forecast.panel(root)}
    pred = {r["uid"]: r for r in rows}
    groups = defaultdict(list)
    details = {}
    for r in info["observations"]:
        if r["reversal"] is None:
            continue
        key = r["parent"]
        v = frame[key]
        z = v["z"][v["site"][2]]
        err = np.subtract(r["errors_D"]["inverted"], r["errors_D"]["original"])
        check = split(v["normal"], err)
        np.testing.assert_allclose(
            np.abs(check["signed_D"]), np.asarray(r["reversal"])[:, 0], rtol=0, atol=1e-11
        )
        expect = -2 * v["t"] * pred[key + "_original"]["coefficient"] * reference.DEBYE
        np.testing.assert_allclose(check["delta_D"], expect, atol=1e-11, rtol=0)
        details[key] = check
        for k in ["all", r["band"], "neighbor_" + str(z), "B_Si" if r["heavy"] else "other"]:
            groups[k].append(check)
    c.require(len(details) == 36, "Incomplete panel")
    summaries = {k: report(g) for k, g in groups.items()}
    return dict(
        source=control.SOURCE,
        plan=control.DESIGN,
        post_hoc=True,
        trained=False,
        program=c.digest(__file__),
        summary=summaries,
        exception=details[exception["original"]["parent"]],
    )


def verify(root):
    info, _, cases = control.inputs(root)
    errors = {}
    difference = {}
    files = {}
    for view, r in cases.items():
        path = root / "strict" / (view + ".json")
        x = c.read(path)
        files[view] = c.digest(path)
        resumed = "checkpoint" in x
        if resumed:
            folder = root / "evidence/resume"
            c.require(
                1 <= x["threads"] <= 4
                and any(c.digest(p) == x["checkpoint"] for p in folder.glob(view + "-*.chk")),
                "Missing verified initial density",
            )
        c.require(
            x["uid"] == r["uid"]
            and x["program"] == c.digest(restart.__file__ if resumed else control.__file__)
            and x["source"] == control.SOURCE
            and x["worker"] == control.SOLVER
            and x["plan"] == control.DESIGN
            and x["version"] == "2.15.1"
            and x["electron_error"] < 1e-7,
            "Invalid repeat",
        )
        baseline = root / "qm" / (r["uid"] + "_base.npz")
        c.require(c.digest(baseline) == info["labels"][r["uid"]]["file"], "Changed primary target")
        with np.load(baseline, allow_pickle=False) as old:
            difference[view] = float(np.linalg.norm(old["dipole"] - x["dipole"]) * reference.DEBYE)
        errors[view] = np.subtract(r["dipoles"], x["dipole"]) * reference.DEBYE
    test = errors["inverted"] - errors["original"]
    return dict(
        source=control.SOURCE,
        plan=control.DESIGN,
        program=c.digest(__file__),
        files=files,
        change_in_qm_D=difference,
        vector_error_D=np.linalg.norm(test, axis=1).tolist(),
        repeat=split(cases["original"]["normal"], test),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        d = verify(a.root)
        print(d)
        print(c.save(a.root / "records/repeat.json", d))
    else:
        d = analyze(a.root)
        print(d["summary"]["all"], d["exception"])
        print(c.save(a.root / "records/response.json", d))
