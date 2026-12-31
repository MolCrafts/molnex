"""Evaluate the single fitted 1–4 coefficient on new rigid scans and the coupled ethanol map."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from intra_scale import plan, seal
from torsion_scan import common as c

CRITERIA = ("energy_mae", "torque_mae")
METRICS = (*CRITERIA, "energy_rmse", "torque_rmse", "barrier_mae")
MAP = "ethanol-map"
METHODS = (*seal.ALL, "reference")


def reference(root, scans, predictions, pilot, receipts):
    # Load the same SCF environment only when validating original calculations.
    from intra_scale import quantum as q

    header = q.fingerprint(predictions)
    trial = c.read(root / "evidence/pilot.json", pilot)
    c.require(
        trial["header"] == header
        and trial["passed"]
        and q.derivative(trial["points"]) == trial["error"] < 0.01,
        "Unconfirmed gradient",
    )
    n = len(receipts)
    tasks = seal.tasklist()
    c.require(1 <= n <= 5 and len(tasks) == len(set(tasks)) == 356, "Missing worker or geometry")
    records = {k: {} for k in scans}
    paths = set()
    for i, stamp in enumerate(receipts):
        r = c.read(root / "records" / f"worker-{n}-{i}.json", stamp)
        subset = tasks[i::n]
        c.require(
            r["count"] == n
            and r["worker"] == i
            and r["pilot"] == pilot
            and set(r["files"]) == {f"{k}-{j:02d}.json" for k, j in subset},
            "Incomplete shard",
        )
        for k, j in subset:
            path = root / "qm" / f"{k}-{j:02d}.json"
            t = c.read(path, r["files"][path.name])
            p = t["point"]
            c.require(
                t["header"] == header and t["scan"] == k and p["index"] == j and path not in paths,
                "Reordered reference",
            )
            q.check(p)
            if k == q.PILOT and j in c.AUX:
                c.require(p == trial["points"][c.AUX.index(j)], "Pilot was replaced")
            paths.add(path)
            records[k][j] = p
    c.require(paths == set((root / "qm").glob("*.json")), "Unexpected point files")
    refs = {}
    for k, info in scans.items():
        pts = [records[k][j] for j in range(len(plan.angle_array(k)))]
        x = np.asarray(info["xyz"])
        f = np.array([v["force"] for v in pts])
        t = np.array([v["torque"] for v in pts])
        c.require(f.shape == x.shape and t.shape == plan.angle_array(k).shape, "Reference shape")
        np.testing.assert_allclose(
            np.linalg.norm(f.sum(1), axis=1), [v["net"] for v in pts], atol=1.0e-11, rtol=0
        )
        np.testing.assert_allclose(plan.project(info, x, f), t, atol=1.0e-10, rtol=0)
        e = [v["energy_kcal_mol"] for v in pts]
        refs[k] = dict(energy=e, torque=t.tolist())
    rows = [records[k][j] for k, j in tasks]
    audit = {key: max(p[key] for p in rows) for key in ("net", "cycles", "electron_error", "wall")}
    audit.update(points=len(rows), total_s=sum(p["wall"] for p in rows), header=header)
    return refs, audit


def centered(k, obs):
    x = np.asarray(obs["energy"], float)
    t = np.asarray(obs["torque"], float)
    c.require(
        t.shape == plan.angle_array(k).shape
        and x.shape == (len(t),)
        and np.isfinite(x).all()
        and np.isfinite(t).all(),
        "Partial or nonfinite scan",
    )
    fd = None if k == MAP else c.diff(x, t[:, 0])
    c.require(fd is None or fd < 0.01, ("Wrong sign, units or grid response", k, fd))
    n = plan.nprimary(k)
    # Remove one constant for the entire surface. Exclude derivative probes before centering.
    e = x[:n] - x[:n].mean()
    return dict(energy=e.tolist(), torque=t[:n].tolist(), projection=fd)


def compare(row, ref):
    e = np.asarray(row["energy"])
    r = np.asarray(ref["energy"])
    dt = np.asarray(row["torque"]) - ref["torque"]
    delta = e - r
    gap = float(np.ptp(e) - np.ptp(r))
    return dict(
        energy_mae=float(abs(delta).mean()),
        energy_rmse=float(np.sqrt(np.mean(delta**2))),
        torque_mae=float(abs(dt).mean()),
        torque_rmse=float(np.sqrt(np.mean(dt**2))),
        by_axis=abs(dt).mean(0).tolist(),
        barrier=float(np.ptp(e)),
        barrier_delta=gap,
        barrier_mae=abs(gap),
    )


def average(rows):
    c.require(len(rows) > 0, "Empty group")
    return {m: {q: float(np.mean([r[m][q] for r in rows])) for q in METRICS} for m in seal.ALL}


def decide(new, by_molecule):
    c.require(set(by_molecule) == set(plan.NEW), "Missing new molecule")
    lower = {q: new["fit"][q] < new["base"][q] for q in CRITERIA}
    failures = {
        name: [q for q in CRITERIA if m["fit"][q] > 1.10 * m["base"][q]]
        for name, m in by_molecule.items()
    }
    return dict(
        improved=lower,
        over_limit=failures,
        passed=all(lower.values()) and not any(failures.values()),
    )


def evaluate(predicted, reference):
    c.require(set(predicted) == set(reference) == set(plan.TEST), "Incomplete systems")
    surfaces = {}
    measurements = {}
    for k in plan.TEST:
        c.require(set(predicted[k]) == set(seal.ALL), "Incomplete models")
        series = {m: centered(k, v) for m, v in dict(predicted[k], reference=reference[k]).items()}
        surfaces[k] = series
        measurements[k] = {m: compare(series[m], series["reference"]) for m in METHODS}
    profiles = {k: measurements[k] for k in plan.AXES}
    mol = {
        name: average([v for k, v in profiles.items() if k.split("-")[0] == name])
        for name in plan.NAMES
    }
    novel = {k: mol[k] for k in plan.NEW}
    groups = dict(
        new=average(list(novel.values())),
        same_graph=average([v for k, v in mol.items() if k not in plan.NEW]),
        all_graphs=average(list(mol.values())),
        all_axes=average(list(profiles.values())),
        ethanol=mol["ethanol"],
        surface=average([measurements[MAP]]),
    )
    fd = {m: max(v[m]["projection"] for k, v in surfaces.items() if k != MAP) for m in METHODS}
    return dict(
        groups=groups,
        molecules=mol,
        checks=fd,
        decision=decide(groups["new"], novel),
        profiles=measurements,
        curves=surfaces,
    )


def run(root, predictions, pilot, workers):
    locked = seal.locked(root, predictions)
    scans = plan.test_data(root, locked["design"])
    refs, stats = reference(root, scans, predictions, pilot, workers)
    data = evaluate(locked["records"], refs)
    print(data["decision"], data["groups"]["new"], data["checks"])
    payload = dict(
        spec=plan.SPEC,
        source=c.digest(__file__),
        predictions=predictions,
        pilot=pilot,
        workers=workers,
        scales=locked["scales"],
        design=locked["design"],
        selection=locked["selection"],
        quantum=stats,
        **data,
    )
    print(c.save(root / "records/scores.json", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("predictions")
    p.add_argument("pilot")
    p.add_argument("workers", nargs="+")
    run(**vars(p.parse_args()))
