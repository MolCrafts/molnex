"""Commit all native and third-party held-out predictions before the first new SCF call."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from intra_scale import plan
from torsion_scan import common as c

HERE = Path(__file__).resolve().parent
OFFICIAL = ("ff", "pol")
ALL = (*plan.CANDIDATES, *OFFICIAL)


def tasklist():
    return [(k, i) for i in range(len(plan.MAP)) for k in plan.TEST if i < len(plan.angle_array(k))]


def inspect(info, k, obs):
    x = np.asarray(info["xyz"])
    e, f, t = [np.asarray(obs[u]) for u in ("energy", "force", "torque")]
    c.require(
        e.shape == (len(x),)
        and f.shape == x.shape
        and t.shape == plan.angle_array(k).shape
        and np.isfinite(e).all()
        and np.isfinite(f).all()
        and np.isfinite(t).all()
        and np.max(np.linalg.norm(f.sum(1), axis=1)) < 0.002,
        ("Incomplete", k),
    )
    np.testing.assert_allclose(t, plan.project(info, x, f), atol=1e-10, rtol=0)
    expected = None if k == "ethanol-map" else c.diff(e, t[:, 0])
    c.require(
        obs["projection"] == expected and (expected is None or expected < 0.01),
        ("Invalid torque", k),
    )
    return dict(energy=e.tolist(), torque=t.tolist())


def build(root, design, selection, native, external):
    scans = plan.test_data(root, design)
    fit = c.read(root / "records/fit.json", selection)
    native_h = c.read(root / "records/native-test.json", native)
    off = c.read(root / "records/external.json", external)
    c.require(
        fit["source"] == c.digest(HERE / "fit.py")
        and fit["design"] == design
        and fit["spec"] == plan.SPEC
        and fit["prior"] == plan.SCORES
        and 0.0 <= fit["s"] <= 1.0
        and all(
            h["selection"] == selection
            and h["design"] == design
            and h["spec"] == plan.SPEC
            and h["source"] == c.digest(HERE / (module + ".py"))
            for h, module in ((native_h, "audit"), (off, "external"))
        )
        and off["engine"] == c.digest(HERE.parent / "torsion_scan/external.py")
        and set(off["results"]) == set(plan.TEST)
        and set(native_h["records"]) == set(plan.cases(False))
        and len(tasklist()) == 356 == len(set(tasklist())),
        "Incomplete predictions",
    )
    scales = dict(base=plan.BASE, half=0.5, fit=fit["s"], P0=plan.BASE)
    records = {}
    for k in plan.TEST:
        name = k.split("-")[0]
        data = {}
        for method, s in scales.items():
            r = native_h["records"][name + "-" + method]
            c.require(r["scale"] == s, "Changed model")
            data[method] = inspect(scans[k], k, r["cases"][k])
        for method in OFFICIAL:
            data[method] = inspect(scans[k], k, off["results"][k][method]["full"])
        records[k] = data
    return dict(
        spec=plan.SPEC,
        design=design,
        selection=selection,
        source=c.digest(__file__),
        native=native,
        official=external,
        scales=scales,
        records=records,
        points=len(tasklist()),
    )


def locked(root, stamp):
    h = c.read(root / "evidence/predictions.json", stamp)
    c.require(
        h == build(root, h["design"], h["selection"], h["native"], h["official"]),
        "Prediction lock mismatch",
    )
    return h


def main(a):
    c.require(
        not any((a.root / "qm").glob("*")) and not (a.root / "evidence/pilot.json").exists(),
        "Predictions must come first",
    )
    lock = build(a.root, a.design, a.selection, a.native, a.external)
    print(c.save(a.root / "evidence/predictions.json", lock))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("design", "selection", "native", "external"):
        p.add_argument(k)
    main(p.parse_args())
