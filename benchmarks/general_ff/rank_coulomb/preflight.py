"""Verify every atomic descriptor, partition, label, mass and calibration input."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit import launch, stage
from fixed_fit.contract import digest, files, read, require, save
from fixed_fit.parity import CHECKS
from medium_coulomb import ledger
from medium_fit import geometry as medium
from rank_coulomb import cache, geometry, kernel, training

PLAN = "02c65a88de6e70b57fa87f015c341c07e42ece61b5b0d58f0ece3f76aabd5af9"


def source_file(code, key):
    if key.startswith("molpot/"):
        return code.parents[1] / "src" / key
    return code / key


def recompute(root, cloud, large, contacts, isolated, header):
    require(
        header["approval"] == PLAN
        and header["geom"] == cache.GEOMETRY
        and header["protocol"] == geometry.SPEC
        and header["program"] == digest(Path(cache.__file__))
        and header["ledger"] == digest(Path(ledger.__file__))
        and set(header["parts"]) == set(header["refs"]) == {"fit", "dev"},
        "Unexpected input receipt",
    )
    dst = root / "cache/fitting.npz"
    require(header["arrays"] == digest(dst), "Changed fitting data")
    with np.load(dst, allow_pickle=False) as f:
        a = dict(f)
    geom = read(root / "cache/geometry.json", cache.GEOMETRY)
    path = root / "cache/geometry.npz"
    require(
        geom["arrays"] == digest(path)
        and geom["program"] == digest(Path(geometry.__file__))
        and geom["coupling"] == digest(Path(geometry.physics.__file__))
        and geom["book"]["parity"] < 1.0e-10
        and geom["book"]["graphs"] == 961
        and geom["old"]["checks"] == 109
        and geom["new"]["checks"] == 44
        and all(
            geom[part][k] < 1e-8
            for k in ("distance", "legacy", "scalar")
            for part in ("old", "new")
        ),
        "Not the initial graph and angle calculation",
    )
    with np.load(path, allow_pickle=False) as g:
        require(set(a) == set(g.files) | {"y", "mu", "mass"}, "Unexpected labels")
        for k in g.files:
            np.testing.assert_array_equal(a[k], g[k])
    old, x = geometry.pull(cloud, "fitting", geometry.CLOUD, ("mu", "y", "mass"))
    np.testing.assert_array_equal(x["mu"], a["mu"][:624])
    np.testing.assert_array_equal(x["y"], a["y"][:226882])
    np.testing.assert_allclose(2 * x["mass"], a["mass"][:226882], rtol=0.0, atol=1.0e-13)
    doc, entries = medium.inputs(large, contacts)
    require(
        header["records"] == old["records"] + [r["pair"] for _, r in entries]
        and [i for i, _ in entries] == geom["indices"],
        "Record order",
    )
    for level, part in enumerate(cache.PARTS):
        ref = ledger.extract(isolated, contacts, doc, part, header["parts"][part], PLAN)
        indices, y, dipoles, report = ref
        require(
            report == header["refs"][part]
            and list(indices) == [i for i, r in entries if r["split"] == part],
            "Mismatched reference set",
        )
        mask = (a["dev"] == bool(level)) & (a["domain"] == 2)
        np.testing.assert_array_equal(y, a["y"][mask])
        ids = geom["book"]["ids"]
        names = sorted({doc["orientations"][k]["id"] for k in dipoles})
        require(len(names) == (320, 64)[level], "Wrong number of static moments")
        for name in names:
            j = ids.index(name)
            uid = min(k for k in dipoles if doc["orientations"][k]["id"] == name)
            require(
                uid == geom["book"]["orientations"][name] and a["anchor"][j] == 1 + level,
                "Dipole orientation or use changed",
            )
            np.testing.assert_array_equal(dipoles[uid], a["mu"][j])
    mass = a["mass"]
    check = cache.balance(a)
    np.testing.assert_array_equal(mass, a["mass"])
    # Last bits of a reduction can depend on the CPU and NumPy version.
    for key, row in check.items():
        original = header["stats"][key]
        for k, v in row.items():
            np.testing.assert_allclose(v, original[k], rtol=0, atol=1.0e-12)
    metric, mu = training.baseline(a, np.flatnonzero(a["dev"] & a["valid"]))
    for j, name in enumerate(kernel.PARTS):
        np.testing.assert_allclose(
            metric[:, j, 0], check["dev_" + name]["mae"], rtol=0.0, atol=1.0e-12
        )
    return dict(
        metrics=metric.tolist(),
        moments=mu.tolist(),
        anchors=np.bincount(a["anchor"]).tolist(),
        contacts=len(a["r"]),
        frames=int(a["valid"].sum()),
        graphs=len(a["count"]),
    )


def audit(root, cloud, large, contacts, isolated, stamp):
    path = root / "evidence/task.json"
    task = read(path)
    code = Path(__file__).resolve().parents[1]
    require(
        len(stamp) == 64
        and task["inputs"] == stamp
        and task["module"] == "rank_coulomb"
        and task["name"] == kernel.NAME
        and task["protocol"] == geometry.SPEC == digest(root / "evidence/training.md")
        and task["stage"] == digest(Path(stage.__file__))
        and task["files"] == files(root / "src")
        and all(digest(source_file(code, k)) == h for k, h in task["files"].items()),
        "Unregistered code or task",
    )
    header = read(root / "cache/fitting.json", stamp)
    check = recompute(root, cloud, large, contacts, isolated, header)
    return dict(
        inputs=stamp,
        program=digest(Path(__file__)),
        protocol=geometry.SPEC,
        task=digest(path),
        reference=PLAN,
        geometry=cache.GEOMETRY,
        labels=header["parts"],
        checks=check,
    )


def cpu(root, result):
    evidence = root / "evidence/cpu-fit.json"
    record = read(evidence)
    launch.verify_tiny(record["tiny"], kernel)
    require(
        record["task"]["inputs"] == result["inputs"]
        and record["task"]["profile"] == result["task"]
        and record["environment"]["device"] == "cpu"
        and set(record["explain"]) == {"step", "predict"}
        and all(x["graphs"] == 1 and x["breaks"] == 0 for x in record["explain"].values())
        and all(0 <= record["parity"][k] < kernel.TOL for k in CHECKS)
        and [r["caps"][0] for r in record["plans"]] == list(kernel.CAPS),
        "CPU capacity, compiler or numerical failure",
    )
    return dict(**result, host=digest(evidence))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cloud", "large", "contacts", "isolated"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("--cpu", action="store_true")
    args = vars(p.parse_args())
    host = args.pop("cpu")
    entry = audit(**args)
    if host:
        entry = cpu(args["root"], entry)
        print(save(args["root"] / "evidence/readiness.json", entry))
    print(entry)
