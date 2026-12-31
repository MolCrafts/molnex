"""Verify all 71 → 87 derivatives before joining the two independently labelled tasks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from split_readout import pilot, source
from split_readout.kernel import checked

PROGRAM = "b73f5378275e00b047ad995436fd88d072a67174d73d0465f2fd8e558fff3d2e"
SPEC = "476fbe729d3de0675ea2e8acfded10c99b28b57f3f2537e1a4de4576bc07ba0b"
KCAL = 627.5094740631
COUNTS = {"fit": 2432, "dev": 320, "confirm": 384}
PRIOR = {
    **source.ISOLATED,
    "confirm": "03ab946a6f7b6cb06a4bc19efa852a0661cd8b805863b87be37e0211a8c8393d",
}


def verify_fields(pair, observation):
    checked(len(pair["frames"]) == len(observation["values"]) == 3, "Require three frames")
    result = []
    error = 0.0
    for j, (item, ref) in enumerate(zip(pair["frames"], observation["values"], strict=True)):
        checked(
            item["pose"] == ref["pose"] == j
            and all(item[k] == ref[k] for k in ("a", "b", "nearest", "shift")),
            "Pose mismatch",
        )
        terms = np.array(item["terms"])
        forces = np.array(item["forces"])
        checked(
            terms.shape == (4,)
            and forces.shape == (4, 3)
            and np.isfinite(terms).all()
            and np.isfinite(forces).all()
            and np.isfinite(item["force"]).all()
            and np.isfinite(item["energy"])
            and 0 <= item["residual"] < 1e-8
            and 0 <= item["reciprocity"] < 1e-6,
            "Bad Coulomb derivatives",
        )
        np.testing.assert_allclose(forces.sum(0), item["force"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            forces[3], np.add(item["projection"], item["metric"]), rtol=0, atol=1e-8
        )
        checked(abs(terms.sum() - item["energy"]) < 1e-9, "Inconsistent energy")
        error = max(
            error,
            float(abs(terms - KCAL * np.array(ref["terms"])).max()),
            abs(item["energy"] - ref["coulomb"]),
        )
        checked(error < 2e-6, "Different Coulomb definition")
        result.append([ref["coulomb"], *item["force"]])
    return np.asarray(result), error


def paired(root, previous, which, pin, rows, *, authorization=None):
    checked(which in COUNTS and len(rows) == COUNTS[which], "Wrong pairing")
    old = read(previous / "qm" / which / "index.json", PRIOR[which])
    record = read(root / "records" / (which + ".json"), pin)
    expected = dict(source=PRIOR[which], split=which, approval=pilot.VERIFIED, program=PROGRAM)
    checked(
        digest(root / "evidence/approval.json") == pilot.VERIFIED
        and digest(root / "evidence/spec.md") == SPEC
        and all(record[name] == sig for name, sig in expected.items())
        and set(record["pairs"]) == set(old["pairs"]) == {str(i) for i, _, _ in rows}
        and record.get("authorization") == authorization
        and (authorization is not None) == (which == "confirm"),
        "Wrong or unapproved fragment-force cohort",
    )
    results = []
    peak = fmax = 0.0
    for i, pair, key in rows:
        h = old["pairs"][str(i)]
        given = read(previous / "qm" / which / "pairs" / f"{i}.json", h)
        got = read(root / "qm" / which / f"{i}.json", record["pairs"][str(i)])
        checked(
            got["reference"] == h
            and got["binding"] == dict(expected, protocol=SPEC)
            and got["pair"] == given["pair"] == pair
            and got["key"] == given["key"] == key
            and got["number"] == given["number"] == i,
            "Mismatched dimer",
        )
        array, err = verify_fields(got, given)
        results.append(array)
        peak = max(peak, err)
        fmax = max(fmax, float(np.linalg.norm(array[:, 1:], axis=1).max()))
    checked(
        peak == record["max_energy_difference"] and abs(fmax - record["max_force"]) < 1e-9,
        "Mismatched validation",
    )
    return np.concatenate(results), dict(max_energy=peak, max_force=fmax)


def summary(initial, target):
    err = initial - target
    return [float(x) for x in (abs(err[:, 0]).mean(), np.linalg.norm(err[:, 1:], axis=1).mean())]


def stage(root, previous, forces, which, pin):
    checked(which in ("fit", "dev"), "Only training and development data here")
    d = pilot.load(root)
    path = root / "cache" / (which + ".npz")
    checked(not path.exists(), "Target cache exists")
    selection = d["dev"] == (which == "dev")
    idx = np.flatnonzero(selection)
    np.testing.assert_array_equal(idx, np.arange(len(idx)) + idx.min())
    ids = idx[::3] // 3
    rows = [(int(d["indices"][q]), d["pairs"][q], d["keys"][q]) for q in ids]
    y, checked_source = paired(forces, previous, which, pin, rows)
    np.testing.assert_allclose(y[:, 0], d["jref"][idx], atol=2e-6, rtol=0)
    target = d["target"][idx]
    residual = target - y
    stats = {k: summary(d[k][idx], y) for k in ("r1", "cloud")}
    for n in ("60", "65", "78"):
        stats["other_p" + n] = summary((d["m" + n] + d["induced"])[idx], residual)
        stats["other_s" + n] = summary(d["s" + n][idx], residual)
    np.savez(path, indices=idx, coulomb=y, remainder=residual)
    print(stats, flush=True)
    print(
        save(
            path.with_suffix(".json"),
            dict(
                arrays=digest(path),
                rows=len(y),
                reference=pin,
                permanent=PRIOR[which],
                parent=pilot.RAW,
                split=which,
                baseline=stats,
                verified=checked_source,
                program=digest(Path(__file__)),
            ),
        )
    )


def load(root, which, pin):
    checked(which in ("fit", "dev"), "Unknown labels")
    p = root / "cache" / (which + ".npz")
    meta = read(p.with_suffix(".json"), pin)
    checked(
        meta["program"] == digest(Path(__file__))
        and meta["arrays"] == digest(p)
        and meta["split"] == which
        and meta["parent"] == pilot.RAW
        and meta["permanent"] == PRIOR[which]
        and meta["rows"] == COUNTS[which] * 3,
        "Unverified physical supervision",
    )
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "forces"):
        p.add_argument(k, type=Path)
    p.add_argument("which", choices=("fit", "dev"))
    p.add_argument("pin")
    stage(**vars(p.parse_args()))
