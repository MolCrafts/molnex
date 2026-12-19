"""Read matched total and permanent energies/forces only after predictions are sealed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from split_readout import fit, labels, metrics, pilot, predict
from split_readout.kernel import checked


def targets(root, previous, forces, joint, which, ids, pin, new):
    if which == "dev":
        checked(new is None, "Do not mix the two label sets")
        d = pilot.load(root)
        y = labels.load(root, "dev", predict.DEV)
        fit.validate_pose_labels(d, y, "dev")
        idx = y["indices"]
        for key in ids:
            np.testing.assert_array_equal(ids[key], d[key][idx[::3] // 3])
        return d["target"][idx], y["coulomb"], predict.DEV
    checked(which == "confirm" and new is not None, "Missing retrospective supervision")
    rows = list(
        zip(ids["indices"].tolist(), ids["pairs"].tolist(), ids["keys"].tolist(), strict=True)
    )
    coulomb, _ = labels.paired(forces, previous, "confirm", new, rows, authorization=pin)
    existing = read(joint / "evaluation/results.json", predict.HOLDOUT)
    path = joint / "evaluation/results.npz"
    checked(digest(path) == existing["arrays"], "Different pre-existing reference")
    with np.load(path, allow_pickle=False) as raw:
        for k in ("keys", "names"):
            np.testing.assert_array_equal(raw[k], ids[k])
        total = np.column_stack((raw["energy"].reshape(-1), raw["force"].reshape(-1, 3)))
    return total, coulomb, new


def run(root, previous, forces, joint, which, pin, new):
    dest = root / "eval" / (which + ".json")
    checked(not dest.exists(), "Scores already sealed")
    pred, ids, meta = predict.sealed(root, pin, which)
    w, _, _ = fit.load(root, meta["weights"], controls=True)
    before, x, identity = predict.read_data(root, which)
    for key in ids:
        np.testing.assert_array_equal(identity[key], ids[key])
    compare, _ = metrics.predictions(before, x, w)
    for name, arr in pred.items():
        np.testing.assert_allclose(compare[name], arr, rtol=0, atol=1e-10)
    total, j, token = targets(root, previous, forces, joint, which, ids, pin, new)
    result = metrics.describe(pred, total, j, ids["names"], ids["category"], ids["face"])
    print("component check", result["component_check"])
    for name, item in result["groups"]["all"]["metrics"].items():
        print(name, *item["mae"])
    print(save(dest, dict(split=which, lock=pin, weights=meta["weights"], labels=token, **result)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "forces", "joint"):
        p.add_argument(k, type=Path)
    p.add_argument("which", choices=("dev", "confirm"))
    p.add_argument("pin")
    p.add_argument("--new")
    run(**vars(p.parse_args()))
