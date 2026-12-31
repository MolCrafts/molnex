"""Compute the predeclared, component-supervised and total-only linear readouts once."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from nonbonded.identity import digest, read, save
from split_readout import assemble, labels, linear, pilot
from split_readout import kernel as k
from split_readout.kernel import checked

DESIGN = "91fa11558e5d6ef3bc3a40b95d532c6313dd33508da6ddf45f04380b4bc72a84"
STATIC = "ed10b81f6de3f6b89ec65f966c247870a121f1c9b0652e17f8af6fb9b45dcb6c"
SHORT = "433d13835d7072e299e15f43edb2c1fc0d7dded21f03df7a5d68bd9243fc8b82"


def stack(d, y):
    idx = y["indices"]
    total = d["target"][idx]
    coulomb = y["coulomb"]
    np.testing.assert_allclose(total - coulomb, y["remainder"], atol=1e-10, rtol=0)
    return linear.targets(total, coulomb, linear.baseline(d)[idx])


def validate_pose_labels(d, y, which):
    idx = np.flatnonzero(d["dev"] == (which == "dev"))
    np.testing.assert_array_equal(idx, y["indices"])
    np.testing.assert_allclose(d["jref"][idx], y["coulomb"][:, 0], atol=2e-6, rtol=0)
    expected = labels.COUNTS[which] * 3
    checked(
        y["coulomb"].shape == y["remainder"].shape == (expected, 4)
        and np.isfinite(y["coulomb"]).all()
        and np.isfinite(y["remainder"]).all(),
        "Invalid supervision",
    )


def run(root, pin):
    start = perf_counter()
    path = root / "release"
    checked(not path.exists(), "Cannot replace existing weights")
    d = pilot.load(root)
    book = assemble.load(root, DESIGN)
    y = labels.load(root, "fit", pin)
    validate_pose_labels(d, y, "fit")
    idx = y["indices"]
    x = book["x"][idx]
    initial = linear.baseline(d)[idx]
    target = stack(d, y)
    before = perf_counter()
    w, audit = linear.solve(x, target)
    seconds = perf_counter() - before
    parts, totals, equality = linear.predict(x, w, initial)
    check = linear.null_test(x, w, initial)
    checked(w.shape == (1200, 5) and np.isfinite(w).all(), "Unexpected solution")
    priors = np.stack([y["coulomb"], y["remainder"], y["remainder"]], axis=2)

    def mae(a):
        return np.stack(
            [abs(a[:, 0]).mean(0), np.linalg.norm(a[:, 1:], axis=1).mean(0)], axis=1
        ).tolist()

    scores = dict(
        input=mae(target),
        components=mae(parts - priors),
        total=mae(totals - d["target"][idx, :, None]),
    )
    table = dict(
        parameters=w[:, :3],
        centers=book["centers"],
        transform=book["transform"],
        eigen=book["eigen"],
        counts=book["counts"],
    )
    path.mkdir()
    np.savez(path / "readout.npz", **table)
    np.save(path / "controls.npy", w[:, 3:], allow_pickle=False)
    meta = dict(
        design=DESIGN,
        signature=pilot.signature(),
        program=digest(Path(__file__)),
        labels=digest(labels.__file__),
        fit=pin,
        rows=len(idx),
        graphs=320,
        heads=list(linear.HEADS[:3]),
        parameters=3 * k.FEATURES,
        static=STATIC,
        short=SHORT,
        regularization=k.L2,
        scale=k.SCALE,
        training=scores,
        null=check,
        identity=equality,
        numeric=audit,
        solution_s=seconds,
        elapsed_s=perf_counter() - start,
        readout=digest(path / "readout.npz"),
        controls=digest(path / "controls.npy"),
        domain="internal gas16 evaluation",
        md_enabled=False,
    )
    print(scores, audit, equality, flush=True)
    print(save(path / "result.json", meta))


def load(root, pin, *, controls=False):
    path = root / "release"
    m = read(path / "result.json", pin)
    checked(
        m["signature"] == pilot.signature()
        and m["design"] == DESIGN
        and m["program"] == digest(Path(__file__))
        and m["labels"] == digest(labels.__file__)
        and m["rows"] == 7296
        and m["graphs"] == 320
        and m["parameters"] == 3 * k.FEATURES
        and m["heads"] == list(linear.HEADS[:3])
        and m["static"] == STATIC
        and m["short"] == SHORT
        and m["scale"] == k.SCALE
        and m["regularization"] == k.L2
        and m["readout"] == digest(path / "readout.npz")
        and m["identity"] < 1e-7
        and m["null"]["change"] < 1e-8,
        "Changed or unpaired component readouts",
    )
    with np.load(path / "readout.npz", allow_pickle=False) as f:
        a = dict(f)
    w = a.pop("parameters")
    checked(
        w.shape == (1200, 3)
        and np.isfinite(w).all()
        and a["transform"].shape == (256, 8)
        and a["centers"].shape == (8, 256)
        and np.isfinite(a["transform"]).all()
        and np.isfinite(a["centers"]).all(),
        "Invalid readout matrices",
    )
    if controls:
        checked(m["controls"] == digest(path / "controls.npy"), "Wrong total-only control")
        c = np.load(path / "controls.npy", allow_pickle=False)
        np.testing.assert_allclose(w[:, :1] + w[:, 1:], c, atol=1e-7, rtol=0)
        w = np.column_stack((w, c))
    return w, a, m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    run(**vars(p.parse_args()))
