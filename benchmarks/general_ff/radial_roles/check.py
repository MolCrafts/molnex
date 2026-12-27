"""On real fit probes only, check the new operator and recover the locked 88 control."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from radial_roles import overlap
from split_readout import assemble, features, fit, labels, linear, pilot
from split_readout.kernel import checked

PLAN = "4b7be5a18fecb5f43b1074db089b8693406e1c119a97a7bf7da9b0e434fb9279"
WEIGHT = "4574e93090d291401d86bf0cfabc9035f9a33ddf6c24a3ac80bf18db09a6b40d"
FIT = "83bdfb87bed70e2eb4273a822f2b0c9060a3e50933e8d3ed9e4e97c3b076b3ef"
LOCK = "6e356ca41ccc7203109cc06823e2e1a9cc6b2774f252fd64e1c3bea563d9e81e"


def signature(root):
    checked(digest(root / "evidence/spec.md") == PLAN, "Changed design")
    return dict(
        plan=PLAN,
        release=WEIGHT,
        fit=FIT,
        lock=LOCK,
        source=pilot.signature(),
        operator=digest(overlap.__file__),
        check=digest(__file__),
    )


def run(root, source, calibration):
    proof = signature(root)
    d = pilot.load(source)
    old = assemble.load(source, fit.DESIGN)
    z = old["site"]
    ids, coulomb = pilot.probes(calibration, d)
    y = linear.targets(d["target"][ids], coulomb, linear.baseline(d)[ids])
    args = features.pack(d, z, ids, features.cuts(d))
    whole = overlap.design(*args).numpy()
    x = whole[: len(ids)]
    checked(np.count_nonzero(whole[len(ids) :]) == 0, "Nonzero padding")
    parity = overlap.parity(d, z, ids, x)
    exact = pilot.overfit(x, y)
    print(ids, parity, exact, flush=True)
    test = pilot.graph(overlap.design, args)
    a, _, _ = fit.load(source, WEIGHT, controls=True)
    labels_fit = labels.load(source, "fit", FIT)
    fit.validate_pose_labels(d, labels_fit, "fit")
    b, _ = linear.solve(old["x"][labels_fit["indices"]], fit.stack(d, labels_fit))
    error = float(abs(a - b).max())
    checked(error < 1.0e-7, "Not the original model")
    file = root / "records/probe.json"
    checked(not file.exists(), "Prior report")
    print(
        save(
            file,
            dict(
                signature=proof,
                indices=ids.tolist(),
                test=test,
                parity=parity,
                fit=exact,
                agreement=error,
            ),
        )
    )


def verify(root, pin):
    item = read(root / "records/probe.json", pin)
    checked(
        item["signature"] == signature(root)
        and item["test"]["graphs"] == 1
        and not item["test"]["breaks"]
        and item["fit"]["rank"] == 24
        and item["agreement"] < 1.0e-7,
        "Unverified fit",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "calibration"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
