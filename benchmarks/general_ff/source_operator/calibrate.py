"""Translation differences, lab symmetry, and independent MolPot energy and atom derivatives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from medium_contacts import panel
from molecular_anchor import graph
from molecular_anchor.calibrate import maxdiff
from source_operator import kernel

SPEC = "b851e36fcc4b9322433a804ba09d50dc4d17c62732c8c6841b06535c4950d7a0"


def signature():
    import inspect

    return dict(
        program=c.digest(__file__),
        spec=SPEC,
        parent=graph.PARENT,
        operator=c.digest(kernel.__file__),
        reader=c.digest(kernel.coupling.__file__),
        molpot=c.digest(inspect.getfile(kernel.coupling.SlaterMultipole)),
        native=c.digest(kernel.reference.__file__),
        terms=c.digest(kernel.terms.__file__),
    )


def probe(a, b, x, rng):
    n = len(a["z"])
    checked, g, f = kernel.evaluate(a, b, x)
    direct, truth = kernel.oracle(a, b, x)
    err = dict(molpot=maxdiff(checked["C"], direct), force=maxdiff(f, truth))
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    y = np.concatenate((x[:, n:], x[:, :n]), axis=1) @ rot + [1.0, -1.0, 2.3]
    other, rev, revc = kernel.evaluate(b, a, y)
    err["permutation"] = max(
        maxdiff(other[k], np.column_stack((v[:, 0], -v[:, 1:] @ rot))) for k, v in checked.items()
    )
    err["atomic"] = max(
        maxdiff(alt, np.concatenate((old[:, n:], old[:, :n]), axis=1) @ rot)
        for alt, old in ((rev, g), (revc, f))
    )
    err["torque"] = max(float(abs(np.cross(x, u).sum(1)).max()) for u in (g, f))
    shift = np.zeros((1, x.shape[1], 3))
    shift[:, :n] = -0.5
    shift[:, n:] = 0.5
    step = 2e-5
    estimate = []
    for unit in np.eye(3):

        def at(dx):
            return kernel.molpot(a, b, torch.tensor(x + unit * shift * dx)).numpy()

        estimate.append((at(-step) - at(step)) / (2 * step))
    err["fd"] = maxdiff(checked["C"][:, 1:], np.column_stack(estimate))
    print(err, flush=True)
    require(
        max(err.values()) < 2e-6 and max(err["molpot"], err["force"]) < 1e-7,
        "Inconsistent coupling or derivatives",
    )
    return err


def run(root, contacts, prior):
    require(c.digest(root / "evidence/spec.md") == SPEC, "Missing design")
    doc, base = graph.frozen(contacts, prior)
    rng = np.random.default_rng(111)
    tests = {}
    for i, r in panel.selected(doc, "fit", 64):
        if any(r[k] not in base for k in ("left", "right")):
            continue
        a, b = (base[r[k]]["parent"] for k in ("left", "right"))
        tests[str(i)] = probe(a, b, panel.cartesian(doc, r, True), rng)
        if len(tests) == 6:
            break
    require(len(tests) == 6, "Incomplete checks")
    print(c.save(root / "records/calibration.json", dict(signature=signature(), probes=tests)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "prior"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
