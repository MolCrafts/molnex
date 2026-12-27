"""Lock all 88 readouts, predictions and analysis code before computing the last J forces."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from split_readout import assemble, fit, labels, metrics, pilot, revisit
from split_readout.kernel import checked

REVISIT = "bdcf0399b0f460ae8704e4f77c42e928565a82dc4a3cb4b1e8e74d7ca5877d24"
CHECKS = "baf5d93608abaa1a8ab05ee13d19b4c17d64efc1dae9b94e6e34d649f79270d9"
DEV = "f6aae7b311c2ca8565b3fee8995ef40e09367b78e1beb6efed1f4242f6937af4"
HOLDOUT = "91e6c73757d2d3138f22095982d2d93d7b3f1213260d73319d82accf48594f75"


def signature():
    return dict(
        pilot=pilot.signature(),
        design=fit.DESIGN,
        revisit=REVISIT,
        native=CHECKS,
        dev=DEV,
        previous=HOLDOUT,
        source={
            s: digest(Path(__file__).with_name(s + ".py"))
            for s in ("assemble", "metrics", "labels", "fit", "revisit", "predict", "score")
        },
    )


def read_data(root, split):
    if split == "dev":
        d = pilot.load(root)
        design = assemble.load(root, fit.DESIGN)
        idx = np.flatnonzero(d["dev"])
        p = idx[::3] // 3
        inputs = {
            k: d[k][idx]
            for k in ("cloud", "r1", "induced", "m60", "s60", "m65", "s65", "m78", "s78")
        }
        return (
            inputs,
            design["x"][idx],
            {k: d[k][p] for k in ("keys", "names", "pairs", "indices", "category", "face")},
        )
    checked(split == "confirm", "Expected a validation split")
    d = revisit.load(root, REVISIT)
    return d, d["x"], {k: d[k] for k in ("keys", "names", "pairs", "indices", "category", "face")}


def seal(root, forces, probe, pin):
    checked(
        not (forces / "records/confirm.json").exists() and not (forces / "qm/confirm").exists(),
        "Must lock predictions before extending the force ledger",
    )
    w, transform, release = fit.load(root, pin, controls=True)
    report = read(probe / "report.json", CHECKS)
    checked(
        report["passed"]
        and len(report["controls"]) == 6
        and report["graphs"] > 0
        and report["source"]["code"] == digest(Path(__file__).with_name("curves.py")),
        "Missing sealed six-case native proof",
    )
    for case, item in report["controls"].items():
        checked(
            digest(probe / case / "result.json") == item["record"] and max(item["maximum"]) < 1e-5,
            "Unverified native pilot",
        )
    design = assemble.load(root, fit.DESIGN)
    for key, v in transform.items():
        np.testing.assert_array_equal(v, design[key])
    out = root / "eval"
    path = out / "lock.json"
    checked(
        not path.exists()
        and not (out / "dev-predictions.npz").exists()
        and not (out / "confirm-predictions.npz").exists(),
        "Cannot overwrite predictions",
    )
    entries = {}
    for split in ("dev", "confirm"):
        d, x, ids = read_data(root, split)
        predictions, identity = metrics.predictions(d, x, w)
        checked(
            len(x) == 3 * labels.COUNTS[split]
            and len(set(ids["keys"])) == len(ids["keys"]) == labels.COUNTS[split],
            "Mismatched validation rows",
        )
        f = out / (split + "-predictions.npz")
        np.savez(f, **ids, **predictions)
        entries[split] = dict(
            arrays=digest(f),
            frames=len(x),
            models=sorted(predictions),
            identity=identity,
            pairs=ids["pairs"].tolist(),
            keys=ids["keys"].tolist(),
            indices=ids["indices"].tolist(),
        )
    print(
        save(
            path,
            dict(
                analysis=signature(),
                fit=release["fit"],
                weights=pin,
                observations=entries,
                protocols={"87": labels.SPEC, "88": pilot.source.PLAN},
                purpose="retrospective",
                targets=False,
            ),
        )
    )


def sealed(root, pin, split):
    checked(split in ("dev", "confirm"), "Unrecognized validation set")
    lock = read(root / "eval/lock.json", pin)
    f = root / "eval" / (split + "-predictions.npz")
    record = lock["observations"][split]
    checked(
        lock["analysis"] == signature()
        and lock["purpose"] == "retrospective"
        and not lock["targets"]
        and record["arrays"] == digest(f)
        and record["identity"] < 1e-7,
        "Changed prediction or analysis",
    )
    with np.load(f, allow_pickle=False) as raw:
        values = dict(raw)
    ids = {k: values.pop(k) for k in ("keys", "indices", "names", "pairs", "category", "face")}
    checked(
        sorted(values) == record["models"]
        and all(ids[k].tolist() == record[k] for k in ("keys", "indices", "pairs")),
        "Wrong predictor layout",
    )
    return values, ids, lock


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "forces", "probe"):
        p.add_argument(key, type=Path)
    p.add_argument("pin")
    seal(**vars(p.parse_args()))
