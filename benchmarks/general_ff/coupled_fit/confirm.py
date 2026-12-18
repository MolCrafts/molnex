"""Paired gas comparisons on the same 64 references as 65A. No independent replication."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from coupled_fit import fields, predictions
from fixed_fit.contract import digest, read, require, save
from medium_contacts import ledger
from medium_fit import confirm as prior
from medium_fit.predictions import APPROVAL
from rank_validation import metrics

MODELS = predictions.MODELS
PRIMARY = ("p78r2", "p65r2")
CONTRASTS = (
    PRIMARY,
    ("s78r2", "s65r2"),
    ("p78r2", "s78r2"),
    *(
        (k, other)
        for k, m in predictions.BRANCHES.items()
        for other in (k[0] + "60r2", "shift60_" + m, "shift65_" + m, "control78_" + m, "ff", "pol")
    ),
    ("shift65_mutual", "p65r2"),
    ("shift65_static", "s65r2"),
)


def approved(root, large, contacts, pin):
    p = root / "evaluation/predictions.npz"
    h = read(p.with_suffix(".json"), pin)
    old, v, rows, manifest, result = predictions.verified(
        root, large, contacts, h["release"], h["prior"]
    )
    require(
        len(pin) == 64
        and h["protocol"] == fields.SPEC
        and h["program"] == digest(Path(predictions.__file__))
        and h["arrays"] == digest(p)
        and tuple(h["models"]) == MODELS
        and h["graph"]["radial"] == h["release"]
        and h["graph"]["static"] == manifest["origin"]["static"]
        and 0 <= h["parity"] < 1e-7
        and all(old[k] == h[k] for k in ("indices", "pairs", "keys"))
        and h["common"] == result["common"]
        and h["eligible"] == result["eligible"],
        "Wrong prediction lock",
    )
    _, native = predictions.engine(root, h["native"], h["graph"], old)
    with np.load(p, allow_pickle=False) as f:
        data = dict(f)
    require("energy" not in data and "force" not in data, "Labels in sealed predictions")
    for k, arr in v.items():
        np.testing.assert_array_equal(data[k], arr)
    for model in MODELS:
        for pre, shape in (("", (384, 3)), ("f_", (384, 3, 3))):
            val = data[pre + model]
            metrics.checked(val, shape)
            if model in predictions.BRANCHES:
                np.testing.assert_array_equal(
                    native[pre + predictions.BRANCHES[model]].reshape(shape), val
                )
    return h, data, rows


def evaluate(values, rows):
    errors = metrics.errors(values, MODELS)
    out = {}
    for group, ids, sl in prior.subsets(rows):
        truth = values["energy"][ids, sl]
        scores = {}
        means = {}
        for k, err in errors.items():
            z = err[ids, sl, :]
            means[k] = z.mean(1)
            scores[k] = dict(
                **prior.summary(z, values[k][ids, sl] - truth, truth),
                pair_rmse=np.sqrt((z * z).mean(1)).mean(0).tolist(),
            )
        names = [(rows[i]["left"], rows[i]["right"]) for i in ids]
        tests = metrics.compare(means, names, sensitivity=group == "all", contrasts=CONTRASTS)
        out[group] = dict(
            pairs=len(ids),
            frames=truth.size,
            graphs=len(set(np.ravel(names))),
            metrics=scores,
            contrasts=tests,
        )
    return out


def score(root, large, contacts, pin, receipt):
    h, v, rows = approved(root, large, contacts, pin)
    require(len(receipt) == 64, "Missing quantum ledger")
    index, v["energy"], v["force"] = ledger.load(
        contacts, "confirm", receipt, APPROVAL, allow_confirm=True
    )
    require(index == h["indices"], "Unmatched labels")
    result = evaluate(v, rows)
    primary = result["all"]["contrasts"]["-".join(PRIMARY)]
    accept = prior.decision(h["eligible"], primary)
    dst = root / "evaluation/results.npz"
    require(not dst.exists(), "Already reported")
    np.savez(dst, **v)
    report = dict(
        program=digest(Path(__file__)),
        protocol=fields.SPEC,
        lock=pin,
        receipt=receipt,
        primary=primary,
        common=h["common"],
        eligible=h["eligible"],
        recommend=accept,
        groups=result,
        shared_with=h["prior"],
        arrays=digest(dst),
    )
    print(primary, accept, save(dst.with_suffix(".json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "large", "contacts"):
        p.add_argument(name, type=Path)
    p.add_argument("pin")
    p.add_argument("receipt")
    score(**vars(p.parse_args()))
