"""Open the preselected confirmation ledger only after validating the prediction lock."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from medium_contacts import ledger
from medium_fit import geometry, predictions, reference
from nonbonded.identity import digest, read, save
from rank_validation import metrics

MODELS = predictions.MODELS
PRIMARY = ("p65r2", "p60r2")
CONTRASTS = (
    PRIMARY,
    ("s65r2", "s60r2"),
    ("p65r2", "control_mutual"),
    ("s65r2", "control_static"),
    ("control_mutual", "p60r2"),
    ("control_static", "s60r2"),
    ("p65r2", "s65r2"),
    ("p60r2", "s60r2"),
    *((k, b) for k in ("p65r2", "p60r2", "s65r2", "s60r2") for b in ("ff", "pol")),
    ("ff", "pol"),
)
GROUPS = (
    ("category", {"P": 48, "S": 48, "halogen": 96, "light": 192}),
    ("face", {False: 192, True: 192}),
)


def subsets(rows):
    if len(rows) != 384 or len({tuple(sorted((r["left"], r["right"]))) for r in rows}) != 384:
        raise ValueError("Incorrect or repeated molecular pairs")
    yield "all", np.arange(384), slice(None)
    for j, name in enumerate(("near", "mid", "far")):
        yield name, np.arange(384), slice(j, j + 1)
    for field, expected in GROUPS:
        for value, count in expected.items():
            ids = np.flatnonzero([r[field] == value for r in rows])
            require(len(ids) == count, "Unexpected stratum")
            yield field + "_" + str(value), ids, slice(None)


def summary(z, bias, truth):
    if z.shape != (*truth.shape, 2) or bias.shape != truth.shape:
        raise ValueError("Mismatched error dimensions")
    v = z.reshape(-1, 2)
    return dict(
        mean=v.mean(0).tolist(),
        p95=np.percentile(v, 95, axis=0).tolist(),
        maximum=v.max(0).tolist(),
        median=np.median(v, axis=0).tolist(),
        bias=float(bias.mean()),
        rmse=np.sqrt((v * v).mean(0)).tolist(),
        sign_changes=int(((bias + truth) * truth < 0).sum()),
    )


def bands(values, error):
    y = values["energy"]
    out = {}
    masks = {
        "bound": y <= 0,
        "weak": (y > 0) & (y <= 10),
        "compressed": (y > 10) & (y <= 100),
        "extreme": y > 100,
    }
    require(np.all(np.stack(list(masks.values())).sum(0) == 1), "Energy mask error")
    masks["up_to_100"] = y <= 100
    for name, mask in masks.items():
        col = {}
        if mask.any():
            for k in MODELS:
                col[k] = summary(error[k][mask], (values[k] - y)[mask], y[mask])
        out[name] = dict(frames=int(mask.sum()), pairs=int(mask.any(1).sum()), metrics=col)
    return out


def evaluate(values, rows):
    errors = metrics.errors(values, MODELS)
    table = {}
    for group, ids, sl in subsets(rows):
        scores = {}
        means = {}
        truth = values["energy"][ids, sl]
        for name, err in errors.items():
            z = err[ids, sl, :]
            means[name] = z.mean(1)
            scores[name] = dict(
                **summary(z, values[name][ids, sl] - truth, truth),
                pair_rmse=np.sqrt((z * z).mean(1)).mean(0).tolist(),
            )
        names = [(rows[i]["left"], rows[i]["right"]) for i in ids]
        tests = metrics.compare(means, names, sensitivity=group == "all", contrasts=CONTRASTS)
        table[group] = dict(
            pairs=len(ids),
            frames=truth.size,
            graphs=len(set(np.ravel(names))),
            metrics=scores,
            contrasts=tests,
            reference=[float(y) for y in (truth.min(), truth.mean(), truth.max())],
        )
    return table, bands(values, errors)


def decision(eligible, primary):
    return bool(
        eligible["mutual"]
        and all(np.all(np.asarray(primary[k]["upper"]) < 0) for k in ("pairs", "endpoints"))
    )


def approved(root, contacts, stamp):
    require(len(stamp) == 64, "Need a prediction digest")
    path = root / "evaluation/predictions.npz"
    h = read(path.with_suffix(".json"), stamp)
    before, a, byte = predictions.external(root, contacts)
    manifest, proof = predictions.training(root, h["release"])
    require(
        h["arrays"] == digest(path)
        and h["protocol"] == geometry.PROTOCOL
        and h["plan"] == predictions.APPROVAL
        and h["design"] == ledger.DESIGN
        and h["models"] == list(MODELS)
        and h["selection"] == manifest["choice"]
        and h["matrices"] == manifest["tables"]
        and h["training"] == proof["sources"]
        and h["eligible"] == proof["eligible"]
        and h["indices"] == before["indices"]
        and h["pairs"] == before["pairs"]
        and h["keys"] == before["keys"]
        and h["baseline"] == predictions.BASE
        and h["byteff"] == predictions.BYTEFF
        and h["program"] == digest(Path(predictions.__file__))
        and h["formulas"] == digest(Path(reference.__file__))
        and h["freeze"] == manifest["freeze"]
        and len(h["native"]) == 4
        and all(np.all(np.asarray(x) <= [1e-5, 1e-4]) for x in h["native"].values()),
        "Prediction lock invalid",
    )
    with np.load(path, allow_pickle=False) as f:
        values = dict(f)
    for key in ("keys", "names", "nearest", "ff", "f_ff", "pol", "f_pol", "terms"):
        np.testing.assert_array_equal(values[key], byte[key])
    for version, key in (("60A", "prior"), ("65A", "current")):
        path = root / "records" / f"confirm-{version}.npz"
        meta = read(path.with_suffix(".json"), h[key])
        require(meta["arrays"] == digest(path), "Changed native archive")
        with np.load(path, allow_pickle=False) as n:
            for model in predictions.BRANCHES[version]:
                for prefix in ("", "f_"):
                    np.testing.assert_array_equal(n[prefix + model], values[prefix + model])
    doc, roster, _ = reference.roster(root, contacts, "confirm")
    require(h["indices"] == [i for i, _ in roster], "Changed confirmation order")
    rows = [row for _, row in roster]
    list(subsets(rows))
    for k in MODELS:
        metrics.checked(values[k], (384, 3))
        metrics.checked(values["f_" + k], (384, 3, 3))
    return h, values, rows


def score(root, contacts, stamp, receipt):
    h, v, rows = approved(root, contacts, stamp)
    require(len(receipt) == 64, "Need a confirmation ledger")
    ids, v["energy"], v["force"] = ledger.load(
        contacts, "confirm", receipt, h["plan"], allow_confirm=True
    )
    require(ids == h["indices"], "Different quantum order")
    tables, regimes = evaluate(v, rows)
    primary = tables["all"]["contrasts"]["-".join(PRIMARY)]
    verdict = decision(h["eligible"], primary)
    path = root / "evaluation/results.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez(path, **v)
    result = dict(
        protocol=geometry.PROTOCOL,
        program=digest(Path(__file__)),
        test=digest(Path(metrics.__file__)),
        ledger=receipt,
        predictions=stamp,
        arrays=digest(path),
        release=h["release"],
        tables=tables,
        bands=regimes,
        primary=primary,
        development=h["eligible"],
        passed=verdict,
        bootstrap=dict(seed=metrics.SEED, count=metrics.SAMPLES),
    )
    print(primary, verdict, save(path.with_suffix(".json"), result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("receipt")
    score(**vars(p.parse_args()))
