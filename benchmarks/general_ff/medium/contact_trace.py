"""Audit the origin and concentration of interaction errors, keeping every geometry."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from medium.validate_reference import checked, digest, read
from train import save_json

PAIRS = {"476": ["CCO", "CCO"], "508": ["CCO", "CCxdOXyOmY"], "562": ["CCO", "COC"]}
MODES = {"effective": "b8m", "point": "b8m_direct", "cloud": "b8m_cloud"}


def derive(block, data):
    total, elec = data["reference"][:, 2, :2].T
    lj = data["lj"]
    np.testing.assert_allclose(data["reference"][:, 2, 1:].sum(1), total, rtol=0, atol=1e-10)
    fields = [data["index"], data["minimum"], total, elec, lj]
    for k in MODES:
        values = data[k + "_elec"]
        np.testing.assert_allclose(data[k], values + lj, rtol=0, atol=1e-10)
        fields.append(values)
    aligned = np.column_stack(fields)
    if (
        not np.isfinite(aligned).all()
        or len(np.unique(data["index"])) != len(lj)
        or (data["minimum"] <= 0).any()
    ):
        raise ValueError("Invalid paired energetics")
    return [[block, int(index), *rest] for index, *rest in aligned.tolist()]


def concentration(rows, name):
    errors = np.abs(np.array([r[5] + r[6 + list(MODES).index(name)] - r[3] for r in rows]))
    order = np.argsort(-errors)
    denom = errors.sum()
    if denom <= 0 or not np.isfinite(denom):
        raise ValueError("No finite error mass")
    return dict(
        mae=float(errors.mean()),
        median=float(np.median(errors)),
        worst=rows[order[0]][:2],
        maximum=float(errors.max()),
        top_one=float(errors[order[0]] / denom),
        top_five=float(errors[order[:5]].sum() / denom),
    )


def run(root):
    folder = root / "matched/analysis"
    report = read(folder / "report.json")
    rows = []
    for block, labels in PAIRS.items():
        meta = report["blocks"][block]
        if labels != meta["labels"]:
            raise ValueError("Unexpected molecule pair")
        with np.load(checked(folder / (block + ".npz"), meta["hash"])) as data:
            part = derive(block, data)
        if len(part) != meta["frames"]:
            raise ValueError("Frame mismatch")
        rows.extend(part)
    if len(rows) != 440:
        raise ValueError("Incomplete geometry trace")
    stats = {k: concentration(rows, k) for k in MODES}
    for k, v in stats.items():
        previous = report["groups"]["all"]["models"][MODES[k]]
        for m in ("mae", "median", "maximum"):
            np.testing.assert_allclose(v[m], previous[m], rtol=0, atol=1e-10)
    output = dict(
        source=digest(folder / "report.json"),
        statistics=stats,
        fields=[
            "pair",
            "source_index",
            "minimum_A",
            "reference_total",
            "reference_electrostatics",
            "inherited_lj",
            "b8m_electrostatics",
            "b8m_direct_electrostatics",
            "b8m_cloud_electrostatics",
        ],
        records=rows,
    )
    save_json(output, folder / "trace.json")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
