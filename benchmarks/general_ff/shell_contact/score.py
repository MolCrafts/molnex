"""Pair-weighted development comparisons. No predictor, MD engine or confirmation data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import digest, read, require, save
from rank_validation import metrics
from shell_contact import coupling, measure

COMPARE = (
    ("quad_cloud", "quad"),
    ("quad_mu", "quad"),
    ("quad_theta", "quad"),
    ("dipole_cloud", "dipole"),
    ("quad_continuous", "quad_cloud"),
    ("quad_full", "quad_continuous"),
    ("mono_continuous", "mono"),
    ("mono_full", "mono_continuous"),
    ("quad_full", "quad"),
    ("quad", "mono"),
    ("quad_cloud", "mono"),
    ("quad_full", "mono_full"),
)


def stats(error, pair):
    require(
        error.ndim == 2 and len(error) == len(pair) > 0 and np.isfinite(error).all(),
        "Invalid domain",
    )
    _, ix, counts = np.unique(pair, return_inverse=True, return_counts=True)
    order = ix.reshape(-1)

    def average(x):
        return np.bincount(order, x) / counts

    eps = {}
    for k, v in zip(coupling.METHODS, error.T, strict=True):
        eps[k] = dict(
            mae=float(average(abs(v)).mean()),
            bias=float(average(v).mean()),
            rmse=float(np.sqrt(average(v * v).mean())),
            maximum=float(abs(v).max()),
        )
    delta = np.column_stack(
        [
            average(
                abs(error[:, coupling.METHODS.index(x)]) - abs(error[:, coupling.METHODS.index(y)])
            )
            for x, y in COMPARE
        ]
    )
    ci = metrics.resample(delta, np.arange(len(counts)), sensitivity=False)["pairs"]
    contrasts = {}
    for j, keys in enumerate(COMPARE):
        contrasts["-".join(keys)] = dict(
            delta=float(delta[:, j].mean()),
            ci=ci[:, j].tolist(),
            better=float(np.mean(delta[:, j] < 0.0)),
        )
    return dict(pairs=len(counts), frames=len(order), scores=eps, contrasts=contrasts)


def evaluate(root, name, stamp):
    file = root / "records" / (name + ".npz")
    header = read(file.with_suffix(".json"), stamp)
    require(
        len(stamp) == 64
        and header["spec"] == measure.SPEC == digest(root / "evidence/spec.md")
        and header["source"] == digest(Path(measure.__file__))
        and header["arrays"] == digest(file)
        and header["program"] == digest(Path(coupling.__file__))
        and max(header["errors"].values()) < 1.0e-7
        and all(
            c["translation"] < 1.0e-5 and max(c["rotation"], c["exchange"]) < 1.0e-8
            for c in header["checks"]
        )
        and tuple(header["methods"]) == coupling.METHODS
        and header["dev"] == measure.DEV,
        "Mismatched static diagnosis",
    )
    with np.load(file, allow_pickle=False) as z:
        error = z["prediction"] - z["reference"][:, None]
        pair = z["pairs"]
        tag = z["group"]
    keys, counts = np.unique(pair, return_counts=True)
    require(
        (len(keys), len(error)) == measure.COUNTS[name] and len(keys) == len(tag), "Different panel"
    )
    out = {"all": stats(error, pair)}
    if name != "des":
        require(np.all(counts == 3) and np.array_equal(pair, np.repeat(keys, 3)), "Invalid triples")
        for j, layer in enumerate(("near", "middle", "far")):
            out[layer] = stats(error[j::3], keys)
    if name == "medium":
        for group, n in (("P", 40), ("S", 40), ("halogen", 80), ("light", 160)):
            mask = np.repeat(tag == group, 3)
            require(mask.sum() == n * 3, "Incorrect medium mix")
            out[group] = stats(error[mask], pair[mask])
    return out


def run(root, codes):
    parts = dict(zip(measure.NAMES, codes, strict=True))
    panels = {k: evaluate(root, k, v) for k, v in parts.items()}
    report = dict(
        protocol=measure.SPEC,
        source=digest(Path(__file__)),
        receipt=parts,
        panels=panels,
        comparisons=COMPARE,
        methods=coupling.METHODS,
        primary=COMPARE[0],
        scope="development only",
    )
    for key, groups in panels.items():
        print(key, "total", groups["all"]["contrasts"]["quad_cloud-quad"])
    print(save(root / "records/summary.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("codes", nargs=3)
    run(**vars(p.parse_args()))
