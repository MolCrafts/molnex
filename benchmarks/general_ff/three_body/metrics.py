"""Scores on registered, fixed-geometry three-body interactions only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from three_body import samples

INPUT = "1e414301dbf17fdbcc9451eab9c97e5fbfd7c2eecbedc10746e672e773edc7a4"
EXTERNAL = "3cd2a0ca3122cf64f3aed51190415a52394c2be7d0817c7f2306b53503799991"
LOCAL = "57ebe01327bde17f8f22b22e34d1957bd540303608d60bd57550aa4e183fcae2"
NAMES = ("p", "pol", "zero", "external_field", "direct")


def aggregate(delta):
    return np.stack((abs(delta).mean(-1), np.sqrt((delta**2).mean(-1))), axis=-1)


def compare(delta, ids):
    """Cluster bootstrap, preserving the actual number of rows within each crystal."""
    keys, inverse = np.unique(ids, return_inverse=True)
    weight = (inverse[None, :] == np.arange(len(keys))[:, None]).astype(float)
    draws = np.random.default_rng(137).integers(0, len(keys), (4096, len(keys)))
    counts = weight[draws].sum(axis=1)
    counts /= counts.sum(axis=1, keepdims=True)
    sampled = np.stack((counts @ abs(delta).T, np.sqrt(counts @ (delta.T**2))), axis=-1)
    base = aggregate(delta)
    out = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ci = np.quantile(sampled[:, i] - sampled[:, j], [0.025, 0.975], axis=0).T
        out[NAMES[i] + "_minus_" + NAMES[j]] = dict(
            change=(base[i] - base[j]).tolist(),
            intervals=ci.tolist(),
            passes=bool(np.all(ci[:, 1] < 0.0)),
        )
    return out


def score(ref, ests, ids):
    delta = ests - ref[None, :]
    if not np.isfinite(delta).all() or len(ests) != len(NAMES) or len(ref) != len(ids):
        raise ValueError("Wrong panel")
    metrics = {}
    for name, y, r, (mae, rmse) in zip(NAMES, ests, delta, aggregate(delta), strict=True):
        metrics[name] = dict(
            mae=float(mae),
            rmse=float(rmse),
            mean=float(r.mean()),
            max_error=float(abs(r).max()),
            median_abs=float(np.median(abs(r))),
            signs=int(np.sum(y * ref > 0)),
            improved_on_zero=int(np.sum(abs(r) < abs(ref))),
        )
    return dict(
        n=len(ids),
        crystals=len(np.unique(ids)),
        metrics=metrics,
        comparisons=compare(delta, ids) if len(np.unique(ids)) > 1 else {},
    )


def measure(root, stamp):
    record = read(root / "validation/native.json", stamp)
    a = read(root / "validation/local.json", LOCAL)
    b = read(root / "validation/external.json", EXTERNAL)
    data = samples.load(root, INPUT)
    h = read(root / "evidence/samples.json", INPUT)
    labels = read(root / "reference/energies.json", h["energies"])
    if (
        not stamp
        or record["model"] != LOCAL
        or record["pilot"]
        or not record["passed"]
        or record["count"] != 276
        or a["input"] != INPUT
        or b["inputs"] != INPUT
        or not b["passed"]
        or b["missing"]
        or b["schema"][3] != "POLARIZATION"
        or a["fields"] != ["p", "external_field", "direct"]
    ):
        raise ValueError("Missing verification")
    for task, folder in ((a, "local"), (b, "external")):
        if task["parameters"] != digest(root / "models" / (folder + ".json")) or set(
            task["cases"]
        ) != set(samples.ORDER):
            raise ValueError("Changed table or cases")
    cutoff = 0.0
    for tag in samples.ORDER:
        for k in samples.LABELS:
            row = record["results"][tag][k]
            if digest(root / "validation/engine" / tag / (k + ".log")) != row["log"]:
                raise ValueError("Changed engine log")
            cutoff = max(cutoff, abs(row["energy"] - a["cases"][tag]["subsets"][k]["energies"][0]))
    if cutoff > 1e-5 or cutoff != record["worst"]:
        raise ValueError("AMOEBA mismatch")
    ids = []
    raw = []
    original = []
    groups = {}
    for tag, item, truth in zip(samples.ORDER, data["entries"], labels, strict=True):
        if tag != item["tag"] or tag != truth["tag"]:
            raise ValueError("Reordered sample")
        i = int(tag[:2])
        groups[i] = item["stem"][4:]
        ids.append(i)
        original.append(item["alternate_delta"] is None)
        p, field, direct = a["cases"][tag]["difference"]
        pol = b["cases"][tag]["difference"][3]
        raw.append([truth["e3"], p, pol, 0.0, field, direct])
    ids = np.array(ids)
    raw = np.asarray(raw).T
    original = np.array(original)
    if len(ids) != 69 or original.sum() != 67:
        raise ValueError("Missing geometries")

    def panel(use):
        return score(raw[0, use], raw[1:, use], ids[use])

    crystals = {groups[i]: panel(ids == i) for i in sorted(groups)}
    result = dict(
        all=panel(ids > 0),
        original=panel(original),
        crystals=crystals,
        native=stamp,
        external=EXTERNAL,
        local=LOCAL,
        references=h["energies"],
        native_max=cutoff,
        native_diff_max=max(abs(v) for v in record["diff"].values()),
        numerical=a["checks"],
        external_checks=b["criteria"],
        code=digest(Path(__file__)),
    )
    print(result["all"])
    print(result["original"]["comparisons"]["p_minus_pol"])
    print(save(root / "evaluation/three.json", result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    measure(**vars(p.parse_args()))
