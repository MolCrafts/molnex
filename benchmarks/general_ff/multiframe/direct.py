"""Build paired electrostatics targets from two signed training-only PBE0 ledgers."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from multiframe.first import TRAIN
from multiframe.latent import MODELS, roster
from multiframe.moments import compress, concatenate, operators, panel
from nonbonded.identity import digest, read, save

LATENT = "e36314f08a74620ada4b52bdd3fcfd64cb3a3e1cf4390d166d135993073e8774"
MBIS = "114187e2a2c9455c015b23aebbba43fc8bd8c2f8027ee981d870a451a151007b"
NAMES = ("independent", "alternate")


def restore(root, key, stamp, records):
    p = root / "cache" / (key + ".json")
    meta = read(p, stamp)
    if (
        meta["input"] != TRAIN
        or meta["records"] != records
        or digest(p.with_suffix(".npz")) != meta["arrays"]
    ):
        raise ValueError("Stale or different training set")
    with np.load(p.with_suffix(".npz"), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def ledger(root, name, stamp, expected):
    desc = read(root / "panels.json", TRAIN)
    file = "first-references.json" if name == "independent" else "references.json"
    info = read(root / "cpu" / file, stamp)
    if (
        any(desc[k] != info[k] for k in desc)
        or desc["purpose"] != "train"
        or set(info["references"]) != {name}
        or info["stats"][name]["frames"] != len(expected)
        or set(info["references"][name]) != set(expected)
    ):
        raise ValueError("Unverified panel")
    return info


def frame(root, row, name, book, surfaces, probes):
    uid = row["uid"]
    path = root / name / (uid + "_base.npz")
    item = book["references"][name][uid]
    if item["net"] != row["net"] or item["sha256"] != digest(path):
        raise ValueError("Target changed")
    with np.load(path, allow_pickle=False) as ref:
        if (
            str(ref["panel_hash"]) != book["panels"][name]
            or str(ref["calculator"]) != book["calculator"]
            or abs(float(ref["electrons"]) - (sum(row["z"]) - row["net"])) > 1e-6
        ):
            raise ValueError("Reference changed")
        p = surfaces[uid + "_base_1.6"]
        op = operators(row, p)
        return compress(op, ref["1.6"], ref["dipole"], probes)


def stage(root, primary, alternate):
    rows, pair = roster(root)
    ids = [r["uid"] for r in rows]
    stamps = dict(zip(NAMES, (primary, alternate), strict=True))
    books = {k: ledger(root, k, s, ids) for k, s in stamps.items()}
    h = restore(root, "latent", LATENT, ids)
    mbis = restore(root, "mbis", MBIS, ids)
    offset = np.r_[0, np.cumsum(h["n"])]
    probes = {k: h[k + "_original"] for k in MODELS}
    errors = [0.0, 0.0]
    blocks = {k: [] for k in NAMES}
    with ExitStack() as stack:
        surfaces = {k: panel(root, k, stack) for k in NAMES}
        for i, r in enumerate(rows):
            uid = r["uid"]
            rng = slice(offset[i], offset[i + 1])
            if r["net"] != h["net"][i] or r["split"] != ("dev" if h["dev"][i] else "fit"):
                raise ValueError("Changed charge band")
            q = [v[rng] for v in probes.values()] + [
                h["formal"][rng],
                np.asarray(r["reference"]["q"]),
            ]
            for j, key in enumerate(NAMES):
                row = r if j == 0 else pair[uid]
                rec, delta = frame(root, row, key, books[key], surfaces[key], q)
                blocks[key].append(rec)
                errors[j] = max(errors[j], delta)
            if (i + 1) % 256 == 0:
                print(i + 1, errors, flush=True)
    a, b = [concatenate(blocks[k]) for k in NAMES]
    for k in ("gram", "xyz", "count"):
        np.testing.assert_array_equal(a[k], mbis[k])
    arrays = {k: np.stack((a[k], b[k])) for k in a}
    arrays.update(
        mbis_constant=mbis["constant"], mbis_moment=mbis["moment"], mbis_linear=mbis["linear"]
    )
    frames = len(rows)
    n = offset[-1]
    if (
        arrays["gram"].shape != (2, np.sum(h["n"] ** 2))
        or arrays["moment"].shape != (2, frames, 3)
        or arrays["xyz"].shape != (2, n, 3)
        or arrays["linear"].shape != (2, n)
        or arrays["constant"].shape != (2, frames)
        or arrays["count"].shape != (2, frames)
        or np.any(arrays["count"] <= 0)
    ):
        raise ValueError("Wrong paired frame shapes")
    dst = root / "cache/direct.npz"
    np.savez(dst, **arrays)
    report = dict(
        input=TRAIN,
        code=digest(Path(__file__)),
        source=stamps,
        latent=LATENT,
        mbis=MBIS,
        records=ids,
        groups=[r["group"] for r in rows],
        arrays=digest(dst),
        points=arrays["count"].sum(1).tolist(),
        max_quadratic_error=errors,
        scale=1.6,
        units=dict(
            surface="kcal/(mol e)", moment="debye", xyz="Angstrom times e-to-debye", charge="e"
        ),
    )
    print(report["points"], report["max_quadratic_error"], save(dst.with_suffix(".json"), report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("primary")
    ap.add_argument("alternate")
    stage(**vars(ap.parse_args()))
