"""Pair-balanced weights and verified mixed-domain training targets for 27."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from generalization import references
from generalization.audit import POSES
from generalization.geometry import CONTACTS, MANIFEST, pull
from nonbonded.identity import digest, read, save

GEOMETRY = "d088c217c85acc2d5bf6f6e078bbf0b775533df039d0fddf56789e237600db2f"


def scale(data):
    train = ~data["dev"]
    pair = data["pair"]
    eligible = len(np.unique(pair[train]))
    scales = np.ones(len(pair), float)
    levels = []
    for is_new in (False, True):
        use = train & (data["domain"] == is_new)
        p = pair[use]
        counts = np.bincount(p)
        n = np.count_nonzero(counts)
        if is_new:
            if n != 4096 or not (counts[p] == 3).all():
                raise ValueError("Incomplete organic roster")
            ratio = np.ones(len(p))
        else:
            ratio = (0.5 + 0.5 * counts[p] * n / len(p)) * (
                1.0 + (data["y"][use] > 10.0).astype(float)
            )
        mass = ratio / (n * counts[p])
        mass /= mass.sum()
        scales[use] = mass * eligible * counts[p]
        weights = scales[use] / (counts[p] * eligible)
        if not np.isclose(weights.sum(), 1.0, rtol=0, atol=2e-13):
            raise ValueError("Invalid domain weight")
        levels.append(
            dict(
                count=len(p),
                pairs=int(n),
                min_weight=float(weights.min()),
                max_weight=float(weights.max()),
                positive_10=float(weights[data["y"][use] > 10].sum()),
            )
        )
    if len(pair[train]) != 204122 or eligible != 6100 or not (scales > 0).all():
        raise ValueError("Wrong sample count")
    return scales, levels


def join_labels(meta, data, des, geom, splits):
    pick = data["domain"]
    old = ~pick
    if (
        len(des["y"]) != old.sum()
        or len(geom["original"]) != pick.sum()
        or not np.array_equal(pick, np.arange(len(pick)) >= len(des["y"]))
    ):
        raise ValueError("Wrong domain ordering")
    y = np.full(len(pick), np.nan)
    y[old] = des["y"]
    np.testing.assert_array_equal(data["dev"][old], des["dev"])
    np.testing.assert_array_equal(data["dev"][pick], geom["dev"])
    np.testing.assert_array_equal(data["sapt"][old], des["sapt"])
    if data["sapt"][pick].any() or (data["dispersion"][pick] != 0).any():
        raise ValueError("Spurious SAPT target")
    for name, flag in (("fit", False), ("dev", True)):
        use = pick & (data["dev"] == flag)
        q = splits[name]
        np.testing.assert_array_equal(geom["original"][geom["dev"] == flag], q["original"])
        y[use] = q["total"]
    if not np.isfinite(y).all() or int(data["pair"].max()) + 1 != len(meta["records"]):
        raise ValueError("Bad targets")
    data["y"] = y
    data["scale"], domains = scale(data)
    stats = {}
    for name, mask in (("fit", ~data["dev"]), ("dev", data["dev"])):
        n = data["n"][mask]
        atoms = data["atoms"][mask]
        d = data["r"][np.repeat(mask, data["n"])]
        e = data["cp"][mask] + data["rep0"][mask] + data["disp0"][mask] - y[mask]
        stats[name] = dict(
            frames=len(n),
            pairs=len(np.unique(data["pair"][mask])),
            contacts=int(n.sum()),
            min_size=int(atoms.min()),
            max_size=int(atoms.max()),
            max_pairs=int(n.max()),
            initial_mae=[float(np.mean(abs(x))) for x in (e, e + data["pol"][mask])],
            scale_A=[float(d.min()), float(d.max())],
            target_kcal_mol=[float(y[mask].min()), float(y[mask].max())],
            sapt=int(data["sapt"][mask].sum()),
            organic=int(pick[mask].sum()),
        )
    return stats, domains


def finalise(root, base, qm):
    status = read(root / "qm/manifest.json", qm)
    pilot = read(root / "evidence/dens1.json", references.PILOT)
    if (
        len(qm) != 64
        or status["input"] != POSES
        or status["config"] != pilot["config"]
        or status["status"] != pilot["status"]
        or status["script"] != references.WORKER
        or status["isolated"] != references.ISOLATED
        or set(status["partitions"]) != {"fit", "dev", "confirm"}
    ):
        raise ValueError("Different reference calculation")
    # Only open the two approved training-side partitions.
    parts = {name: status["partitions"][name] for name in ("fit", "dev")}
    targets = {name: references.extract(root, name, h) for name, h in parts.items()}
    meta, data = pull(root / "cache", "geometry", GEOMETRY)
    prev, des = pull(base / "cache", "fitting", MANIFEST)
    item, geom = pull(root / "cache", "contacts", CONTACTS)
    if meta["records"] != prev["records"] + item["records"] or len(set(meta["records"])) != len(
        meta["records"]
    ):
        raise ValueError("Changed pairing")
    stats, domains = join_labels(meta, data, des, geom, targets)
    evidence = {}
    for name, v in targets.items():
        evidence[name] = dict(
            cycles=int(v["cycles"].max()),
            retries=int(v["retries"].sum()),
            reciprocal=float(v["reciprocity"].max()),
            electron_error=float(v["electron_error"].max()),
            energy=[float(v["total"].min()), float(v["total"].max())],
        )
    path = root / "cache/fitting.npz"
    np.savez(path, **data)
    out = dict(
        schema=3,
        model=meta["encoder"],
        previous=MANIFEST,
        inputs=GEOMETRY,
        qm=qm,
        parts=parts,
        references=evidence,
        source=[digest(Path(__file__)), digest(Path(references.__file__))],
        records=meta["records"],
        geometry=meta["info"],
        stats=stats,
        domains=domains,
        arrays=digest(path),
    )
    print(stats, domains, evidence, flush=True)
    print(save(path.with_suffix(".json"), out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("qm")
    a = p.parse_args()
    finalise(a.root, a.base, a.qm)
