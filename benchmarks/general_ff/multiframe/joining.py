"""Authenticate the full 24 data path and merge the graph and field sides by UID."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multiframe.direct import LATENT, MBIS, restore
from multiframe.first import TRAIN
from multiframe.latent import MODELS, roster
from nonbonded.identity import digest, read, save

PROTOCOL = "9859edd963ce8414f0b4148e5525176a543cba33dcbcfc02138bd076fe970f13"
PILOT = "1bd009aea3e368ec283ec67c07c2ba23c5881e46a8649389186040ed560a768a"
UNITS = dict(surface="kcal/(mol e)", moment="debye", xyz="Angstrom times e-to-debye", charge="e")


def join(root, work, stamp):
    rows, _ = roster(root)
    ids = [r["uid"] for r in rows]
    groups = [r["group"] for r in rows]
    meta = read(root / "cache/direct.json", stamp)
    if (
        len(stamp) != 64
        or meta["latent"] != LATENT
        or meta["mbis"] != MBIS
        or meta["input"] != TRAIN
        or meta["groups"] != groups
        or max(meta["max_quadratic_error"]) >= 1.0e-8
        or meta["units"] != UNITS
        or meta["scale"] != 1.6
        or digest(work / "evidence/training.md") != PROTOCOL
    ):
        raise ValueError("Different paired data or units")
    arrays = restore(root, "latent", LATENT, ids)
    observed = restore(root, "direct", stamp, ids)
    a = read(root / "cache/latent.json", LATENT)
    if any(
        a["status"][key]["model"] != v or a["status"][key]["max_replay"] >= 1.0e-11
        for key, v in MODELS.items()
    ):
        raise ValueError("Changed model")
    if any(k in arrays for k in observed):
        raise ValueError("Ambiguous field")
    arrays.update(observed)
    pilot = read(root / "cache/pilot-48.json", PILOT)
    if (
        len(set(pilot["rows"])) != 48
        or meta["records"] != a["records"]
        or a["groups"] != groups
        or digest(root / "cache/pilot-48.npz") != pilot["arrays"]
    ):
        raise ValueError("Changed panel")
    with np.load(root / "cache/pilot-48.npz", allow_pickle=False) as f:
        for i, j in enumerate(pilot["rows"]):
            if arrays["dev"][j] or arrays["net"][j] != f["net"][i]:
                raise ValueError("Pilot split")
            for k in ("constant", "moment", "count"):
                np.testing.assert_array_equal(arrays[k][:, j], f[k][:, i])
    dst = work / "cache/fitting.npz"
    np.savez(dst, **arrays)
    out = dict(
        protocol=PROTOCOL,
        input=TRAIN,
        source=digest(Path(__file__)),
        records=ids,
        groups=groups,
        arrays=digest(dst),
        direct=stamp,
        pilot=PILOT,
        latent=LATENT,
        mbis=MBIS,
        status=a["status"],
        units=UNITS,
        stats=a["stats"],
        points=meta["points"],
        max_quadratic_error=meta["max_quadratic_error"],
    )
    print(out["stats"], out["points"], flush=True)
    print(save(dst.with_suffix(".json"), out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("stamp")
    join(**vars(p.parse_args()))
