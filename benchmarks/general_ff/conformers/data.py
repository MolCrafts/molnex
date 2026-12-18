"""Signed, model-independent SPICE inputs and reference-integrity checks."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from conformers import bound, pack
from nonbonded.identity import digest, read, save

DATA = "b2d2774bbb036893f67259daa4c93a3dfa06d1675804f74599c87fa23e888600"


def inputs(root):
    folder = root / "records"
    h = read(folder / "data.json", DATA)
    path = folder / "data.npz"
    if (
        h["input"] != pack.SOURCE
        or h["protocol"] != pack.SPEC
        or h["source"] != digest(Path(pack.__file__))
        or h["projection"] != digest(Path(bound.__file__))
        or h["arrays"] != digest(path)
        or digest(root / "evidence/acceptance.md") != pack.SPEC
    ):
        raise ValueError("Changed SPICE reference")
    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    rows = h["records"]
    if (
        len(rows) != len(h["quality"])
        or any(int(r["group"][:8], 16) / 2**32 < 0.8 for r in rows)
        or any(len({r[k] for r in rows}) != 5397 for k in ("uid", "key"))
        or len(a["dipoles"]) != sum(r["frames"] for r in rows)
        or len(a["dipoles"]) != 269621
        or sum(len(r["z"]) * r["frames"] for r in rows) != len(a["coords"])
    ):
        raise ValueError("Wrong molecular inventory")
    return h, a


def frame(a, r):
    j, n = r["start"], r["frames"]
    k, m = r["offset"], len(r["z"])
    return a["coords"][k : k + n * m].reshape(n, m, 3), a["dipoles"][j : j + n]


def describe(v):
    arr = np.asarray(v)
    if not np.isfinite(arr).all():
        raise ValueError("Missing field")
    return dict(
        mean=float(arr.mean()),
        p50=float(np.median(arr)),
        p95=float(np.quantile(arr, 0.95)),
        maximum=float(arr.max()),
    )


def quality(h, ids):
    rows = [h["records"][i] for i in ids]
    q = [h["quality"][i] for i in ids]
    ok = [v["mbis"] for v in q if v["mbis"]]
    names = ("error", "maximum", "charge", "sign", "monopole", "unshifted")
    mbis = {key: describe([v[key] for v in ok]) for key in names}
    stats = dict(
        entries=len(ok),
        mbis=mbis,
        molecules=len(rows),
        graphs=len({r["group"] for r in rows}),
        previous=sum(r["previous"] for r in rows),
        frames=sum(r["frames"] for r in rows),
        charges=Counter(r["net"] for r in rows),
        sources=Counter(r["subset"] for r in rows),
        min_length=min(v["bonds"][0] for v in q),
        max_length=max(v["bonds"][1] for v in q),
        bound=describe([v["bound"]["rms"] for v in q]),
        stationary=max(v["bound"]["normal"] for v in q),
        peak_charge=max(v["bound"]["maximum"] for v in q),
    )
    return stats


def run(root):
    h, _ = inputs(root)
    stats = {}
    for name, neutral in (("neutral", True), ("charged", False)):
        ids = [i for i, r in enumerate(h["records"]) if (r["net"] == 0) == neutral]
        stats[name] = quality(h, ids)
        print(name, stats[name], flush=True)
    print(
        save(
            root / "evidence/quality.json",
            dict(source=digest(Path(__file__)), data=DATA, stats=stats),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
