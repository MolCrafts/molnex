"""Report the frozen electrostatic tables on the same masks and weights as study 68."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from rank_coulomb import selection
from rank_transfer import panel, score
from rank_transfer.replay import verify
from static_transfer import replay


def masks(d, m):
    matched = m["primary"] & np.isfinite(d["ff"]) & np.isfinite(d["pol"])
    return {k: v & d["es_valid"] for k, v in dict(m, common=matched).items() if k != "mono"}


def contrasts():
    pairs = []
    for rank, base in enumerate(replay.BASE):
        old, joint = selection.branch(rank, "old"), selection.branch(rank, "joint")
        pairs.extend((joint, k) for k in (base, old, "cloud", "ff", "pol"))
        pairs.append((old, base))
    pairs.extend([("r2_joint", "r1_joint"), ("r1_joint", "r0_joint"), ("r2_joint", "r0_joint")])
    return tuple(pairs)


def run(a):
    old, d, m, desc, live = replay.data(a)
    new = bool(a.release)
    suffix = "72A" if new else "proof"
    records = a.target / "records"
    path = records / (a.name + "-" + suffix + ".json")
    info = read(path, a.receipt)
    require(
        len(a.receipt) == 64
        and info["protocol"] == replay.SPEC
        and info["sources"] == replay.sources(new)
        and info["name"] == a.name
        and info["parent"] == replay.PARENTS[a.name]
        and info["release"] == a.release
        and bool(a.run) == new
        and info["graphs"] == panel.GRAPHS[a.name]
        and info["rows"] == int(live.sum())
        and info["checks"]["checked"] == panel.SIZES[a.name][-1]
        and info["checks"]["isolated_frames"] == (356 if a.name == "des" else 0)
        and info["checks"]["sliced"] < 1e-10
        and info["checks"]["direct"] < 1e-7
        and info["arrays"] == digest(path.with_suffix(".npz")),
        "Wrong replay",
    )
    extra = ()
    if new:
        require(
            selection.SIGNED == a.release and digest(a.run / "release/manifest.json") == a.release,
            "Unfrozen release",
        )
        extra = replay.ADDED
    checks = {}
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        require(set(f.files) == {*replay.ORIGINAL, *extra}, "Missing models")
        for k in f.files:
            x = f[k]
            require(np.array_equal(live, np.isfinite(x)), "Different support")
            if k in extra:
                require(k not in d, "Attempt to overwrite data")
                d[k] = x
            else:
                verify(checks, k, x[live], d[k][live], 1e-7)
                d[k] = x
    selected = masks(d, m)
    methods = (*score.ES, *extra)
    tests = score.DIFF + (contrasts() if new else ())
    result, worst = score.compare(
        dict(d, total=d["target"]), selected, desc, old, "electrostatic", methods, tests, score.ES
    )
    require(
        worst < 1e-10 and all(k in result["common"]["metrics"] for k in methods),
        "Legacy scores or common mask changed",
    )
    payload = dict(
        source=digest(Path(__file__)),
        replay=a.receipt,
        prior=info["parent"],
        release=a.release,
        parity=worst,
        maximum=checks,
        electrostatic=result,
        seed=old["seed"],
        replicates=old["replicates"],
    )
    destination = records / (a.name + "-" + suffix + "-results.json")
    if destination.exists():
        raise FileExistsError(destination)
    print(worst, checks)
    print(save(destination, payload))


if __name__ == "__main__":
    p = replay.parser()
    p.add_argument("receipt")
    run(p.parse_args())
