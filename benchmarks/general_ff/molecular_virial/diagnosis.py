"""Compare three strain derivatives and a random rigid translation at fixed volume."""

from __future__ import annotations

from pathlib import Path

import molpy as mp
import numpy as np

from fixed_fit.contract import require
from liquid_check import system as water
from molecular_virial import pressure as p
from native_tables import frames
from nonbonded.identity import digest, read

PROBES = ("all", "internal", "translation")
FAILED = {
    "S-137": "2fb925dd97b442135fd01725fa2cd809af608dec0f19770f3ccd0c068013ec67",
    "P-137": "2b92a51b1a1f1128dc205992d319dbe840ba5a17703338ab069622c5268a26aa",
}
NOTE = "52edf57d2d2a27a8ce8becc308fb465d43a552c5511c8a832706759f2436c088"
MODULE = "1f72598c7712e8eb2800dcb375af9b33831b0330e52e24c4fc370eb3678f325b"
PILOT_MODULE = "6b38c9126ed866bcdc62645d9b7651caab887f87d84172c39115faa8879aa20a"
DRIVER = "60c624ce77f25749b563783bc6ee5e87ce0b101ab9890546e04f73b3c23cbc12"
FACTOR = water.NKTV2P / (3 * water.BOX**3)


def verify(out, driver):
    require(
        digest(p.FILE.with_name("DIAGNOSIS.md")) == NOTE
        and digest(p.FILE) == MODULE
        and digest(driver) == DRIVER
        and digest(out / "evidence/spec.md") == p.SPEC,
        "Changed procedure",
    )
    for tag, h in FAILED.items():
        r = read(out / f"records/pilot-{tag}.json", h)
        require(
            not r["passed"]
            and r["header"]["driver"] == DRIVER
            and r["header"]["module"] == PILOT_MODULE
            and len(r["cases"]) == 1,
            "Missing expected exception",
        )
        check = next(iter(r["cases"].values()))["measure"]
        require(
            check["M"]["ok"] and check["S"]["ok"] and not check["D"]["ok"],
            "Unrelated discrepancy",
        )


def vectors(x):
    c = water.center(x)
    u = np.random.default_rng(137).standard_normal((len(x), 1, 3))
    u, _ = mp.op.normalize_vectors(u)
    return {"all": x, "internal": x - c, "translation": u}


def displace(trial, files, direction, kind, i):
    require(
        kind in PROBES and i in p.OFFSETS and i != 0 and trial["offset"] == 0,
        "Unexpected displacement",
    )
    eps = i * p.SCALE
    strain = eps if kind == "all" else 0.0
    frame = frames.water_frame(files["system.data"], water.N, water.BOX)
    x = frame.coords.reshape(-1, 3, 3)
    p.displaced(x, strain)
    np.testing.assert_allclose(direction, vectors(x)[kind], atol=1.0e-12, rtol=0)
    updated = files.copy()
    updated["system.data"] = frames.move_water(
        frame, x + eps * direction, water.BOX * (1 + strain)
    )
    return dict(
        trial,
        name=f"{trial['name']}-{kind}{i:+d}",
        strain=strain,
        coordinate=i,
        perturbation=kind,
    ), updated


def assess(data, normal, observed, forces):
    result = {}
    for f in p.FIELDS:
        r = observed[f][0]
        force = forces[f]
        x = force[:, :, 4:7]
        delta = vectors(x)
        g = force[:, :, -3:]
        require(np.isfinite(force).all() and not force[:, :, 7:10].any(), "Bad forces")
        base = dict(
            all=r["raw"],
            internal=FACTOR * float((delta["internal"] * g).sum()),
            translation=FACTOR * float((delta["translation"] * g).sum()),
        )
        np.testing.assert_allclose(base["internal"], FACTOR * r["offset"], atol=1.0e-7, rtol=0)
        np.testing.assert_allclose(
            base["all"] - base["internal"], r["pressure"], atol=1.0e-7, rtol=0
        )
        block = {}
        for name in PROBES:
            e = data[f][name]
            record = p.derivatives({i: item["pe"] for i, item in e.items()}, water.BOX**3)
            block[name] = dict(record, native=base[name], error=base[name] - record["extrap"])
        closure = block["all"]["extrap"] - block["internal"]["extrap"] - normal[f]["extrap"]
        result[f] = dict(
            derivatives=block, closure=closure, net=np.sum(g, axis=(0, 1)).tolist()
        )
    return result


def energy_approved(normal, detail=None):
    require(set(normal) == {"M", "S", "D", "M-S", "D-S", "M-D"}, "Incomplete controls")
    scalar = all(
        abs(normal[k]["error"]) <= p.LIMIT and normal[k]["ok"] for k in ("S", "M", "M-S")
    )
    stable = all(abs(t["spread"]) <= p.LIMIT for t in normal.values())
    if detail is not None:
        require(set(detail) == set(p.FIELDS), "Missing extra checks")
        stable = stable and all(
            abs(t["closure"]) <= p.LIMIT
            and all(u["spread"] <= p.LIMIT for u in t["derivatives"].values())
            and set(t["derivatives"]) == set(PROBES)
            for t in detail.values()
        )
    return bool(scalar and stable)


def stamp(driver):
    return dict(
        spec=p.SPEC,
        note=NOTE,
        prior=FAILED,
        original=DRIVER,
        source=MODULE,
        reader=digest(Path(__file__)),
        driver=digest(driver),
    )
