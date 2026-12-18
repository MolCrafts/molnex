"""Bind the untouched validation coordinates, LAMMPS results and scoring rules."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from field_response.common import require
from local_readout.design import ARMS
from recorded_sources import sources_for
from water_triples import geometry, metrics

GEOMETRY = "789f0c553c5e642f51238d7d5fc83a39d68f41f23055863e6efa1ba84cb91b2f"
RELEASE = "aa1c474972a725e092c306ff4c9a8c523f536e34fdb7eecd08eab455555e01ca"
LABELS = "64bbff79b37144ef7fc87a23196007a26b3292bae6a597f0dff4933d732278a9"
PILOT = "11f057902220e375cbdbd4bbad96098dd9182dd0d7f830d7f5dc8bbd0141000b"
REPLAY = "33de0cd3099b4b738517de33d5b51e351b8befc5eac6f2f68d849a9d87361bfc"
DRIVER = "fa5976c3efd7bdcdff4402865bfe36ed105743cd159249edbdefdf502c166fac"
STATIC = "bc243d73cb2362f192cb4fe1487dffb163c04cdf61e39b5144b019e11e79cf7a"
METRICS = "ac09853472275aad6d256cf47249c95f9b96f2517c902aed350bd49dd2cba2aa"
GEOMCODE = "118a62afd78b3a43393215a3365e2d438cee1f86f121044915a80cd3877282d2"
QM90 = "07f0cc6627ef26713c05b073390d520c03712aecedddd73a8879ebda4a7df53c"
SOLVER = "a2cd9eda4c8f63b54ea9c96638c2daf3f218c3d2a6b72d7a1b3d6f4fc7c1e5cf"
KCAL = 627.5094740631
SUBSETS = ("abc", "ab", "bc", "ca", "a", "b", "c")
SIGNS = np.asarray([1, -1, -1, -1, 1, 1, 1])


def signature(code=c.digest):
    require(
        c.digest(geometry.__file__) == GEOMCODE and c.digest(metrics.__file__) == METRICS,
        "Frozen sample or endpoint definition changed",
    )
    return dict(
        geometry=GEOMETRY,
        input=geometry.signature(code),
        weights=RELEASE,
        isolated=LABELS,
        pilot=PILOT,
        native=REPLAY,
        driver=DRIVER,
        static=STATIC,
        scope=geometry.PLAN,
        arms=list(ARMS),
        outcomes=list(metrics.OUTCOMES),
        metrics=METRICS,
        solver=code(Path(c.__file__).with_name("quantum.py")),
        fields=code(Path(__file__).resolve().parents[1] / "water_fields/external.py"),
        kcal=KCAL,
        analysis=code(__file__),
        subsets=list(SUBSETS),
        signs=SIGNS.tolist(),
        programs={
            key: code(Path(__file__).with_name(key + ".py"))
            for key in ("audit", "reference", "score")
        },
    )


def locked(root, pin):
    require(len(pin) == 64, "Expected prediction commitment")
    d = c.read(root / "records/lock.json", pin)
    rows = geometry.load(root, GEOMETRY)
    require(
        d["signature"] == signature(sources_for(root / "records/lock.json"))
        and not d["targets"]
        and d["rows"] == [r["key"] for r in rows]
        and d["count"] == 960
        and d["frames"] == 48,
        "Prediction lock changed",
    )
    return rows


def predictions(root):
    full = c.read(root / "records/native-full.json", REPLAY)
    mini = c.read(root / "records/native-probe.json", PILOT)
    sig = full["signature"]
    require(
        sig == mini["signature"]
        and full["approval"] == PILOT
        and mini["approval"] is None
        and sig["models"] == RELEASE
        and sig["samples"] == GEOMETRY
        and sig["static"] == STATIC
        and sig["code"] == DRIVER
        and sig["plan"] == geometry.PLAN
        and sig["requests"]["steps"] == 0
        and full["per_frame"] == full["steps"] == 0
        and len(full["proofs"]) == 960
        and all(full["proofs"][p] == v for p, v in mini["proofs"].items())
        and all(full["predictions"][p] == v for p, v in mini["predictions"].items())
        and full["minimum"] > 0
        and max(full["maxima"].values()) < 5e-5,
        "Unverified native predictions",
    )
    return full


def seal(root, parent, driver, work):
    dest = root / "records/lock.json"
    require(
        not (root / "qm").exists() and not dest.exists() and c.digest(driver) == DRIVER,
        "Lock predictions before reference generation",
    )
    doc = c.read(parent / "records/readout.json", RELEASE)
    require(
        doc["signature"]["labels"] == LABELS and set(doc["arms"]) == set(ARMS),
        "Unrelated templates",
    )
    full = predictions(root)
    rows = geometry.load(root, GEOMETRY)
    keys = [r["key"] for r in rows]
    expected = {f"{key}/{arm}/{s}" for key in keys for arm in ARMS for s in SUBSETS[:4]}
    require(
        set(full["predictions"]) == set(keys) and set(full["proofs"]) == expected,
        "Missing native subclusters",
    )
    for rel, token in full["proofs"].items():
        path = work / rel
        item = c.read(path / "result.json", token)
        require(
            item["protocol"] == full["signature"]
            and item["parameters"] == c.digest(path / "input/parameters.json")
            and item["output"]["log"] == c.digest(path / "engine/log.lammps")
            and item["output"]["dump"] == c.digest(path / "engine/frames.dump")
            and all(
                c.digest(path / "input" / k) == v == c.digest(path / "engine" / k)
                for k, v in item["files"].items()
            ),
            "Altered input, log or prediction",
        )
    print(
        c.save(
            dest,
            dict(
                signature=signature(),
                rows=keys,
                count=len(expected),
                frames=len(rows),
                targets=False,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "driver", "work"):
        p.add_argument(name, type=Path)
    seal(**vars(p.parse_args()))
