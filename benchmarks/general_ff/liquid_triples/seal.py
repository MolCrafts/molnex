"""Bind model, two prediction sets, quantum method and scoring to the selected liquid snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from field_response.common import require
from liquid_triples import protocol as p
from recorded_sources import sources_for
from water_triples import audit, metrics

HERE = Path(__file__).resolve().parent
GEOMETRY = "1c3a048beede51f4f31596b8c470747443d3a9a60f3a1c41450316f6aeb9d1ed"
CHECK = "cbbf78234d7c7de175feb5e1d995f9c6711aa11b36731844f44f1bb347952a94"
REFERENCE = "f596e6c78bd06634c4c07dbb10ec35cc7179a53ffcdfecb1b1a5d14bf40ddafb"
VALIDATOR = "053e2cc73e0897a95de117d22c9213c50dde95f7706558bbb98c8a6c9981341c"


def signature(code=c.digest):
    protocol = HERE.parent / "water_triples"
    require(
        c.digest(audit.__file__) == VALIDATOR
        and c.digest(protocol / "reference.py") == REFERENCE
        and c.digest(metrics.__file__) == p.r.METRICS,
        "Changed reference method or metric",
    )
    return dict(
        spec=p.SPEC,
        contract=code(p.__file__),
        origin=p.PARENT,
        geometry=GEOMETRY,
        tables=p.MODELS,
        probe=CHECK,
        methods=list(p.ARMS),
        readout=code(__file__),
        label=code(HERE / "labels.py"),
        score=code(HERE / "score.py"),
        reference=code(protocol / "reference.py"),
        validator=VALIDATOR,
        metrics=p.r.METRICS,
    )


def locked(root, token):
    require(token and len(token) == 64, "Approval required")
    contract = c.read(root / "records/lock.json", token)
    require(
        contract["signature"] == signature(sources_for(root / "records/lock.json"))
        and set(contract["inputs"]) == set(p.SOURCES),
        "Incomplete or changed validation",
    )
    for source in p.SOURCES:
        require(
            c.digest(root / f"records/native-{source}.json") == contract["inputs"][source],
            "Changed predictions",
        )
    return p.load(root, GEOMETRY)


def run(root, work, driver, stamps):
    rows = p.load(root, GEOMETRY)
    plan = signature()
    require(
        not (root / "qm").exists() and not (root / "records/results.json").exists(),
        "Lock before opening any labels",
    )
    pilot = c.read(root / "records/native-probe.json", CHECK)
    header = pilot["signature"]
    require(
        header["params"] == p.MODELS
        and header["spec"] == p.SPEC
        and header["program"] == c.digest(driver)
        and header["geometry"] == GEOMETRY
        and header["contract"] == plan["contract"]
        and header["probes"] == list(p.PROBES)
        and header["native"]["code"] == p.r.DRIVER
        and header["native"]["static"] == p.r.STATIC
        and header["native"]["requests"]["steps"] == 0,
        "Changed pilot",
    )
    inputs = dict(zip(p.SOURCES, stamps, strict=True))
    verified = set()
    for source, stamp in inputs.items():
        data = c.read(root / f"records/native-{source}.json", stamp)
        batches = [z for z in rows if z["source"] == source]
        require(
            data["signature"] == header
            and data["approval"] == CHECK
            and data["minimum"] > 0
            and data["source"] == source
            and data["steps"] == data["per_frame"] == 0
            and max(data["maxima"].values()) < 5e-5
            and set(data["predictions"]) == {v["key"] for v in batches}
            and len(data["proofs"]) == len(batches) * len(p.ARMS) * 4,
            "Invalid native run",
        )
        for z in batches:
            key = z["key"]
            obs = data["predictions"][key]
            require(set(obs) == set(p.ARMS), "Missing mechanism")
            for arm, values in obs.items():
                vector = np.asarray([values["fields"][k] for k in ("U", "T")])
                require(
                    vector.shape == (2, 6, 3, 3)
                    and np.isfinite(vector).all()
                    and abs(values["permanent"]) < 1e-8
                    and values["identity"] < 1e-8,
                    "Invalid trimer",
                )
                pieces = []
                leading = []
                for sub in ("abc", "ab", "bc", "ca"):
                    label = f"{key}/{arm}/{sub}"
                    path = work / label
                    pin = data["proofs"][label]
                    trial = c.read(path / "result.json", pin)
                    src = path / "input"
                    dest = path / "engine"
                    require(
                        pin not in verified
                        and trial["protocol"] == header
                        and max(trial["errors"].values()) < 5e-5
                        and trial["static"]["minimum"] > 0
                        and (trial["static"]["difference"] is not None)
                        == (z["number"] in p.PROBES)
                        and c.digest(src / "parameters.json") == trial["parameters"]
                        and c.digest(dest / "log.lammps") == trial["output"]["log"]
                        and c.digest(dest / "frames.dump") == trial["output"]["dump"]
                        and all(
                            c.digest(src / k) == c.digest(dest / k) == v
                            for k, v in trial["files"].items()
                        ),
                        "Unmatched native evidence",
                    )
                    if z["number"] in p.PROBES:
                        require(
                            pilot["proofs"][label] == pin and obs == pilot["predictions"][key],
                            "Changed calibration",
                        )
                    pieces.append(trial["terms"])
                    leading.append(trial["static"]["separate"])
                    verified.add(pin)
                np.testing.assert_allclose(
                    [values["full"], values["leading"]],
                    [
                        np.sum(p.r.SIGNS[:4] @ np.asarray(pieces)),
                        p.r.SIGNS[:4] @ np.asarray(leading),
                    ],
                    atol=1e-11,
                    rtol=0,
                )
    require(len(verified) == 2688, "Incomplete predictions")
    print(
        c.save(
            root / "records/lock.json",
            dict(signature=plan, inputs=inputs, header=header, cases=len(verified)),
        )
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "driver"):
        a.add_argument(key, type=Path)
    a.add_argument("stamps", nargs=2)
    run(**vars(a.parse_args()))
