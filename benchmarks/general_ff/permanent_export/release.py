"""Seal the standalone source, synthetic tables and native zero-step inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from field_response import common as c
from isolated_contact.distribute import archive
from permanent_export import topology

PINS = dict(
    stage="19efc31f43b0b65d4e4850d7b343e5ec70ce347380c1fdbd2f4d6788b3164707",
    examples="d88f4f4937dd2b80744cfb4622ecafe9eca5e31ae1433779a8f9559628e62e73",
    native="051f484369ad262b1b48b4918bf0d4c28100f7cb90e65f1c598d651087412347",
    historical="6a959a8438e52f27ac415cffe45f120da8568b7a26a8ec17d1a0f7e917b6172b",
    past="5b8e5edb1870e2e55768c7d10d2babccfc0bbd4e83b2784c219de31bfba60563",
    guard="01450e0fe906200e1bb029a3c9d028fd8b8b4e8dc247452c8e32337cf7da5a85",
)


def assemble(a):
    stages = c.read(a.stage / "sources.json", PINS["stage"])
    runs = {
        k: c.read(getattr(a, k) / "record.json", PINS[k])
        for k in ("examples", "native", "historical", "past")
    }
    examples = runs["examples"]
    native = runs["native"]
    prior = runs["past"]
    c.require(
        stages["spec"] == topology.SPEC
        and examples["source"] == PINS["stage"]
        and native["source"] == PINS["examples"]
        and runs["historical"]["source"] == PINS["stage"]
        and runs["historical"]["audit"] == PINS["guard"]
        and prior["source"] == PINS["historical"]
        and max(native["maximum"].values()) < 1.0e-5
        and len(native["results"]) == 5
        and len(prior["records"]) == 825
        and len(prior["refused"]) == 15,
        "Unverified export",
    )
    files = {
        "sources.json": a.stage / "sources.json",
        "README.md": Path(__file__).with_name("README.md"),
    }
    for name, stamp in stages["files"].items():
        path = a.stage / name
        c.require(c.digest(path) == stamp, "Modified module")
        files[name] = path
    subset = {}
    for label, r in examples["results"].items():
        table = a.examples / label / "table"
        token = r["summary"]["parameters"]
        c.require(
            c.digest(table / "parameters.json") == token
            and len(r["exports"]) == 8
            and not r["unused_reads"]
            and not r["render_reads"],
            "Incomplete CLI check",
        )
        for suffix in ("json", "sha256"):
            key = "parameters." + suffix
            files["saved/" + label + "/" + key] = table / key
        plan = r["plan"]
        subset[label] = dict(
            sha256=token,
            r1_parameters=plan["r1_parameters"],
            extra_parameters=plan["extra_parameters"],
            tensor_bytes=plan["r1_weight_bytes"],
        )
    tag = "rank2-nh2"
    for engine in ("stock", "graph"):
        name = engine + "-bent"
        folder = a.examples / tag / name
        deck = c.read(folder / "deck.json", examples["results"][tag]["exports"][name])
        c.require(
            all(c.digest(folder / k) == v for k, v in deck["files"].items())
            and c.digest(folder / "parameters.json") == subset[tag]["sha256"],
            "Changed example",
        )
        for k in ("deck.json", "parameters.json", "parameters.sha256", *deck["files"]):
            files["ready/" + engine + "/" + k] = folder / k
    validation = dict(
        deployed=False,
        proofs=PINS,
        examples=subset,
        use="research, isolated intermolecular permanent electrostatics, zero steps",
        source_program=c.digest(__file__),
        engines=dict(stock=prior["stock"], graph=prior["graph"]),
        maximum_example_errors_real_units=native["maximum"],
        nh2_comparison=native["changes"],
        historical=prior["summary"],
        blocked_geometries=runs["historical"]["summary"]["blocked"],
        blocked_templates=1,
        weights_access_during_render=0,
        network_calls_per_step=0,
    )
    return archive(a.output, files, validation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("stage", "examples", "native", "historical", "past", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    print(assemble(args))
