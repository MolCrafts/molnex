"""Seal the paired S2 and P2 short-range weights with their exact static parent."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from coupled_fit import cache, fields, kernel, preflight, profiles, replay
from cross_domain.freeze import PROJECTION
from fixed_fit import publish
from fixed_fit.contract import digest, read, require
from medium_fit import freeze as previous_freeze
from medium_fit import replay as paired


def origin(ready):
    return dict(
        previous_freeze.origin(),
        compare=ready["compare"],
        static=ready["static"],
        original_features=True,
        matched=True,
    )


def review(root, previous, large, stamp, ready):
    report = read(root / "results/replay.json", stamp)
    chosen, sources = paired.choose(root, previous)
    choice = paired.winners(chosen)
    common = replay.decision(
        choice, report["scores"], replay.original_criterion(large, ready["compare"])
    )
    require(
        report["protocol"] == fields.SPEC
        and report["program"] == digest(Path(replay.__file__))
        and report["readiness"] == digest(root / "evidence/readiness.json")
        and report["sources"] == sources
        and report["compare"] == ready["compare"]
        and report["physical"]["static"] == ready["static"]
        and report["native"] == ready["native"]
        and sources["data"] == ready["inputs"]
        and report["choice"] == choice == paired.winners(report["scores"])
        and 0 <= report["static_error"] < 1.0e-7
        and common == report["common"]
        and report["eligible"] == {k: v["passed"] for k, v in common.items()},
        "Different replay, origin or decision",
    )
    for k, row in chosen.items():
        paired.compare(report["scores"][k], row["metrics"])
        require(report["scores"][k]["step"] == row["step"], "Incorrect checkpoint")
    return choice, {k: chosen[k]["weights"] for k in choice.values()}


def seal(root, previous, large, contacts, static, manual, stamp):
    ready = read(root / "evidence/readiness.json")
    require(
        ready == preflight.verify(root, previous, large, contacts, static, ready["inputs"]),
        "Changed readiness",
    )
    choice, matrices = review(root, previous, large, stamp, ready)
    token = publish.publish(
        root,
        name=kernel.NAME,
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=fields.SPEC,
        choice=choice,
        origin=origin(ready),
        matrices=matrices,
        projection=(previous / "release/projection.npz", PROJECTION),
    )
    saved = profiles.readouts(root, token, ready["static"])
    for mode, w in saved.items():
        np.testing.assert_array_equal(w, matrices[choice[mode]])
    return token


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in cache.ARGS:
        p.add_argument(key, type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    print(seal(**vars(p.parse_args())))
