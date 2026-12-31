"""Seal the six development picks without any confirmation energies or dipoles."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit import publish
from fixed_fit.contract import digest, read, require
from rank_coulomb import kernel, preflight, replay, selection

NATIVE = "4bc797a0d925b34032f7682cbfe17e2f42b31cb409b1f436a78f581b8c645943"


def check_native(root):
    from rank_coulomb import export

    probe = read(root / "records/probe.json", NATIVE)
    require(
        probe["code"] == digest(Path(export.__file__)) and len(probe["panels"]) == 6,
        "Check the native static path before signing",
    )
    for rank in range(3):
        a, b = [probe["panels"][f"{rank}-{mode}"] for mode in ("fast", "direct")]
        require(
            a["out"]["dump"] == b["out"]["dump"]
            and a["native"] == b["native"]
            and a["deviation"] < 1.0e-5
            and b["deviation"] < 1.0e-5,
            "Different native energies or forces",
        )


def verify(root, stamp):
    trained, sources = replay.choose(root)
    choice = replay.winners(trained)
    report = read(root / "results/replay.json", stamp)
    summary = {k: {col: v[col] for col in ("step", "score", "metrics")} for k, v in trained.items()}
    require(
        report["readiness"] == digest(root / "evidence/readiness.json")
        and report["sources"] == sources
        and report["provenance"] == selection.origin()
        and report["choice"] == choice
        and report["scores"] == summary
        and report["program"] == digest(Path(replay.__file__))
        and report["protocol"] == selection.SPEC
        and report["arrays"] == digest(root / "results/development.npz")
        and report["parity"]["summary"] < 1.0e-7
        and report["parity"]["features"] < 1.0e-10,
        "Changed program, pick or discrete predictions",
    )
    allowed = {k: trained[arm]["metrics"]["recommend"] for k, arm in choice.items()}
    return trained, choice, dict(selection.origin(), development=allowed)


def recover(root, key, token):
    info = publish.header(root, token, kernel.NAME)
    arm = info["choice"][key]
    rank, kind, group = arm.split("_")
    require(
        int(rank[1:]) in range(3)
        and key == selection.branch(int(rank[1:]), group)
        and info["protocol"] == selection.SPEC
        and info["projection"] == selection.PROJECTION,
        "Wrong static table or rank",
    )
    w = publish.weights(root, info, arm, ((256, 1), (256, 2)))
    return selection.unpack(w, kind)


def seal(root, cloud, large, contacts, isolated, manual, stamp):
    check_native(root)
    ready = read(root / "evidence/readiness.json")
    current = preflight.audit(root, cloud, large, contacts, isolated, ready["inputs"])
    require(preflight.cpu(root, current) == ready, "Calibration or training sources changed")
    trained, choice, origin = verify(root, stamp)
    mats = {}
    for arm in choice.values():
        w = trained[arm]["weights"]
        require(w.shape == (256, 2) and np.isfinite(w).all(), "Bad static matrix")
        mats[arm] = w[:, 1:] if "_k_" in arm else w
    token = publish.publish(
        root,
        name=kernel.NAME,
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=selection.SPEC,
        choice=choice,
        origin=origin,
        matrices=mats,
        projection=(cloud / "release/projection.npz", selection.PROJECTION),
    )
    for k, arm in choice.items():
        np.testing.assert_array_equal(recover(root, k, token), trained[arm]["weights"])
    return token


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root cloud large contacts isolated".split():
        p.add_argument(k, type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    print(seal(**vars(p.parse_args())))
