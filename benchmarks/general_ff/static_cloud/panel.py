"""Prespecified electrostatic-only checks with no partner-dependent neural evaluation."""

from __future__ import annotations

from contact_check import story
from native_rank import fixtures
from nonbonded.identity import read
from rank_cluster import panel as extended


def synthetic():
    groups = fixtures.cases()
    groups["butane"] = extended.sample()
    groups["diatomic"] = [
        dict(smiles="[H:1][H:2]", xyz=[[-0.37, 0.0, 0.0], [0.37, 0.0, 0.0]]),
        fixtures.molecule(
            "[O:1]([H:2])[H:3]",
            [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.9273, 0.0]],
            [0.0, 3.1, 0.17],
        ),
    ]
    groups["swapped"] = groups["neutral"][::-1]
    groups["turned"] = fixtures.turned(groups["neutral"])
    return {name: dict(molecules=items, steps=0) for name, items in groups.items()}


def graphs():
    water = synthetic()["water"]["molecules"][0]
    return dict(
        graphs=[
            water["smiles"],
            "[H:1][H:2]",
            water["smiles"],
            "[O:3]([H:1])[H:2]",
        ]
    )


def requests(root, phase):
    if phase == "pilot":
        for name, req in synthetic().items():
            yield name, None, req
    if phase not in ("pilot", "full"):
        raise ValueError("Unregistered phase")
    for c in read(root / "records/full.json", story.PLAN)["records"]:
        n = c["number"]
        if phase == "full" or n in extended.PILOT:
            yield "shef-" + str(n), n, dict(molecules=c["request"]["molecules"], steps=0)
