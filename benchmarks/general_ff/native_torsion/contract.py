"""Prespecified 1–4 comparisons and MD admission for native proper torsions."""

from __future__ import annotations

import itertools

from fixed_fit.contract import require
from native_flexible import contract as base
from native_torsion import export, fixtures, reference, topology
from nonbonded.identity import digest, read

SERIAL = base.SERIAL
LIMITS = dict(base.LIMITS, dihedral=1.0e-8)
TAGS = tuple(itertools.product(fixtures.ORGANIC, fixtures.stars.PROFILES))
VARIANTS = ("strict", "quick")
POINTS = tuple(
    "-".join((name, mode, motion, setting))
    for name, mode in TAGS
    for motion in (("start", "shift", "omit") if mode == "P2" else ("start", "shift"))
    for setting in VARIANTS
)
DYNAMIC = tuple(f"{n}-{m}" for n, m in TAGS if m.endswith("2") or n in ("methanol", "dme"))


def sources(driver):
    files = base.sources(driver)
    for v in (
        base,
        topology,
        export,
        fixtures,
        reference,
        reference.intra,
        reference.ewald,
        reference.oracle,
    ):
        files[v.__name__] = digest(v.__file__)
    for v in (base.export.box, base.export.box.cell, base.export.box.periodic):
        files[v.__name__] = digest(v.__file__)
    files["contract"] = digest(__file__)
    return files


def select(cases, checks):
    require(set(cases) == set(POINTS) and len(cases) == 88, "Incomplete static suite")
    choices = {}
    for name, mode in TAGS:
        label = f"{name}-{mode}"
        for kind in VARIANTS:
            if kind == "quick" and label not in choices:
                continue
            mark = checks[f"{label}-{kind}"]
            ok = (
                mark["passed"]
                and mark["site"] < 1.0e-3
                and mark["energy"] < 4.0e-4
                and mark["reference"] < 1.0e-7
                and mark["contrast"] < 4.0e-4
            )
            for motion in ("start", "shift", "omit") if mode == "P2" else ("start", "shift"):
                row = cases[f"{label}-{motion}-{kind}"]
                ok = ok and row["passed"] and set(row["errors"]) == set(LIMITS)
                ok = ok and all(0 <= v < LIMITS[k] for k, v in row["errors"].items())
            if ok:
                choices[label] = kind
    return choices


def verify(root, token, driver):
    require(isinstance(token, str) and len(token) == 64, "Single-point approval required")
    p = read(root / "records/points.json", token)
    require(
        p["spec"] == export.SPEC
        and p["program"] == sources(driver)
        and p["engine"] == SERIAL
        and p["limits"] == LIMITS
        and p["gaff2"] == fixtures.stars.GAFF2
        and p["selected"] == select(p["cases"], p["symmetry"])
        and set(p["selected"]) == {f"{n}-{m}" for n, m in TAGS},
        "Missing, modified or unqualified static cases",
    )
    return p


def plan(selected=None):
    if selected is None:
        return list(POINTS)
    trials = []
    for key in DYNAMIC:
        start = key + "-start-" + selected[key]
        trials.append(start + "-256")
        if key.endswith("2"):
            trials.append(start + "-512")
    require(
        len(trials) == 22 and sum(int(k.split("-")[-1]) for k in trials) == 7680,
        "Unexpected MD workload",
    )
    return trials


def sample(label):
    name, mode, motion, variant, *suffix = label.split("-")
    steps = int(suffix[0]) if suffix else 0
    if (
        motion not in ("start", "shift", "omit")
        or variant not in VARIANTS
        or steps not in (0, 256, 512)
        or steps
        and motion != "start"
    ):
        raise ValueError("Unknown experiment")
    return fixtures.sample(
        name,
        mode,
        shift=motion == "shift",
        omit=motion == "omit",
        steps=steps,
        dt=0.025 if steps == 512 else 0.05,
    ), variant == "quick"
