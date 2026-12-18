"""Frozen acceptance rules for flexible native single points and MD receipts."""

from __future__ import annotations

import itertools
from pathlib import Path

from fixed_fit.contract import require
from native_flexible import axes_native, export, fixtures, harmonic, reference
from nonbonded.identity import digest, read

SERIAL = "bd383267fc82e7df026037a32ad92abcc9671ec74bc4a4672e87b5e4626fc9e7"
LIMITS = dict(
    permanent=2e-4,
    induction=2e-4,
    short=2e-4,
    bond=1e-8,
    angle=1e-8,
    bonded=1e-8,
    total=2e-4,
    site=5e-4,
    net=2e-3,
    translation=2e-3,
    rotation=3e-3,
    axis_mu=1e-10,
    axis_theta=1e-10,
    split_energy=1e-5,
    split_force=1e-5,
    projection=1e-5,
    kinetic=1e-8,
    drift=3e-3,
)
POINTS = tuple(
    "-".join(k)
    for k in itertools.product(
        fixtures.NAMES, fixtures.PROFILES, fixtures.MOTIONS, ("strict", "quick")
    )
)
DYNAMIC = tuple("-".join(k) for k in itertools.product(fixtures.DYNAMIC, fixtures.PROFILES))


def sources(driver):
    files = dict(
        driver=driver, wrapper=driver.with_name("run_with_molpy.py"), contract=Path(__file__)
    )
    for module in (
        axes_native,
        export,
        fixtures,
        harmonic,
        reference,
        reference.reader,
        reference.reference,
    ):
        files[module.__name__] = Path(module.__file__)
    return {k: digest(f) for k, f in files.items()}


def select(results, checks):
    require(set(results) == set(POINTS), "Incomplete single points")
    options = {}
    for name, prof in itertools.product(fixtures.NAMES, fixtures.PROFILES):
        label = name + "-" + prof
        for variant in ("strict", "quick"):
            tag = label + "-" + variant
            if variant == "quick" and label not in options:
                continue
            ok = checks[tag]["passed"]
            for motion in fixtures.MOTIONS:
                row = results[f"{label}-{motion}-{variant}"]
                ok = ok and row["passed"] and set(row["errors"]) == set(LIMITS)
                ok = ok and all(0 <= v < LIMITS[k] for k, v in row["errors"].items())
            if ok:
                options[label] = variant
    return options


def verify(root, permit, driver):
    require(isinstance(permit, str) and len(permit) == 64, "Validated single points are required")
    p = read(root / "records/points.json", permit)
    require(
        p["spec"] == export.SPEC
        and p["limits"] == LIMITS
        and p["program"] == sources(driver)
        and p["engine"] == SERIAL
        and p["gaff2"] == fixtures.GAFF2
        and p["selected"] == select(p["cases"], p["symmetry"]),
        "Invalid proof",
    )
    return p


def plan(validated=None):
    if validated is None:
        return list(POINTS)
    cases = []
    for tag in DYNAMIC:
        if tag in validated:
            base = tag + "-start-" + validated[tag]
            cases.append(base + "-256")
            if tag.endswith("2"):
                cases.append(base + "-512")
    require(bool(cases), "No qualified MD profile")
    return cases


def sample(label):
    name, mode, motion, variant, *s = label.split("-")
    steps = int(s[0]) if s else 0
    return fixtures.sample(
        name, mode, transform=motion, steps=steps, dt=0.025 if steps == 512 else 0.05
    ), variant == "quick"
