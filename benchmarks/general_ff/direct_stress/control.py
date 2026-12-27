"""Pin both builds and assess the isolated induced-only reciprocal virial change."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from molecular_virial import pressure as p
from nonbonded.identity import digest, read

PLAN = "3c897d7c39c8e89f8ed05b61c9f2f3631f8b4b4298ce3f98425f4f93d35a1cac"
STOCK = "2b8ee26e27de1c9437954b2f607b9567fed942243723e95fc9cd02125706e3fb"
BINARY = "e79b24e278e386ba71f3b6484aa41813edad6d25c0084c9f2774d1aaee6057f7"
VARIANT = "fb1a129147fe23f099b6dd7ec02f97a6df3420b7f614e5299b9f1ec10b20c86e"
PROCEDURE = "4e50fad53d9814eac315c35f689e88e60199f0aa3d15e2b1eb3ae5c3f85aab64"
BUILD = "c457b1dde26e9a8b4076b4e1f3fba1ee229d1e1e3e11542ba99884859651f82c"
ORIGINAL = "60c624ce77f25749b563783bc6ee5e87ce0b101ab9890546e04f73b3c23cbc12"
CHECKS = "0a0f6258f6e075e519f4fefd0f620bf626989b8f16e0bde866055779041db2fd"
DIAG = "aa86228fcaaa0d9ac9ac6dfcd32a1f9f3946aa93932b1ce6bcdc4a0455c406fd"
TAGS = {f"{m}-{s}" for m in "SP" for s in (137, 1137, 2137)}
SOURCE = Path(__file__)


def contract(out, binary, driver, runner):
    require(
        digest(out / "evidence/spec.md") == PLAN
        and binary.name == "direct-test"
        and digest(binary) == BINARY
        and digest(binary.parent / "duplicate") == STOCK
        and digest(binary.parent / "amoeba_polar.cpp") == VARIANT
        and digest(out / "logs/control3.log") == BUILD
        and digest(SOURCE.with_name("control.sh")) == PROCEDURE
        and digest(runner) == ORIGINAL,
        "Incorrect control or engine",
    )
    return dict(
        plan=PLAN,
        reference=STOCK,
        control=BINARY,
        source=VARIANT,
        procedure=PROCEDURE,
        build=BUILD,
        driver=digest(driver),
        analysis=digest(SOURCE),
    )


def records(root, tag, stamp):
    require(tag in TAGS and stamp, "Missing energy audit")
    doc = read(root / f"records/energy-{tag}.json", stamp)
    require(
        doc["header"]["driver"] == CHECKS
        and doc["header"]["reader"] == DIAG
        and doc["header"]["spec"] == p.SPEC
        and doc["energy_ok"]
        and doc["tag"] == tag
        and set(doc["cases"]) == {f"{tag}-{k}" for k in p.cases.STEPS},
        "Wrong source",
    )
    return doc["cases"]


def inputs(folder, pin, name, native, cores):
    s = read(folder / "status.json", pin)
    t = s["trial"]
    require(
        pin
        and s["exit"] == 0
        and s["pass_native"]
        and s["native"][0] == STOCK
        and s["native"][1:] == native[1:]
        and s["cores"] == cores
        and t["name"] == name
        and t["steps"] == 0
        and t["spec"] == p.SPEC
        and set(s["inputs"]) == p.INPUTS
        and all(digest(folder / k) == h for k, h in (s["inputs"] | s["outputs"]).items()),
        "Different native case",
    )
    return dict(t, stage="stress", spec=PLAN), {k: (folder / k).read_bytes() for k in s["inputs"]}


def compare(field, before, after, a, b, fd):
    require(
        a.shape == b.shape == (729, 3, 13) and np.isfinite(a).all() and np.isfinite(b).all(),
        "Wrong force arrays",
    )
    np.testing.assert_array_equal(a[:, :, :10], b[:, :, :10])
    require(field in p.FIELDS, "Unknown model")
    energy = max(abs(before[k] - after[k]) for k in ("pe", "permanent", "induction", "radial"))
    force = float(abs(a[:, :, 10:] - b[:, :, 10:]).max())
    delta = after["pressure"] - before["pressure"]
    require(abs((after["raw"] - before["raw"]) - delta) < 1.0e-6, "Body offset changed")
    error = after["pressure"] - fd
    ok = (
        energy <= 1.0e-7
        and force <= 1.0e-7
        and (field == "D" or abs(delta) <= 1.0e-5)
        and abs(error) <= p.LIMIT
    )
    return dict(
        energy=energy,
        force=force,
        pressure_change=delta,
        before=before["pressure"] - fd,
        after=error,
        passed=bool(ok),
        status=after["status"],
    )


def differences(result):
    return {
        label: result[label[0]]["after"] - result[label[-1]]["after"]
        for label in ("M-S", "D-S", "M-D")
    }
