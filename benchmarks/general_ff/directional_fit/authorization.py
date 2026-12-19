"""Sign a comparison only after the reference, decision and readout weights are final."""

from __future__ import annotations

import argparse
from pathlib import Path

from angular_profile import samples
from directional_fit import freeze, native
from fixed_fit.contract import digest, read, require, save

PROTOCOL = "b2ae230470b415b25f0e1215db7e7042bef63bab7198d8c8460dd2769c827aa5"


def programs():
    here = Path(__file__).resolve().parent
    checks = here.parents[2] / "interface/tests/general_ff"
    shared = here.parent / "angular_profile"
    paths = dict(
        samples=shared / "samples.py",
        external=shared / "external.py",
        audit=shared / "audit.py",
        native=checks / "native_profile.py",
        panel=checks / "native_directional_panel.py",
        overlay=checks / "native_directional.py",
        export=checks / "native_scan_panel.py",
        ff=checks / "native_byteff_scans.py",
        reader=here / "holdout.py",
        assessment=here / "assessment.py",
        readout=here / "native.py",
        selection=here / "replay.py",
        authorization=here / "authorization.py",
        freeze=here / "freeze.py",
    )
    return {k: digest(p) for k, p in paths.items()}


def signed(root, profile, sealed):
    model, _ = freeze.readout(root, sealed)
    code = programs()
    outcome = read(root / "results/replay.json", model["replay"])
    header = read(root / "cache/fitting.json", outcome["sources"]["data"])
    require(
        outcome["passed"] == model["origin"]["eligible"]
        and outcome["choice"] == model["choice"]
        and outcome["protocol"] == native.PROTOCOL == header["protocol"]
        and digest(root / "evidence/confirm.md") == PROTOCOL
        and digest(root / "evidence/freeze.md") == model["freeze"]
        and digest(root / "evidence/training.md") == native.PROTOCOL
        and header["added"] == digest(profile / "evidence/complete.json")
        and header["unaltered"] == native.BASE
        and code["assessment"]
        and code["selection"] == outcome["program"],
        "Changed model or reference",
    )
    return dict(
        protocol=samples.NATIVE,
        design=samples.DESIGN,
        samples=code["samples"],
        programs=code,
        decision="release" if outcome["passed"] else "baseline_only",
        sealed=sealed,
        experiment=PROTOCOL,
        first=header["first"],
        added=header["added"],
    )


def open_once(root, profile, sealed):
    path = profile / "evidence/open.json"
    if path.exists():
        raise FileExistsError(path)
    h = save(path, signed(root, profile, sealed))
    require(samples.permission(profile, h), "Incomplete permission")
    print(h)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("profile", type=Path)
    p.add_argument("sealed")
    open_once(**vars(p.parse_args()))
