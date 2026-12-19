"""Torch-free request validation for offline fixed-topology parameterization."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .validation import require

READOUTS = ("spice", "joint")
PROFILES = ("internal", "gaff2", "opls-aa")
PROJECTIONS = ("standard", "moments", "separated")
LABEL = re.compile(r"[A-Za-z0-9_.+-]{1,96}")


@dataclass(frozen=True, slots=True)
class Target:
    """A selection of bonded weights, force-field convention and projection rule."""

    readout: str = "spice"
    profile: str = "internal"
    projection: str = "standard"

    def __post_init__(self) -> None:
        require(self.readout in READOUTS, "Unknown bonded readout")
        require(self.profile in PROFILES, "Unknown force-field profile")
        require(self.projection in PROJECTIONS, "Unknown projection")
        require(
            self.profile != "internal" or self.projection == "standard",
            "Moments and separated projection require a harmonic target",
        )

    @property
    def key(self) -> str:
        suffix = "" if self.projection == "standard" else "-" + self.projection
        return f"{self.readout}-{self.profile}{suffix}"


def validate_request(request: dict, targets: tuple[Target, ...], calibration: dict | None):
    """Validate the whole request before loading weights or creating output."""
    require(targets and all(isinstance(t, Target) for t in targets), "Provide at least one Target")
    require(len(set(targets)) == len(targets), "Duplicate output target")
    require(
        isinstance(request, dict)
        and set(request) == {"templates"}
        and isinstance(request["templates"], dict)
        and request["templates"],
        "Expected a nonempty templates object",
    )
    templates = request["templates"]
    for name, text in templates.items():
        require(isinstance(name, str) and LABEL.fullmatch(name), "Invalid template name")
        require(isinstance(text, str) and text, f"Expected a SMILES string for {name}")
    if calibration is not None:
        require(
            isinstance(calibration, dict) and set(calibration) == set(templates),
            "Expected one calibration ensemble per template",
        )
        require(
            all(t.profile != "internal" for t in targets),
            "Internal parameters never use calibration coordinates",
        )
    else:
        require(
            all(t.projection != "separated" for t in targets),
            "Separated projection requires calibration coordinates",
        )
    return templates
