"""Switches and budgets for the isolated nonperiodic electrostatic tables."""

from __future__ import annotations

from dataclasses import dataclass

from ..validation import ELEMENTS, require

PRIOR = "92fa3a615fe1d732d70edb33a52f4245a0b9e93fa42acef9605180cbb891886d"
FIT = "d79ce72c1897f0bf5953d221ad359bffddc944b0c2040c58f4d6c14467c6cf24"
WIDTHS = (0, 2, 5)
PERMANENT = dict(
    charge="e",
    dipole="e angstrom",
    gamma="e angstrom",
    quadrupole="e angstrom^2",
    convention="Buckingham",
)
RESPONSE = dict(
    stretch="e",
    bend="e angstrom",
    tilt="e angstrom",
    plane="e angstrom",
    third="angstrom^3",
    remote="angstrom^3",
    offset="e angstrom",
    length="angstrom",
    cosine="1",
)


@dataclass(frozen=True, slots=True)
class Mode:
    """A compact model variant, permanent multipole rank and intramolecular response."""

    variant: str = "effective"
    rank: int = 0
    motion: str = "off"

    def __post_init__(self):
        require(type(self.rank) is int and self.rank in (0, 1, 2), "Invalid permanent rank")
        require(self.motion in ("off", "local", "all"), "Invalid motion mode")
        require(self.variant in ("effective", "physical", "shared"), "Invalid variant")
        require(self.rank or self.motion == "off", "Motion requires a nonzero rank")
        require(
            self.variant != "effective" or self.rank == 0,
            "Effective charges require rank 0 and motion off",
        )
        require(
            self.variant != "shared" or self.motion != "off",
            "Choose physical when the response is off",
        )

    @property
    def key(self):
        return f"{self.variant}-{self.rank}-{self.motion}"

    @property
    def responsive(self):
        return self.motion != "off"

    @property
    def units(self) -> dict:
        return dict(
            permanent={"charge": "e"} if self.variant == "effective" else PERMANENT.copy(),
            response=RESPONSE.copy() if self.responsive else {},
        )

    def shards(self, elements):
        """List the required tensor files. Context is separate from the dipole layers."""
        names = ["core", *(f"z{z}" for z in elements)]
        if self.rank:
            names += ["sites", "dipole"]
        if self.rank == 2:
            names.append("quadrupole")
        if self.variant in ("effective", "shared"):
            names.append("context")
        if self.responsive:
            names += [self.variant + "_shape", self.variant + "_" + self.motion]
        return [s + ".npz" for s in names]

    def metadata(self, elements) -> dict:
        """Count the parameters belonging to this export, even when inference is shared."""
        require(
            isinstance(elements, list)
            and elements
            and all(type(z) is int and z in ELEMENTS for z in elements)
            and elements == sorted(set(elements)),
            "Invalid element slice",
        )
        neural = 933632 + 256 * len(elements)
        buffers = WIDTHS[self.rank]
        if self.rank:
            neural += 65792 + buffers * 257
        if self.variant in ("effective", "shared"):
            neural += 197888
        constants = 0
        if self.responsive:
            constants = 18230 if self.variant == "shared" else 9782
        version = "effective.137.1" if self.variant == "effective" else "graph-response.131.1"
        return dict(
            schema="general-ff." + version,
            prior=PRIOR,
            fit=FIT if self.responsive else None,
            variant=self.variant,
            rank=self.rank,
            motion=self.motion,
            elements=elements.copy(),
            budget=dict(
                neural=neural, constants=constants, buffers=buffers, combined=neural + constants
            ),
        )


MODES = (Mode(), Mode("physical")) + tuple(
    Mode(variant, rank, motion)
    for variant in ("physical", "shared")
    for rank in (1, 2)
    for motion in ("off", "local", "all")
    if variant != "shared" or motion != "off"
)
BY_KEY = {m.key: m for m in MODES}
