"""Export only C's topology readout, without the training or evaluation records."""

from __future__ import annotations

from field_response import common as c

LOCK = "6ba725bf322b07c1358c2cd60a4298aaa8118c9a94da2067d231df8dd9107361"
BASE = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"


def extract(source, dest):
    info = c.read(source / "records/lock.json", LOCK)
    c.require(
        info["chosen"] == "C"
        and info["features"] == 512
        and info["limit"] == 0.5
        and len(info["weights"]["C"]) == 513
        and not info["held_scored"]
        and not info["production"],
        "Unfrozen readout",
    )
    return c.save(
        dest / "nh2.json",
        dict(
            source=LOCK,
            base=BASE,
            hidden=512,
            limit=info["limit"],
            units="e angstrom",
            coefficients=info["weights"]["C"],
        ),
    )
