"""Extend the verified portable exporter without changing historical tags or R1 weights."""

from __future__ import annotations

import argparse
from pathlib import Path

from field_response import common as c
from graph_frame.build import once
from permanent_export import topology
from permanent_export.bundle import copy
from three_axis import fixtures, moments

SOURCE = "19efc31f43b0b65d4e4850d7b343e5ec70ce347380c1fdbd2f4d6788b3164707"
C2 = "7d4cfa5f61095dd42b3f34d3f66a16486b5a6280ffac39d2132fc252fa3cd9d4"


def stage(previous, dest):
    meta = c.read(previous / "sources.json", SOURCE)
    dest.mkdir()
    for name, token in meta["files"].items():
        c.require(c.digest(previous / name) == token, "Changed base kit file")
        if name != "permanent_ff.py":
            copy(previous / name, dest / name)
    text = (previous / "permanent_ff.py").read_text()
    text = once(
        text,
        "from permanent_export import coordinates",
        "from three_axis import export as coordinates",
    )
    text = once(
        text, "from permanent_export import render", "from three_axis import export as render"
    )
    (dest / "permanent_ff.py").write_text(text)
    for k in ("moments.py", "export.py", "overlay.py", "mnx_three.h"):
        copy(Path(__file__).with_name(k), dest / "src/three_axis" / k)
    c.require(c.digest(dest / "src/three_axis/export.py") == C2, "Wrong renderer")
    names = ["NH3", "H2O"]
    spec = fixtures.request(2, names)
    top = topology.decode(spec)
    c.save(dest / "inversion/request.json", spec)
    for case, h in (("plane", 0.0), ("up", 0.2), ("down", -0.2), ("saturated", 0.4)):
        c.save(
            dest / "inversion" / (case + ".json"),
            fixtures.geometry(top, names, fixtures.pair(names, h)),
        )
    return c.save(
        dest / "sources.json",
        dict(
            parent=SOURCE,
            spec=moments.SPEC,
            kit=meta["kit"],
            files={
                str(p.relative_to(dest)): c.digest(p)
                for p in sorted(dest.rglob("*"))
                if p.is_file()
            },
            program=c.digest(__file__),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "dest"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    print(stage(args.previous, args.dest))
