"""Static engine probes for new flexible topologies. No time integration."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import run_with_molpy
from native_flexible.contract import SERIAL
from native_torsion import export, fixtures
from nonbonded.identity import digest, read


def main(a):
    if digest(a.engine) != SERIAL or digest(a.root / "evidence/spec.md") != export.SPEC:
        raise ValueError("Wrong native installation or contract")
    print(fixtures.host(a.host))
    torch.set_num_threads(1)
    requests = {name: fixtures.sample(name, a.mode, omit=a.omit) for name in fixtures.ORGANIC}
    for name, r in requests.items():
        plan = export.execute(a.weights, r)
        print(
            name, plan["arm"], plan["elements"], len(r["harmonic"][name]["dihedrals"]), flush=True
        )
    for name in a.names:
        path = a.dest / name / "input"
        h = export.execute(a.weights, requests[name], path, quick=a.quick)
        d = read(path / "deck.json", h["deck"])
        if d["steps"] or d["network_calls_per_step"] or h["graphs"] != 2:
            raise ValueError("Not a single point or wrong graph count")
        print(name, d["curves"], d["dihedrals"], d.get("curve_test"), flush=True)
        run_with_molpy.run(path, path.parent / "engine", str(a.engine))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "weights", "host", "engine", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("names", choices=tuple(fixtures.ORGANIC), nargs="+")
    p.add_argument("--mode", default="P2", choices=tuple(fixtures.stars.PROFILES))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--omit", action="store_true")
    main(p.parse_args())
