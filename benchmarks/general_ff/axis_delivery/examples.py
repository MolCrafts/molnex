"""Make the small neutral examples from single-point fixtures. No QM data."""

from __future__ import annotations

import argparse
from pathlib import Path

from compiled_cluster import fixtures
from nonbonded.identity import digest, save

SPEC = "abe68e05ea78af07f94345a719a585f0a44f4f32e6dd5aafc48517b8dbf50154"


def config(group, rank=2, pol=False, short="off", penetrate=True):
    return dict(
        molecules=group,
        permanent_rank=rank,
        polarization=pol,
        short_range=short,
        penetration=penetrate,
        profile="gas16",
        steps=0,
    )


def build(root, earlier):
    if digest(root / "evidence/spec.md") != SPEC:
        raise ValueError("Changed local axis delivery protocol")
    groups, _ = fixtures.groups(earlier)
    out = {}
    for label, group in groups.items():
        out[label] = save(root / f"requests/{label}.json", config(group))
    print(
        save(
            root / "evidence/examples.json",
            dict(spec=SPEC, examples=out, source=digest(fixtures.__file__)),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("earlier", type=Path)
    build(**vars(p.parse_args()))
