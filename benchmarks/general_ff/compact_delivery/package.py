"""Assemble the small offline kit from an explicit, versioned list of files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = "c7f78406bdc16eccf3e8a6c72497e6ba31af9ccf86cf7b0260f11d0180fbd438"
POSES = "aef099ef534ab69deae9be0efc86408be22572d4ffcc8f8f66da3377886c1603"
SOURCES = "0a7c00943e5956525c915c35257f070610d969d5465ff285faf35a51d1abc14a"
INDEX = "5b068d596778fdb1d4bb74cf24a6b8dfc30eeb42e03f42b25522bec020b75ab4"


def checked(path, expected=None):
    blob = path.read_bytes()
    if expected is not None and hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError("Changed source " + path.name)
    return blob


def stage(old, fitted, demo, poses, dest):
    dest.mkdir(parents=True)

    def add(rel, src, expected=None):
        out = dest / rel
        if out.exists() or not out.resolve().is_relative_to(dest.resolve()):
            raise ValueError("Unexpected destination")
        out.parent.mkdir(parents=True, exist_ok=True)
        blob = checked(src, expected)
        out.write_bytes(blob)

    for k, v in json.loads(checked(HERE / "sources.json", SOURCES)).items():
        add("src/" + k, HERE.parent / k, v)
    add("compact_ff.py", HERE / "compact_ff.py")
    from compact_delivery import parts

    add(
        "src/compact_parts.py",
        HERE / "parts.py",
        "cca9c664f55e19b410a1dd6cac849e090a3c824346eddd8f25a9bc31aaf29504",
    )
    if parts.package(dest / "weights", old, fitted) != INDEX:
        raise ValueError("Changed array files")
    add("examples/poses.json", poses, POSES)
    book = json.loads(checked(demo / "examples.json", DEMO))
    for profile, row in book["entries"].items():
        path = demo / profile
        base = Path("examples") / profile
        params = "table/parameters.json"
        add(base / params, path / params, row["table"])
        for key in ("table/parameters.sha256", "topology.json"):
            add(base / key, path / key)
        for branch, stamps in row["decks"].items():
            for name, h in stamps.items():
                add(base / branch / name, path / branch / name, h)
    print(len(book["entries"]), "profiles")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "fitted", "demo", "poses", "dest"):
        p.add_argument(name, type=Path)
    stage(**vars(p.parse_args()))
