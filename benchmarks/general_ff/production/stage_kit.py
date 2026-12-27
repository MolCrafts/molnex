"""Stage a separate, manifest-pinned R1 exporter without modifying the earlier kits."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from medium.validate_reference import checked, digest, read
from production.control import STRUCTURE
from production.freeze import ORIGINAL, TRIAL
from train import save_json

SUMS18 = "e393078bc39da1122c93994883f2e2738188bc31f4a9c13265295718f21b43e9"
SUMS19 = "ee84b9a4db1f587c2f161bafb551ae4f9a98699dc4e826d8562551ec942fda55"
MANIFEST18 = "f66d19545377b842c7613506c39c506950915bcabb87c4c3d4615696128f3298"


def catalogue(source, expected):
    file = checked(source / "SHA256SUMS", expected)
    names = {}
    for line in file.read_text().splitlines():
        stamp, name = line.split("  ", 1)
        if name in names or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid base archive")
        names[name] = stamp
    return names


def prepare(root, old, adapter, kit, *, pilot=False):
    if kit.exists():
        raise FileExistsError(kit)
    base = catalogue(old, SUMS18)
    add = catalogue(adapter, SUMS19)
    frozen = read(root / "analysis/frozen.json")
    stamp = frozen["manifest"]
    weights = root / "shards/b8m"
    manifest = read(checked(weights / "manifest.json", stamp))
    if (
        manifest["source"] != frozen["source"]
        or manifest["key"] != frozen["key"]
        or manifest["parameters"] != 37689356
        or len(manifest["files"]) != 19
        or (weights / "manifest.sha256").read_text().split()[0] != stamp
    ):
        raise ValueError("Unverified model release")
    if pilot:
        if stamp != MANIFEST18 or frozen["source"] != ORIGINAL or manifest["step"] != 36920:
            raise ValueError("Pilot integration test requires experiment 18")
    elif (
        stamp == MANIFEST18
        or frozen["source"] == ORIGINAL
        or frozen["trial"] != TRIAL
        or manifest["step"] != frozen["step"]
        or frozen["step"] != 110760
        or not frozen["replay"]["terminal_verified"]
        or frozen["architecture"] != STRUCTURE
    ):
        raise ValueError("R1 requires the terminal checkpoint")
    kit.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=kit.parent) as tmp:
        folder = Path(tmp) / "package"

        def put(path, source):
            dst = folder / path
            if dst.exists() or source.is_symlink():
                raise ValueError("Duplicate path or non-regular input")
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, dst)

        for path, h in base.items():
            if path.startswith(("src/", "examples/", "interface/")) or path in {
                "weights/response.pt",
                "LICENSE",
                "check_examples.py",
                "proof/catalogue.json",
            }:
                put(path, checked(old / path, h))
        for path in (
            "src/bind_charges.py",
            "examples/box-types.json",
            "interface/tests/general_ff/test_bind_charges.py",
        ):
            put(path, checked(adapter / path, add[path]))
        for name, data in manifest["files"].items():
            if Path(name).name != name or not name.endswith(".pt"):
                raise ValueError("Invalid shard filename")
            put("weights/b8m/" + name, checked(weights / name, data["sha256"]))
        for name in ("manifest.json", "manifest.sha256"):
            put("weights/b8m/" + name, weights / name)
        source = folder / "src/export_system.py"
        body = source.read_text()
        if body.count(MANIFEST18) != 1:
            raise ValueError("Changed exporter manifest pin")
        source.write_text(body.replace(MANIFEST18, stamp))
        save_json(
            dict(
                name="B8-M pilot integration" if pilot else "B8-M-R1",
                pilot_test=pilot,
                architecture=STRUCTURE,
                source=frozen["source"],
                manifest=stamp,
                step=manifest["step"],
                key=manifest["key"],
                exporter=digest(source),
                templates=SUMS18,
                binding_tools=SUMS19,
                geometry_adapter=False,
                auxiliary_response=base["weights/response.pt"],
            ),
            folder / "proof/release.json",
        )
        folder.rename(kit)
    print("staged", stamp, manifest["step"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "geometry", "kit"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot-test", action="store_true")
    a = p.parse_args()
    prepare(a.root, a.previous, a.geometry, a.kit, pilot=a.pilot_test)
