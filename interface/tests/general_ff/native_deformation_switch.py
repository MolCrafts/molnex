"""Exercise the explicit AMOEBA switch and rejection of unsupported LAMMPS tables."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from deformation_native import example, export, overlay
from field_response import common as c

BUILD = "0b80da6b640c5883d25a49ba304a6736d728d929162c6ffeb521037ad123a70d"
BINARY = "2d6d4b19d61f01e8910cf679476156bc34e8ee95bb0d027386e3f05d2b33f605"
EXAMPLES = "84aec15c8fa53b6ff35f0647695de06f7476a1124916eb6296decd4ebd5dacfc"


def verified(build, root):
    info = c.read(build / "build.json", BUILD)
    exe = build / "lmp"
    c.require(
        info["binary"] == BINARY == c.digest(exe)
        and info["header"] == c.digest(overlay.HEADER)
        and info["source"] == c.digest(overlay.__file__)
        and all(c.digest(build / "overlay" / k) == v for k, v in info["overlay"].items()),
        "Changed private engine",
    )
    samples = c.read(root / "examples.json", EXAMPLES)
    c.require(
        samples["program"] == c.digest(example.__file__)
        and samples["inputs"] == c.digest(root / "poses.json")
        and all(
            v["tables"]["program"] == c.digest(export.__file__) for v in samples["results"].values()
        ),
        "Changed example",
    )
    return exe, samples


def run(a):
    exe, book = verified(a.build, a.example)
    path = a.example / "rank2/deck_all"
    files = {k: (path / k).read_text() for k in book["results"]["2"]["decks"]["all"]["files"]}
    changes = [
        ("valid", exe, None, None, None),
        ("old", a.old, None, None, "Illegal pair_style command"),
        ("no_mode", exe, "mpole/mnx129", "mpole/rspace", "MNX mode and table disagree"),
        (
            "double",
            exe,
            "mpole/mnx129 bond",
            "mpole/mnx129 polar/rspace bond",
            "Unsupported MNX permanent configuration",
        ),
        ("bond_section", exe, "d2_mnx_bonds 12", "d2_lost 12", "Incomplete MNX deformation table"),
        ("version", exe, "1 129 1 1 ", "1 128 1 1 ", "Invalid MNX deformation table"),
        ("missing", exe, "d2_mnx_deform 12", "d2_other_name 12", "MNX mode and table disagree"),
        ("mismatched", exe, "1 129 1 1 ", "1 129 1 2 ", "Invalid MNX deformation table"),
    ]
    records = {}
    for label, bin, old, new, err in changes:
        d = a.dest / label
        d.mkdir(parents=True)
        count = 0
        for k, v in files.items():
            if old:
                count += v.count(old)
                v = v.replace(old, new)
            (d / k).write_text(v)
        c.require(not old or count == 1, "Ambiguous edit")
        p = subprocess.run(
            [bin, "-in", "system.in"],
            cwd=d,
            capture_output=True,
            timeout=45,
            text=True,
            check=False,
        )
        log = p.stdout + p.stderr
        (d / "output.txt").write_text(log)
        print(
            label, p.returncode, [line for line in log.splitlines() if "ERROR" in line], flush=True
        )
        c.require(
            (p.returncode == 0 and "Loop time of" in log and "ERROR" not in log)
            if not err
            else (p.returncode > 0 and err in log),
            "Unexpected engine response",
        )
        records[label] = dict(status=p.returncode, log=c.digest(d / "output.txt"))
    print(
        c.save(
            a.dest / "switch.json",
            dict(binary=BINARY, program=c.digest(__file__), old=c.digest(a.old), results=records),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("build", "example", "old", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
