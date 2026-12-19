"""Incremental, out-of-tree static rebuild using the official Ninja compilation and link flags."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
from pathlib import Path

from deformation_native import overlay as patch
from field_response import common as c
from graph_frame.build import command

ORIGINAL = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"


def build(stock, work):
    archives = ("lmp", "liblammps.a")
    initial = {k: c.digest(stock / k) for k in archives}
    c.require(initial["lmp"] == ORIGINAL and (stock / "build.ninja").is_file(), "Wrong CPU build")
    lines = subprocess.check_output(
        ["ninja", "-t", "commands", "lmp"], text=True, cwd=stock
    ).splitlines()
    commands = {}
    for name in patch.SOURCES:
        (one,) = [s for s in lines if s.endswith("/" + name) and " -c " in s]
        cmd = shlex.split(one)
        path = Path(cmd[-1])
        obj = stock / cmd[cmd.index("-o") + 1]
        c.require(path.is_absolute() and obj.name == name + ".o", "Unexpected compile path")
        commands[name] = (path.parent, cmd[: cmd.index("-MD")], obj)
    (src,) = {r[0] for r in commands.values()}
    work.mkdir()
    directory = work / "overlay"
    patch.overlay(src, directory)
    objects = []
    for name, (_, opts, old) in commands.items():
        obj = work / old.name
        command(
            [
                *opts,
                f"-ffile-prefix-map={directory}=mnx-deformation",
                "-c",
                directory / name,
                "-o",
                obj,
            ],
            stock,
        )
        c.require(c.digest(obj) != c.digest(old), "Missing new object")
        objects.append(obj)
    library = work / "liblammps.a"
    shutil.copyfile(stock / library.name, library)
    command(["ar", "rD", library, *objects], work)
    link = shlex.split(lines[-1])
    c.require(
        link[:2] == [":", "&&"]
        and link[-2:] == ["&&", ":"]
        and link[link.index("-o") + 1] == "lmp"
        and link.count("liblammps.a") == 1,
        "Unexpected linker",
    )
    command(
        [
            work / s if s in archives else s
            for s in link[2:-2]
            if not s.startswith("-Wl,--dependency-file=")
        ],
        stock,
    )
    c.require(all(c.digest(stock / k) == v for k, v in initial.items()), "Stock binary changed")
    final = c.digest(work / "lmp")
    c.require(final != ORIGINAL, "Identical build")
    return dict(
        spec=patch.SPEC,
        original=initial,
        binary=final,
        source=c.digest(patch.__file__),
        header=c.digest(patch.HEADER),
        program=c.digest(__file__),
        objects={p.name: c.digest(p) for p in objects},
        overlay={p.name: c.digest(p) for p in directory.iterdir()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock", type=Path)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    meta = build(a.stock.resolve(), a.work.resolve())
    print(meta["binary"], c.save(a.work / "build.json", meta))
