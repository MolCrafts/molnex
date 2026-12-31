"""Exercise the packaged CLI without imports from the source tree."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

STAGE = "26b5018b79f3bc3c5fcc206bd60aca024a4f88a56e3ea8830aae62dddd513b0b"
PREVIOUS = "d88f4f4937dd2b80744cfb4622ecafe9eca5e31ae1433779a8f9559628e62e73"


def run(a):
    sys.path.insert(0, str(a.stage))
    import permanent_ff as cli

    cli.setup()
    from field_response import common as c
    from three_axis import export

    verify = c.read(a.stage / "sources.json", STAGE)
    c.require(
        all(c.digest(a.stage / k) == v for k, v in verify["files"].items())
        and all(Path(m.__file__).resolve().is_relative_to(a.stage) for m in [cli, c, export]),
        "Unexpected source",
    )
    opened = set()

    def track(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0]))
            if path.suffix == ".pt" or path.name in (
                "nh2.json",
                "manifest.json",
                "manifest.sha256",
            ):
                opened.add(path.absolute())

    sys.addaudithook(track)

    def call(*args):
        opened.clear()
        d = cli.execute(cli.parse(list(map(str, args))))
        if "--from-tables" in args:
            c.require(not opened and d["graph_evaluations_this_call"] == 0, "Model called twice")
        return d

    a.dest.mkdir()
    history = c.read(a.previous / "record.json", PREVIOUS)
    count = 0
    with tempfile.TemporaryDirectory(dir=a.dest) as tmp:
        for tag, r in history["results"].items():
            for name, stamp in r["exports"].items():
                mode, case = name.split("-")
                out = Path(tmp) / tag / name
                d = call(
                    "--from-tables",
                    a.previous / tag / "table",
                    "--engine",
                    mode,
                    "--geometry",
                    a.stage / "examples" / (case + ".json"),
                    "--out",
                    out,
                )
                c.require(
                    c.digest(out / "deck.json") == stamp
                    and d["parameters"] == r["summary"]["parameters"],
                    "Unrelated branch changed",
                )
                count += 1
    c.require(count == 40, "Incomplete exported example regression")
    records = {}
    request = a.stage / "inversion/request.json"
    initial = ("--request", request, "--kit", a.kit)
    plan = call(*initial, "--plan")
    c.require(
        plan["elements"] == [1, 7, 8]
        and plan["extra_parameters"] == 0
        and not {"nh2.json", "b8m/cloud.pt", "b8m/effective.pt"}.intersection(plan["files"]),
        "Unrequested head",
    )
    with tempfile.TemporaryDirectory(dir=a.dest) as tmp:
        cut = Path(tmp) / "weights"
        call(*initial, "--slice", cut)
        out = call("--request", request, "--weights", cut, "--tables", a.dest / "table")
        c.require(
            opened == {cut / p for p in plan["files"]} and out["graph_evaluations_this_call"] == 2,
            "Incorrect subnetwork",
        )
    c.require(not cut.exists(), "Cut still exists")
    for case in ("down", "plane", "up", "saturated"):
        args = ("--geometry", a.stage / "inversion" / (case + ".json"))
        for mode in ("graph", "stock"):
            name = mode + "-" + case
            directory = a.dest / name
            d = call("--from-tables", a.dest / "table", *args, "--engine", mode, "--out", directory)
            c.require(
                d["parameters"] == out["parameters"]
                and d["requires_extension"] == (mode == "graph"),
                "Lost activation",
            )
            deck = c.read(directory / "deck.json")
            c.require(
                deck["three_atom_ids"] == [1] and deck["frame_rule"] == export.TAG,
                "Wrong frame selection",
            )
            records[name] = dict(
                deck=c.digest(directory / "deck.json"), prm=deck["files"]["system.prm"]
            )
            if name == "graph-plane":
                direct = call(*initial, *args, "--engine", mode, "--out", a.dest / "direct")
                c.require(
                    direct["parameters"] == out["parameters"]
                    and c.digest(a.dest / "direct/deck.json") == records[name]["deck"],
                    "Direct output changed",
                )
    c.require(
        len({v["prm"] for k, v in records.items() if k.startswith("graph")}) == 1,
        "Recomputed parameter",
    )
    print(count, len(records), plan["r1_parameters"])
    print(
        c.save(
            a.dest / "record.json",
            dict(
                source=STAGE,
                previous=PREVIOUS,
                unchanged=count,
                program=c.digest(__file__),
                parameters=out["parameters"],
                selection=plan,
                records=records,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("stage", "kit", "previous", "dest"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
