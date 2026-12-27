"""Exercise the public CLI from a standalone tree and record actual weight accesses."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

SOURCE = "19efc31f43b0b65d4e4850d7b343e5ec70ce347380c1fdbd2f4d6788b3164707"


def run(a):
    sys.path.insert(0, str(a.stage))
    import permanent_ff as cli

    cli.setup()
    from field_response import common as c
    from permanent_export import topology

    meta = c.read(a.stage / "sources.json", SOURCE)
    c.require(
        all(c.digest(a.stage / k) == v for k, v in meta["files"].items())
        and all(Path(m.__file__).resolve().is_relative_to(a.stage) for m in [cli, c, topology]),
        "Imported outside the package",
    )
    a.dest.mkdir()
    opened = set()

    def track(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0]))
            if path.suffix == ".pt" or path.name in (
                "manifest.sha256",
                "manifest.json",
                "nh2.json",
            ):
                opened.add(path.absolute())

    sys.addaudithook(track)

    def execute(*args):
        opened.clear()
        result = cli.execute(cli.parse(list(map(str, args))))
        return result, set(opened)

    output = {}
    example = a.stage / "examples"
    for spec in sorted(example.glob("rank*.json")):
        tag = spec.stem
        request = topology.load(spec)
        rank = request["permanent_rank"]
        extra = request["nh2"]
        base = a.dest / tag
        base.mkdir()
        args = ("--request", spec, "--kit", a.kit)
        plan, access = execute(*args, "--plan")
        c.require(access == {a.kit / "weights/b8m/manifest.json"}, "Plan opened tensors")
        selected = set(plan["files"])
        expected = {
            "b8m/manifest.json",
            "b8m/manifest.sha256",
            "b8m/shared.pt",
            "b8m/charge.pt",
            *{f"b8m/z{i}.pt" for i in (1, 6, 7, 8)},
        }
        if rank > 0:
            expected.update({"b8m/local.pt", "b8m/dipole.pt"})
        if rank == 2:
            expected.add("b8m/quadrupole.pt")
        if extra:
            expected.add("nh2.json")
        c.require(selected == expected, "Plan has disabled weights")
        with tempfile.TemporaryDirectory(dir=a.dest) as tmp:
            cut = Path(tmp) / "selected"
            plan2, files = execute(*args, "--slice", cut)
            allowed = {cut / name for name in expected}
            original = {
                (a.stage if name == "nh2.json" else a.kit) / "weights" / name for name in expected
            }
            # Output is built atomically beside the final path and then renamed.
            staged = {p.relative_to(tmp).parts[:2] for p in files if p.is_relative_to(tmp)}
            c.require(
                len(staged) == 1 and next(iter(staged))[-1] == "output", "Missing staging directory"
            )
            scratch = Path(tmp).joinpath(*next(iter(staged)))
            files = {
                cut / p.relative_to(scratch) if p.is_relative_to(scratch) else p for p in files
            }
            c.require(
                plan == plan2
                and files == allowed | original
                and {v for v in cut.rglob("*") if v.is_file()}
                == allowed | {cut / "selection.json"},
                ("Subnetwork copy accessed wrong files", files ^ (allowed | original)),
            )
            summary, used = execute("--request", spec, "--weights", cut, "--tables", base / "table")
            c.require(
                used == allowed
                and summary["graph_evaluations_this_call"] == 2
                and not summary["network_calls_per_step"],
                ("Unpruned read", used ^ allowed),
            )
        c.require(not cut.exists(), "Subset was not removed")
        exports = {}
        for engine in ("stock", "graph"):
            for case in ("bent", "plane", "inverted", "copies"):
                dest = base / (engine + "-" + case)
                args2 = ("--geometry", example / (case + ".json"), "--engine", engine)
                report, used = execute("--from-tables", base / "table", *args2, "--out", dest)
                c.require(
                    not used
                    and report["graph_evaluations_this_call"] == 0
                    and report["parameters"] == summary["parameters"]
                    and report["instances"] == (3 if case == "copies" else 2),
                    "Assembly touched the model",
                )
                deck = topology.load(dest / "deck.json")
                if case == "copies":
                    c.require(
                        deck["instances"][-1]["input_row_to_lammps_id"] == list(range(17, 10, -1)),
                        "Lost input map",
                    )
                if engine == "graph" and case == "copies":
                    clean, used = execute(*args, *args2, "--out", base / "direct")
                    c.require(
                        used == original
                        and clean["graph_evaluations_this_call"] == 2
                        and clean["parameters"] == summary["parameters"]
                        and c.digest(dest / "deck.json") == c.digest(base / "direct/deck.json"),
                        "Two-stage output differs from direct CLI",
                    )
                exports[dest.name] = c.digest(dest / "deck.json")
        output[tag] = dict(
            plan=plan, summary=summary, exports=exports, unused_reads=[], render_reads=[]
        )
        print(tag, plan["r1_parameters"], len(exports))
    c.require(len(output) == 5, "Missing switch combinations")
    print(
        c.save(
            a.dest / "record.json", dict(program=c.digest(__file__), source=SOURCE, results=output)
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "stage", "dest"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
