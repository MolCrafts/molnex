"""Exercise rank-one physical slicing and strict native axes from the unpacked CPU package."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

from exercise import FIXTURES, checked, load, sha

LINE = "8d64e04f2452f73d2510a8a0af07926d57247db6770a3d976c2a45dfe2009ad1"
CODE = "b8e23d71d15e2c67b047734fbb9067b963aba5bbb20adbbdd867261c274aac91"


def run(kit, root, work, linear, pin, part):
    fixtures = root / "records/fixtures.json"
    checked(
        sha(fixtures) == FIXTURES and sha(kit / "SHA256SUMS") == pin and sha(linear) == LINE,
        "Wrong inputs",
    )
    checked(sha(kit / "src/offline/graph_axes.py") == CODE, "Unvalidated release")
    spec = importlib.util.spec_from_file_location("ff", kit / "ff.py")
    ff = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ff)

    def command(args):
        sys.argv = [str(kit / "ff.py"), *map(str, args)]
        text = io.StringIO()
        try:
            with contextlib.redirect_stdout(text):
                ff.main()
        finally:
            sys.path = list(dict.fromkeys(sys.path))
        return json.loads(text.getvalue())

    work.mkdir(parents=True, exist_ok=True)
    document = work / f"part{part}.json"
    checked(not document.exists(), "Prior record")
    examples = {
        n: r["molecules"] for n, r in load(fixtures)["cases"].items() if n.startswith("dev")
    }
    examples["linear"] = load(linear)["molecules"]
    records = {}
    for i, (name, group) in enumerate(sorted(examples.items())):
        if i % 3 != part:
            continue
        dest = work / name
        dest.mkdir()
        request = dict(molecules=group, profile="gas16", steps=0, permanent_rank=1)
        source = dest / "request.json"
        source.write_text(json.dumps(request, allow_nan=False))
        args = ["electrostatics", source]
        plan = command([*args, "--plan"])
        # In the two representative PAIR cases and water+CO2, recompile the
        # same request from a physically selected subset with curve splitting.
        for compact in (False, True) if name in ("dev00", "dev12", "linear") else (False,):
            out = dest / ("compact" if compact else "deck")
            flags = ["--axes", ("auto" if compact else "graph")]
            if compact:
                subset = dest / "subset"
                command([*args, "--slice", subset])
                actual = {
                    f.relative_to(subset).as_posix(): sha(f)
                    for f in subset.rglob("*")
                    if f.is_file()
                }
                checked(plan["files"] == actual, "Incorrect physical slice")
                flags += ["--compact", "--weights", subset]
            report = command([*args, *flags, "--out", out])
            checked(
                report == load(out / "inference.json") and report["files"] == plan["files"],
                "Unmatched plan",
            )
            audit = report["axes"]
            checked(
                audit["graph_sites"] == audit["atoms"]
                and not audit["projected"]
                and audit["implementation"] == CODE
                and not report["graph_calls_per_step"]
                and not any(k.startswith(("78A/", "60A/", "65A/")) for k in report["files"]),
                "Unexpected rank or weights",
            )
            params = load(out / "parameters.json")
            checked(
                all(len(co) == 2 for row in params["molecules"].values() for co in row["coeff"]),
                "Higher moment present",
            )
            key = name + ("-compact" if compact else "")
            records[key] = dict(
                path=out.relative_to(work).as_posix(),
                inference=sha(out / "inference.json"),
                reduced=audit["reduced"],
                request=sha(source),
            )
            print(key, len(audit["reduced"]))
    for module in ("rank_coulomb.selection", "offline.graph_axes"):
        checked(
            Path(sys.modules[module].__file__).resolve().is_relative_to(kit.resolve()),
            "Imported live source",
        )
    document.write_text(
        json.dumps(
            dict(
                code=sha(Path(__file__)),
                kit=pin,
                source=FIXTURES,
                line=LINE,
                part=part,
                records=records,
            ),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    print(sha(document))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "work", "linear"):
        p.add_argument(name, type=Path)
    p.add_argument("pin")
    p.add_argument("part", type=int, choices=range(3))
    run(**vars(p.parse_args()))
