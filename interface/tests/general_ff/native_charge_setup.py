"""Isolate the data and charge read interval from launcher and solver initialization."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import tempfile
from pathlib import Path

import numpy as np

from bulk_md import digest
from native_cloud import execute
from native_conditioned import SOURCES, checked_deck
from native_medium import checked_engine


def script(decks, order):
    text = []
    for i, mode in enumerate(order):
        before, sep, after = decks[mode].partition("fix hold all nve")
        if not sep or before.count("read_data system.data") != 1:
            raise ValueError("Incomplete deck")
        data = "bound.data" if mode == "direct" else "system.data"
        before = before.replace("read_data system.data", "variable start timer\nread_data " + data)
        tag = 'print "MNX ' + str(i) + " " + mode + ' $(v_end-v_start:%.12g)"\n'
        text.append(
            "clear\n"
            + before
            + "variable end timer\n"
            + tag
            + sep
            + after.replace("out.dump", f"{i}.dump")
        )
    return "".join(text)


def run(a):
    results = a.root / "results"
    ref = json.loads((results / "startup.json").read_bytes())
    engine = a.engine.resolve()
    checked_engine(engine)
    inc, marker = checked_deck(a.box, results / "reference-box")
    decks = {k: (a.root / "native" / k / "in.compare").read_text() for k in ("include", "direct")}
    if (
        marker != ref["include"]
        or decks["include"].replace("include charges.in\n", "") != decks["direct"]
    ):
        raise ValueError("Settings or charges changed")
    order = ["direct", "include"] + [mode for pair in ref["order"] for mode in pair]
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for file, h in SOURCES.items():
            shutil.copyfile(a.box / file, tmp / file)
            if digest(tmp / file) != h:
                raise ValueError("Original system changed")
        shutil.copyfile(inc, tmp / "charges.in")
        shutil.copyfile(results / "system.data", tmp / "bound.data")
        if digest(tmp / "bound.data") != ref["bound"] or digest(tmp / "charges.in") != marker:
            raise ValueError("Wrong template")
        deck = script(decks, order)
        (tmp / "in.setup").write_text(deck)
        output = execute(tmp, engine, a.library_path, "in.setup", tmp)
        matches = re.findall(
            r"^MNX (\d+) (direct|include) ([\d.eE+-]+)$", output, flags=re.MULTILINE
        )
        times = {k: [] for k in decks}
        warm = {}
        for i, (name, (record, mode, v)) in enumerate(zip(order, matches, strict=True)):
            if (
                mode != name
                or i != int(record)
                or not np.isfinite(float(v))
                or float(v) <= 0
                or digest(tmp / f"{i}.dump") != ref["dump"]
            ):
                raise ValueError("Unexpected timer or numerical result")
            if i >= 2:
                times[name].append(float(v))
            else:
                warm[name] = float(v)
        medians = {k: statistics.median(v) for k, v in times.items()}
        proof = dict(
            process=digest(results / "startup.json"),
            dump=ref["dump"],
            order=order,
            warmup_s=warm,
            times_s=times,
            median_s=medians,
            ratio=medians["include"] / medians["direct"],
            script=digest(tmp / "in.setup"),
        )
        (results / "setup.json").write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
        (results / "in.setup").write_text(deck)
        print(medians, proof["ratio"], times)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "box", "engine"):
        p.add_argument(k, type=Path)
    p.add_argument("--library-path")
    run(p.parse_args())
