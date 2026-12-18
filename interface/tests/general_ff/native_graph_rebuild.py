"""Exercise the clean source-only LAMMPS build using re-exported, geometry-checked decks."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_graph_frame as graph
import native_graph_work as work
from field_response import common as c
from graph_frame import convert
from native_rank.validation import peak
from native_tables import frames
from offline import outputs
from split_readout.kernel import checked

BUILD = "aac7406d1b57a722d6ca9ad59d07ba222f8d6d6ba22c934298e035f6fc530f59"
DECKS = "9782aeebeef9397bf056e40b41f04b24cc5a0878d954ca7a8fbb41b440ef26af"
DELIVERY = "cd03a7629232e54efedbf7490d808362556920e67462552b314a67340d3a4ce0"


def run(a):
    torch.set_num_threads(1)
    source = c.read(a.parent / "records/distribution.json", DELIVERY)
    engine = c.read(a.root / "records/engine.json", work.ENGINE)
    records = c.read(a.suite / "record.json", DECKS)
    fixtures = c.read(a.parent / "evidence/requests.json", graph.FIXTURE)["records"]
    checked(
        c.digest(a.binary) == BUILD
        and source["observable"]["bound_decks"] == DECKS
        and source["graph"]["engine"] == work.ENGINE
        and records["fixture"] == graph.FIXTURE
        and records["records"].keys() == engine["records"].keys()
        and c.digest(a.dist / "isolated/graph/lmp") == graph.NATIVE
        and c.digest(a.dist / "graph/convert.py") == c.digest(convert.__file__),
        "Unexpected clean build",
    )
    for package, folder in (
        ("general-ff-isolated-j", "addon-J"),
        ("general-ff-graph-frames", "graph"),
    ):
        expected = source["files"][package]["manifest"]
        sums = a.dist / folder / "SHA256SUMS"
        checked(c.digest(sums) == expected, "Different archive")
        for line in sums.read_text().splitlines():
            h, file = line.split("  ")
            checked(c.digest(sums.parent / file) == h, "Archive file mismatch")
    a.work.mkdir()
    # The demo is produced by the CLI from the extracted archive.
    demo = engine["records"]["J-dev-2599"]
    checked(
        c.digest(a.dist / "original/inference.json") == demo["source"]
        and c.digest(a.dist / "converted/inference.json") == demo["converted"],
        "Wrong CLI export",
    )
    with tempfile.TemporaryDirectory(dir=a.work) as tmp:
        folder = Path(tmp) / "compact"
        outputs.compact(a.dist / "converted", folder)
        example = work.case(folder, a.binary, a.work / "example")
    checked(
        all(0 <= v < 1.0e-4 for k, v in example["error"].items() if k != "change"),
        "Demo failed",
    )
    out = {}
    for tag, case in records["records"].items():
        result, f = graph.single(a, tag, case, fixtures[case["tag"]])
        old = engine["records"][tag]
        previous = a.ref / tag / "frames.dump"
        checked(
            c.digest(previous) == old["engine"]["dump"]
            and result["converted"] == old["converted"],
            "Different graph input",
        )
        force = frames.single_dump(
            previous, ("id", "x", "y", "z", *frames.FORCE), len(f), step=0
        )[:, 4:]
        delta = peak(force - (f[::-1] if case["change"] else f))
        terms = peak(np.subtract(result["terms"], old["terms"]))
        checked(delta < 1.0e-5 and terms < 1.0e-5, (tag, delta, terms))
        out[tag] = dict(result, force_delta=delta, terms_delta=terms)
        if len(out) % 15 == 0:
            print(len(out), tag, delta)
    summary = dict(
        count=len(out),
        force=max(d["error"]["force"] for d in out.values()),
        force_delta=max(d["force_delta"] for d in out.values()),
        terms_delta=max(d["terms_delta"] for d in out.values()),
        energy=max(d["error"]["energy"] for d in out.values()),
    )
    print(summary)
    print(
        c.save(
            a.root / "records/rebuild.json",
            dict(
                binary=BUILD,
                records=out,
                summary=summary,
                demo=example,
                program=c.digest(__file__),
                source=DELIVERY,
                original=work.ENGINE,
                bound=DECKS,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "suite", "binary", "dist", "ref", "work"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
