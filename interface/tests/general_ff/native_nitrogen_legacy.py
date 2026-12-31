"""Check historical AMOEBA files without the new frame and reject undefined NH2 inputs."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_graph_rebuild as old
import native_nitrogen_axis as audit
from field_response import common as c
from native_tables import frames
from nitrogen_axis import encode
from pyramidal import replay


def alter_xyz(s):
    lines = s.splitlines()
    idx = lines.index("Atoms") + 2
    center = np.asarray(lines[idx].split()[4:], float)
    for site, length in [(1, 1.36), (2, -0.98), (3, 2.5)]:
        fields = lines[idx + site].split()
        lines[idx + site] = " ".join(
            [*fields[:4], *(format(v, ".17g") for v in center + [length, 0.0, 0.0])]
        )
    return "\n".join(lines) + "\n"


def refuse(a):
    folder, _, book = encode.sources(a.study)
    d, files = encode.get(folder, book, "amide-1-6-7-8-r2-on")
    c.require(d["source"][0]["sites"] == [["amide", 0, 1, 2, 3]], "Unrecognized probe mapping")
    header = "multipole-mnx-nh2 1 2 3 4"
    guard = "NH2 needs nonperiodic serial AMOEBA"
    invalid = "Invalid graph-frame references or forbidden multipole components"
    test = [
        ("original", "prm", None, None, "has invalid format"),
        ("polar", "in", "mpole/rspace bond", "mpole/rspace polar/rspace bond", guard),
        ("periodic", "in", "boundary f f f", "boundary p p p", guard),
        (
            "mixed",
            "in",
            "boundary f f f",
            "boundary f p f",
            "requires a fully periodic or fully non-periodic system",
        ),
        ("overflow", "prm", " 0 -0.19754683723050717 ", " 0 1.7 ", invalid),
        ("gamma_x", "prm", " 0 -0.19754683723050717 ", " 0.01 0.02 ", invalid),
        ("repeat", "prm", header, header[:-1] + "3", invalid),
        ("type", "prm", 'N "Site 1" 7', 'C "Site 1" 6', "Wrong NH2 atom or references"),
        ("order", "prm", header, "multipole-mnx-nh2 1 3 2 4", "Wrong NH2 atom or references"),
        ("singular", "data", None, None, "Singular AMOEBA graph frame"),
    ]
    out = {}
    for name, suffix, source, target, diagnostic in test:
        binary = a.original if name == "original" else a.binary
        ready = a.work / ("refused-" + name)
        variant = dict(files)
        filename = "system." + suffix
        if source is not None:
            c.require(variant[filename].count(source) == 1, "Mutable text")
            variant[filename] = variant[filename].replace(source, target)
        if name == "singular":
            variant[filename] = alter_xyz(variant[filename])
        ready.mkdir()
        stamps = audit.write(ready / "src", variant)
        try:
            audit.runner.engine_case(binary, ready / "src", ready / "out", stamps, 1)
        except Exception as exc:
            log = ready / "out/log.lammps"
            r = log.read_text()
            msg = [line for line in r.splitlines() if line.startswith("ERROR")]
            c.require(
                len(msg) == 1 and diagnostic in msg[0] and "Loop time" not in r,
                (name, msg, type(exc).__name__),
            )
            out[name] = dict(reason=msg[0], log=c.digest(log), files=stamps)
        else:
            raise ValueError(("Accepted undefined input", name))
    return out


def prior_frames(a):
    data = c.read(a.suite / "record.json", old.DECKS)["records"]
    engine = c.read(a.previous / "records/engine.json", old.work.ENGINE)["records"]
    fixtures = c.read(a.parent / "evidence/requests.json", old.graph.FIXTURE)["records"]
    c.require(data.keys() == engine.keys(), "Incomplete historical run")
    out = {}
    for tag, case in data.items():
        result, f = old.graph.single(a, tag, case, fixtures[case["tag"]])
        record = engine[tag]
        path = a.ref / tag / "frames.dump"
        c.require(
            c.digest(path) == record["engine"]["dump"]
            and result["converted"] == record["converted"],
            "Changed input",
        )
        force = frames.single_dump(path, ("id", "x", "y", "z", *frames.FORCE), len(f), step=0)[
            :, 4:
        ]
        delta = old.peak(force - (f[::-1] if case["change"] else f))
        e = old.peak(np.subtract(result["terms"], record["terms"]))
        c.require(max(delta, e) < 1.0e-10, ("Regression", tag, delta, e))
        out[tag] = dict(dump=result["engine"]["dump"], force=delta, energy=e)
        if len(out) % 20 == 0:
            print("old", len(out))
    return out


def ordinary(a):
    root, _, inputs = encode.sources(a.study)
    known = c.read(a.study / "records/native.json", replay.NATIVE)["results"]
    out = {}
    for name, stamp in inputs.items():
        path = root / name
        d = c.read(path / "deck.json", stamp)
        with tempfile.TemporaryDirectory(dir=a.work) as folder:
            _, meta = audit.runner.engine_case(
                a.binary, path, Path(folder) / "output", d["files"], 1
            )
        c.require(
            meta["dump"] == known[name]["proof"]["dump"], ("Changed standard input", name)
        )
        out[name] = meta["dump"]
        if len(out) % 100 == 0:
            print("ordinary", len(out))
    return out


def run(a):
    torch.set_num_threads(1)
    a.binary = audit.engine(a.build)
    c.require(c.digest(a.original) == audit.audit.BINARY, "No stock control")
    a.work.mkdir()
    bad = refuse(a)
    print("rejected", len(bad))
    normal = ordinary(a)
    earlier = prior_frames(a)
    print(len(earlier), len(normal))
    print(
        c.save(
            a.work / "record.json",
            dict(
                binary=audit.BINARY,
                program=c.digest(__file__),
                rejected=bad,
                standard=normal,
                prior=earlier,
                worst={k: max(r[k] for r in earlier.values()) for k in ("energy", "force")},
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "previous", "parent", "build", "original", "suite", "ref", "work"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
