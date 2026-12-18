"""Compare native NH2 amplitudes with the graph energy, including derivatives at internal sites."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_angle_release as runner
import native_pyramidal as audit
import native_short_range as reader
from field_response import common as c
from native_rank.validation import peak
from nitrogen_axis import encode, overlay
from pyramidal import replay

BUILD = "043cfc52825e61043448c8c55dccbb9e9009a882b5d863e5a60477a8652820dc"
BINARY = "73323357bb1b6785386dcff393e30c434e80477ba83d558c457aa34969c00e88"


def engine(path):
    proof = c.read(path / "build.json", BUILD)
    exe = path / "lmp"
    c.require(
        proof["spec"] == overlay.SPEC
        and c.digest(exe) == proof["binary"] == BINARY
        and proof["source"] == c.digest(overlay.__file__)
        and proof["header"] == c.digest(overlay.HEADER)
        and all(c.digest(path / "overlay" / name) == v for name, v in proof["overlay"].items()),
        "Wrong native extension",
    )
    return exe


def write(src, files):
    src.mkdir()
    for k, v in files.items():
        (src / k).write_text(v)
    return {k: c.digest(src / k) for k in files}


def run_one(exe, path, d, files):
    path.mkdir()
    src = path / "input"
    target = path / "output"
    hashes = write(src, files)
    text, proof = runner.engine_case(exe, src, target, hashes, 1)
    x, f, t = reader.frames(target / "frames.dump", text, len(d["initial"]), 0, True)
    np.testing.assert_allclose(x[0], d["initial"], rtol=0, atol=1.0e-12)
    energy, force = audit.geometric(d, x)
    delta = dict(
        energy=peak(energy - t[:, 1]),
        force=peak(force - f),
        sum=peak(f.sum(1)),
        torque=peak(np.cross(x, f).sum(1)),
    )
    c.require(max(delta.values()) < 1.0e-5, (path, delta))
    return dict(error=delta, stamp=proof, inputs=hashes, energy=float(t[0, 1])), f[0]


def run(a):
    torch.set_num_threads(1)
    exe = engine(a.build)
    folder, info, book = encode.sources(a.study)
    stock = c.read(a.study / "records/native.json", replay.NATIVE)
    c.require(stock["program"] == c.digest(audit.__file__), "Wrong reference")
    a.dest.mkdir()
    results = {}
    subset = list(info["cases"])
    if a.small:
        subset = [
            next(k for k in subset if k.startswith(fam + "-"))
            for fam in ("amide", "conjugated", "amine")
        ]
    for key in subset:
        for rank in (1, 2):
            for choice in ("off", "on", "swap"):
                label = key + "-r" + str(rank) + "-" + choice
                d, files = encode.get(folder, book, label)
                result, f = run_one(exe, a.dest / label, d, files)
                base = stock["results"][label]
                result["error"]["stock_energy"] = abs(result["energy"] - base["energy"])
                result["projected"] = base["internal"]
                result["enabled"] = base["enabled"]
                c.require(result["error"]["stock_energy"] < 1.0e-5, "Energy changed")
                results[label] = result
        print(key, max(v["error"]["force"] for v in results.values()))
    peak_delta = {
        k: max(v["error"][k] for v in results.values())
        for k in next(iter(results.values()))["error"]
    }
    print(peak_delta)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                program=c.digest(__file__),
                builder=BUILD,
                source=encode.PROBE,
                executable=BINARY,
                converter=c.digest(encode.__file__),
                partial=a.small,
                maximum=peak_delta,
                n=len(results),
                results=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "build", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--small", action="store_true")
    run(p.parse_args())
