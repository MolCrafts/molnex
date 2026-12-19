"""Run the complete R1 rank and induction matrix with the real LAMMPS executable."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_rank_probe
from native_rank import parity
from native_rigid_cost import BINARY, LIBRARY
from nonbonded.identity import digest, read, save


def run(a):
    torch.set_num_threads(1)
    inputs, idx, _ = parity.inputs(a.root, a.source, a.index)
    proof = read(a.root / "evidence" / (a.source + "-parity.json"), a.parity)
    if proof["index"] != a.index or proof["program"] != digest(Path(parity.__file__)):
        raise ValueError("Wrong graph check")
    serial = a.kind == "fftw"
    if (
        digest(a.binary) != (native_rank_probe.SERIAL if serial else BINARY)
        or (not serial and digest(a.binary.parent / "liblammps.so") != LIBRARY)
        or not a.dest.isalnum()
    ):
        raise ValueError("Invalid engine or tag")
    folder = a.root / "trial" / a.dest
    folder.mkdir()
    records = {}
    for name, sha in idx["files"].items():
        dst = folder / name
        try:
            _, xyz, force, t = native_rank_probe.engine(inputs / name, dst, a.binary, sha, a.lib)
            np.savez(dst / "observed.npz", x=xyz, f=force, thermo=t)
            records[name] = dict(
                source=sha,
                passed=True,
                log=digest(dst / "log.lammps"),
                dump=digest(dst / "frames.dump"),
                arrays=digest(dst / "observed.npz"),
            )
        except (ValueError, AssertionError, RuntimeError) as exc:
            records[name] = dict(source=sha, passed=False, reason=str(exc)[-860:])
            print("failed", name, str(exc)[-540:], flush=True)
    print(
        save(
            folder / "index.json",
            dict(
                program=digest(Path(__file__)),
                engine=digest(Path(native_rank_probe.__file__)),
                parity=a.parity,
                source=a.index,
                kind=a.kind,
                binary=digest(a.binary),
                library=None if serial else LIBRARY,
                records=records,
            ),
        )
    )
    if not all(v["passed"] for v in records.values()):
        raise ValueError("Native failure")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source")
    p.add_argument("index")
    p.add_argument("parity")
    p.add_argument("dest")
    p.add_argument("binary", type=Path)
    p.add_argument("kind", choices=("fftw", "direct"))
    p.add_argument("--lib", default="")
    run(p.parse_args())
