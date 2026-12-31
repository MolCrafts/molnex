"""Replay the extracted 61 native package through MolPy, without loading network weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from native_offline_replay import launch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def one(root, src, dest, program):
    tag = src.relative_to(root).as_posix()
    report = json.loads((src / "report.json").read_bytes())
    out = dest / tag
    launch(
        root,
        sys.executable,
        "-S",
        "-B",
        "-u",
        root / "run_with_molpy.py",
        src,
        out,
        "--lmp",
        program,
    )
    record = json.loads((out / "summary.json").read_bytes())
    record["same_dump"] = digest(out / "frames.dump") == report["dump"]
    if not (
        record["same_dump"]
        and math.isfinite(record["thermo_max_abs_delta"])
        and record["thermo_max_abs_delta"] <= 1.0e-8
    ):
        raise ValueError(("Changed native output", tag, record))
    print(tag, record["steps"], record["thermo_max_abs_delta"], flush=True)
    return tag, record


def run(root, out, serial, modern):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[key] = "1"
    launch(root, "sha256sum", "--quiet", "--check", "SHA256SUMS")
    if any(p.suffix in (".pt", ".npy", ".npz") for p in root.rglob("*")):
        raise ValueError("Unexpected weights")
    manifest = json.loads((root / "measurements.json").read_bytes())
    decks = sorted(p.parent for p in root.glob("*/*/deck.json"))
    settings = {"box": serial, "cluster": modern}
    if len(decks) != 24 or {d.name for d in decks} != {v["tag"] for v in manifest["rows"]}:
        raise ValueError("Incomplete distribution")
    if any(
        digest(program) != r["engines"][k]
        for r in manifest["sources"].values()
        for k, program in settings.items()
    ):
        raise ValueError("Wrong engine build")
    out.mkdir()
    with ThreadPoolExecutor(max_workers=4) as workers:
        audit = dict(workers.map(lambda d: one(root, d, out, settings[d.parent.name]), decks))
    for r in manifest["rows"]:
        v = audit[r["kind"] + "/" + r["tag"]]
        if any(r[x] != v[x] for x in ("atoms", "frames", "steps")):
            raise ValueError("Different replay metadata")
    summary = out / "audit.json"
    summary.write_text(json.dumps(audit, sort_keys=True, allow_nan=False) + "\n")
    print(digest(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out", "serial", "modern"):
        p.add_argument(k, type=Path)
    run(**{k: v.resolve() for k, v in vars(p.parse_args()).items()})
