"""Measure peak resident memory and elapsed time on identical native charge inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def trial(script, inputs, types, expected):
    with tempfile.TemporaryDirectory(dir=inputs) as t:
        output = Path(t) / "new.data"
        receipt = Path(t) / "receipt.json"
        args = [
            sys.executable,
            str(script),
            str(inputs / "table"),
            str(inputs / "expanded.data"),
            str(types),
            str(output),
        ]
        with receipt.open("xb") as f:
            start = time.perf_counter()
            pid = os.posix_spawn(
                sys.executable,
                args,
                dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES=""),
                file_actions=[(os.POSIX_SPAWN_DUP2, f.fileno(), 1)],
            )
            _, rc, usage = os.wait4(pid, 0)
            wall = time.perf_counter() - start
        if (
            os.waitstatus_to_exitcode(rc) != 0
            or json.loads(receipt.read_bytes()) != expected
            or digest(output) != expected["output"]
        ):
            raise ValueError("Native data or binding receipt changed")
        with output.open("rb") as new, (inputs / "bound.data").open("rb") as original:
            while chunk := original.read(1 << 20):
                if chunk != new.read(len(chunk)):
                    raise ValueError("Changed a data byte")
            if new.read(1):
                raise ValueError("Extra bytes")
        return dict(
            seconds=wall, cpu_s=usage.ru_utime + usage.ru_stime, rss_mib=usage.ru_maxrss / 1024
        )


def measure(a):
    if not sys.platform.startswith("linux") or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Pin to one CPU on Linux")
    scale = a.root / "scale/5/report.json"
    deployed = json.loads(scale.read_bytes())
    expected = deployed["bound"]
    files = dict(
        before=a.root / "evidence/old-loader/bind_charges.py",
        streaming=a.kit / "src/bind_charges.py",
    )
    types = a.kit / "examples/box-types.json"
    if (
        expected["atoms"] != 975000
        or expected["bonds"] != 850000
        or digest(a.input / "expanded.data") != expected["source"]
        or digest(types) != expected["types"]
        or digest(files["before"]) != deployed["timing"]["bind"]["code"]
        or digest(a.input / "bound.data") != expected["output"]
    ):
        raise ValueError("Different measurement input")
    order = [name for i in range(4) for name in (list(files) if i % 2 == 0 else list(files)[::-1])]
    measurements = {k: [] for k in files}
    for i, k in enumerate(order):
        sample = trial(files[k], a.input, types, expected)
        measurements[k].append(sample)
        print(i, k, sample, flush=True)
    totals = {
        k: {m: statistics.median(s[m] for s in v) for m in v[0]} for k, v in measurements.items()
    }
    report = dict(
        scale=digest(scale),
        code=digest(Path(__file__)),
        methods={k: digest(v) for k, v in files.items()},
        receipt=expected,
        order=order,
        trials=measurements,
        median=totals,
    )
    (a.root / "results/binding.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "kit", "input"):
        parser.add_argument(name, type=Path)
    measure(parser.parse_args())
