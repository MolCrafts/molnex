"""CPU-only wall time, including fresh interpreter startup and all file I/O."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from medium.cli_cost import digest, read


def measure(kit, selected, dest, tag):
    graph = tag == "graph"
    request = "box-table" if graph else "reference-box"
    cmd = "export_system" if graph else "export_reference"
    proof = kit / "proof" / ("box-table-effective.json" if graph else "reference-box.json")
    expected = read(proof)
    args = [
        sys.executable,
        str(kit / "src" / (cmd + ".py")),
        str(kit / "examples" / (request + ".json")),
        str(dest),
    ]
    if graph:
        args.extend(["--model", "b8m"])
    if tag == "sliced":
        args.extend(["--weights", str(selected)])
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
    )
    out = dest.with_suffix(".log")
    with out.open("xb") as output:
        actions = [(os.POSIX_SPAWN_DUP2, output.fileno(), fd) for fd in (1, 2)]
        start = time.perf_counter()
        child = os.posix_spawn(sys.executable, args, env, file_actions=actions)
        pid, status, usage = os.wait4(child, 0)
        wall = time.perf_counter() - start
    if pid != child or os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError(out.read_text()[-600:])
    if (
        digest(dest / "export.json") != digest(proof)
        or expected["inferences"] != 4
        or (graph and expected["variant"] != "charge_table")
        or (not graph and expected["neural_calls_per_step"] != 0)
        or set(expected["native"]) != {"charges.in"}
    ):
        raise ValueError("Unexpected example output")
    for sub in ("records", "native"):
        if {p.name: digest(p) for p in (dest / sub).iterdir()} != expected[sub]:
            raise ValueError("Unexpected file")
    return dict(
        seconds=wall,
        rss_mib=usage.ru_maxrss / 1024,
        receipt=digest(proof),
        charge_bytes=(dest / "native/charges.in").stat().st_size,
    )


def bench(kit, selected, work):
    keys = ("graph", "reference", "sliced")
    order = list(itertools.permutations(keys))
    traces = {k: [] for k in keys}
    if not sys.platform.startswith("linux") or len(list(selected.rglob("*.pt"))) != 7:
        raise ValueError("Expected a 7-file effective slice on Linux")
    if read(selected / "selection.json") != read(kit / "proof/reference-box.json")["subnetwork"]:
        raise ValueError("Selection error")
    with tempfile.TemporaryDirectory(dir=work) as folder:
        for n, sequence in enumerate(order):
            for tag in sequence:
                row = measure(kit, selected, Path(folder) / (str(n) + tag), tag)
                traces[tag].append(row)
                print(n, tag, round(row["seconds"], 4), round(row["rss_mib"], 1), flush=True)
    results = {}
    for key, trace in traces.items():
        if len({(r["receipt"], r["charge_bytes"]) for r in trace}) != 1:
            raise ValueError("Changed export")
        results[key] = dict(
            median_s=statistics.median(r["seconds"] for r in trace),
            max_rss_mib=max(r["rss_mib"] for r in trace),
            trials=trace,
        )
    if traces["sliced"][0]["receipt"] != traces["reference"][0]["receipt"]:
        raise ValueError("Changed partial result")
    return dict(templates=4, atoms=7800, molecules=1000, threads=1, order=order, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "selected", "work", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    out = bench(a.kit, a.selected, a.work)
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
