"""Offline export latency and Linux process peak RSS. No MD or GPU is used."""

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


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# A repeated warm OS cache is intentional. The process, the neural modules and
# each exported directory are new in every trial.
CASES = {
    "b7s": ("box", "b7s", "b7s"),
    "effective": ("box", "b8m", "effective"),
    "table": ("box-table", "b8m", "box-table-effective"),
    "sliced": ("box-table", "b8m", "box-table-effective"),
    "physical": ("box-table", "b8m-physical", "box-table-point"),
}


def benchmark(key, kit, original, weights, tmp):
    request, model, example = CASES[key]
    proof = (original if model == "b7s" else kit) / "proof" / (example + ".json")
    expected = read(proof)
    target = tmp / key
    folder = (original if key == "b7s" else kit) / "weights"
    if key == "sliced":
        folder = weights
    args = [
        sys.executable,
        str(kit / "src/export_system.py"),
        str(kit / "examples" / (request + ".json")),
        str(target),
        "--model",
        model,
        "--weights",
        str(folder),
    ]
    if request == "box":
        args.extend(["--input", str(kit / "examples/box")])
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    log = tmp / (key + ".log")
    with log.open("wb") as f:
        actions = [(os.POSIX_SPAWN_DUP2, f.fileno(), i) for i in (1, 2)]
        start = time.perf_counter()
        child = os.posix_spawn(sys.executable, args, env, file_actions=actions)
        pid, status, usage = os.wait4(child, 0)
        seconds = time.perf_counter() - start
    if pid != child or os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError(log.read_text()[-500:])
    if read(target / "export.json") != expected:
        raise ValueError(f"Changed export {key}")
    size = {}
    for k in ("records", "native"):
        base = target / k
        actual = {str(p.relative_to(base)): digest(p) for p in base.rglob("*") if p.is_file()}
        if actual != expected[k]:
            raise ValueError(f"Changed {k}")
        size[k] = sum((base / name).stat().st_size for name in actual)
    return dict(
        wall=seconds,
        peak_mib=usage.ru_maxrss / 1024,
        native_bytes=size["native"],
        records_bytes=size["records"],
        proof=digest(proof),
        manifest=expected["weight_manifest"],
    )


def compare(kit, original, weights, work, rounds=5):
    if not sys.platform.startswith("linux") or not 1 <= rounds <= 5:
        raise ValueError("Linux wait4 accounting and at most five rounds are required")
    if (
        len(list(weights.rglob("*.pt"))) != 6
        or read(weights / "selection.json")["retained"] != 20445184
    ):
        raise ValueError("Expected the six-weight H/C/N/O effective slice")
    traces = {k: [] for k in CASES}
    order = []
    for i in range(rounds):
        keys = list(CASES)
        sequence = keys[i:] + keys[:i]
        order.append(sequence)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            for k in sequence:
                row = benchmark(k, kit, original, weights, Path(tmp))
                traces[k].append(row)
                print(i, k, round(row["wall"], 4), round(row["peak_mib"], 2), flush=True)
    results = {}
    for k, v in traces.items():
        values = [r["wall"] for r in v]
        peak = [r["peak_mib"] for r in v]
        common = {m: u for m, u in v[0].items() if m not in {"wall", "peak_mib"}}
        if any(any(r[m] != u for m, u in common.items()) for r in v):
            raise ValueError("Changed receipts")
        results[k] = dict(
            **common,
            times_s=values,
            peak_rss_mib=peak,
            median_s=statistics.median(values),
            maximum_rss_mib=max(peak),
        )
    if results["sliced"]["proof"] != results["table"]["proof"]:
        raise ValueError("Slicing changed export")
    return dict(
        atoms=7800, templates=4, molecules=1000, order=order, rounds=rounds, results=results
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "original", "weights", "work", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    report = compare(a.kit, a.original, a.weights, a.work)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
