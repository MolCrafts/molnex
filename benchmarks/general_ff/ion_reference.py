"""Single-point QM on independent conformers, without MBIS labels."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from qm_reference import evaluate


def run(folder, workers, threads):
    panel_hash = hashlib.sha256((folder / "panel.json").read_bytes()).hexdigest()
    if panel_hash != (folder / "panel.sha256").read_text().split()[0]:
        raise ValueError("Panel changed")
    panel = json.loads((folder / "panel.json").read_text())
    if hashlib.sha256((folder / "points.npz").read_bytes()).hexdigest() != panel["points_sha256"]:
        raise ValueError("Points changed")
    tasks = [
        (folder, r, "mmff", threads, panel_hash, panel["grid_level"], panel["scales"])
        for r in panel["records"]
    ]
    errors = []
    with ProcessPoolExecutor(workers) as pool:
        results = [pool.submit(evaluate, task) for task in tasks]
        for i, (task, result) in enumerate(zip(tasks, results, strict=True), 1):
            try:
                print(i, *result.result(), flush=True)
            except Exception as exc:
                errors.append((task[1]["uid"], str(exc)))
                print(errors[-1], flush=True)
    if errors:
        raise ValueError(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    run(a.folder, a.workers, a.threads)
