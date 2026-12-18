"""Compute and authenticate independent PBE0 labels for both frozen R1 panels."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from challenge_qm import BASIS, digest, evaluate

import qm_provenance

PANELS = {
    "independent": "f4aba577abd73d69e9efca4d85a54d8a88e6b7fc38d95e69277bd76131581778",
    "alternate": "0298cac530a315e6c80817caf8810208f1e20f02fd865651be9a970461fdc18f",
}
CALC = qm_provenance.ARCHIVED
REGISTER = "5729fd147863908005286bb22d9834a4312b56ea897dddfe70ed3642a01eddba"
SCALES = (1.0, 1.2, 1.6, 2.0)


def panels(root):
    if digest(root / "evidence/acceptance.md") != REGISTER:
        raise ValueError("Different acceptance criteria")
    output = {}
    for name, stamp in PANELS.items():
        folder = root / name
        path = folder / "panel.json"
        panel = json.loads(path.read_bytes())
        rows = panel["records"]
        n = 384 if name == "independent" else 96
        if (
            digest(path) != stamp
            or (folder / "panel.sha256").read_text().split()[0] != stamp
            or digest(folder / "points.npz") != panel["points_sha256"]
            or digest(folder / "selection.json") != panel["selection"]
            or panel["grid_level"] != 4
            or panel["basis"] != BASIS
            or panel["method"] != "density-fitted RKS PBE0"
            or panel["spin"] != 0
            or panel["acceptance"] != REGISTER
            or panel["origin"] != "geometric centre"
            or tuple(panel["scales"]) != SCALES
            or Counter(r["net"] for r in rows) != {i: n for i in (-1, 0, 1)}
            or any(r["band"] != f"medium_{r['net']}" for r in rows)
            or len({r["group"] for r in rows}) != len(rows)
            or len({r["uid"] for r in rows}) != len(rows)
        ):
            raise ValueError(f"Unexpected {name} sample")
        output[name] = {r["uid"]: r for r in rows}
        if name == "alternate":
            if panel["primary"] != PANELS["independent"]:
                raise ValueError("Wrong linked sample")
            for uid, r in output[name].items():
                parent = output["independent"][uid]
                if (
                    r["rmsd"] < 0.2
                    or not np.isfinite(r["rmsd"])
                    or "reference" in r
                    or any(r[k] != parent[k] for k in ("net", "smiles", "group", "z", "graph"))
                    or r["x"] == parent["x"]
                ):
                    raise ValueError("Alternate graph mismatch")
    return output


def inspect(name, row, grids, ref, *, calculator=CALC):
    """Validate fresh and recovered outputs using the exact same rules."""
    qm_provenance.calculator(ref, calculator)
    x = np.array(row["x"])
    delta = abs(float(ref["electrons"]) - (sum(row["z"]) - row["net"]))
    if (
        str(ref["panel_hash"]) != PANELS[name]
        or str(ref["version"]) != "2.15.1"
        or bool(ref["iodine"]) != (53 in row["z"])
        or not delta < 1e-6
        or np.shape(ref["dipole"]) != (3,)
        or x.shape != (len(row["z"]), 3)
        or not np.isfinite(x).all()
        or np.abs(x.mean(0)).max() > 1e-9
        or not float(ref["seconds"]) > 0
        or not np.isfinite(
            [*ref["dipole"], float(ref["energy"]), float(ref["homo"]), float(ref["seconds"])]
        ).all()
        or set(grids) != {str(s) for s in SCALES}
    ):
        raise ValueError(f"Invalid quantum result {name}/{row['uid']}")
    points = 0
    for s, p in grids.items():
        y = ref[s]
        if (
            y.ndim != 1
            or p.shape != (len(y), 3)
            or not y.size
            or not np.isfinite(y).all()
            or not np.isfinite(p).all()
        ):
            raise ValueError(f"Invalid surface {name}/{row['uid']}/{s}")
        points += len(y)
    return dict(
        points=points,
        net=row["net"],
        electron_error=delta,
        homo=float(ref["homo"]),
        positive_homo=bool(ref["homo"] > 0),
        newton=bool(ref["newton"]),
        seconds=float(ref["seconds"]),
    )


def audit(root, books, partial=False, *, calculator=CALC):
    data = {}
    stats = {}
    for name, book in books.items():
        base = root / name
        data[name] = {}
        with np.load(base / "points.npz") as store:
            for uid, r in book.items():
                key = uid + "_base"
                path = base / (key + ".npz")
                if partial and not path.is_file():
                    continue
                grids = {str(s): store[f"{key}_{s}"] for s in SCALES}
                stamp = digest(path)
                with np.load(path) as values:
                    info = inspect(name, r, grids, values, calculator=calculator)
                data[name][uid] = dict(sha256=stamp, **info)
        block = data[name].values()
        stats[name] = dict(
            completed=len(block),
            expected=len(book),
            points=sum(a["points"] for a in block),
            newton=sum(a["newton"] for a in block),
            positive_homo=dict(Counter(a["net"] for a in block if a["positive_homo"])),
            max_electron_error=max((a["electron_error"] for a in block), default=None),
            core_seconds_at_four_threads=4 * sum(a["seconds"] for a in block),
        )
    return dict(panels=PANELS, calculator=calculator, stats=stats, references=data)


def run(root, workers, threads):
    import challenge_qm
    import pyscf

    calculator = qm_provenance.writer(challenge_qm)
    if pyscf.__version__ != "2.15.1" or threads != 4 or not 1 <= workers <= 22:
        raise ValueError("Unexpected calculator or resource envelope")
    books = panels(root)
    pending = []
    # The upstream calculator returns a source-moment diagnostic after saving
    # the QM labels. Supply its source arrays only in memory and discard the
    # diagnostic; a different conformer's MBIS labels cannot be scored here.
    for name, book in books.items():
        for uid, r in book.items():
            work = dict(r, reference=books["independent"][uid]["reference"])
            pending.append((root / name, work, threads, PANELS[name], SCALES))

    def cost(item):
        return -sum(3 if z == 1 else 8 if z < 11 else 12 for z in item[1]["z"])

    start = time.monotonic()
    failures = []
    print("begin", len(pending), workers, threads, pyscf.__version__, flush=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = {
            pool.submit(evaluate, item): (item[0].name, item[1]["uid"])
            for item in sorted(pending, key=cost)
        }
        for i, f in enumerate(as_completed(jobs), 1):
            name, uid = jobs[f]
            try:
                result = f.result()
                if uid != result["uid"]:
                    raise ValueError("Wrong graph")
                print(
                    i,
                    round(time.monotonic() - start, 2),
                    name,
                    uid,
                    result.get("seconds", 0),
                    result.get("newton", False),
                    result.get("cached", False),
                    flush=True,
                )
            except Exception as exc:
                failures.append((name, uid))
                print("FAIL", name, uid, repr(exc), flush=True)
    if failures:
        raise ValueError(failures)
    details = audit(root, books, calculator=calculator)
    report = root / "cpu/references.json"
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(details, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(report)
    print("verified", details["stats"])
    print("complete", len(pending), time.monotonic() - start, digest(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=22)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.workers, args.threads)
