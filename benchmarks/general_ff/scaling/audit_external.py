"""Verify the quantum calculations and check source conventions without loading weights."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from packed import sha
from reference import DEBYE
from scale_report import read_panel
from train import save_json


def check(root):
    folder, panel = read_panel(root)
    panel_digest = sha(folder / "panel.json")
    refs = {}
    errors = []
    version = Counter()
    seconds = []
    npoints = Counter()
    with np.load(folder / "points.npz") as grid:
        for row in panel["records"]:
            for kind in ("base", "alt"):
                if kind == "alt" and row["alt"] is None:
                    continue
                key = row["uid"] + "_" + kind
                path = folder / (key + ".npz")
                refs[key] = sha(path)
                with np.load(path) as data:
                    if (
                        data["panel_hash"] != panel_digest
                        or not np.isfinite(data["energy"])
                        or not np.isfinite(data["dipole"]).all()
                        or data["dipole"].shape != (3,)
                        or not np.isfinite(data["seconds"])
                        or float(data["seconds"]) <= 0
                    ):
                        raise ValueError(f"Stale or nonfinite reference {key}")
                    for s in panel["scales"]:
                        p = grid[key + "_" + str(s)]
                        v = data[str(s)]
                        if (
                            not v.size
                            or v.shape != (len(p),)
                            or p.shape[1:] != (3,)
                            or not np.isfinite(v).all()
                            or not np.isfinite(p).all()
                        ):
                            raise ValueError(f"Shape or probe error {key}")
                        npoints[kind] += len(p)
                    if kind == "base":
                        ref = row["reference"]
                        dip = np.array(ref["q"]) @ np.array(row["x"])
                        local = np.array(ref["mu"]).sum(0)
                        errors.append(
                            [np.linalg.norm(dip + c * local - data["dipole"]) for c in (1, -1)]
                        )
                    version[str(data["version"])] += 1
                    seconds.append(float(data["seconds"]))
    err = np.array(errors) * DEBYE
    if (
        len(err) != 192
        or len(refs) != 240
        or len(version) != 1
        or not np.isfinite(err).all()
        or not err[:, 0].mean() * 10 < err[:, 1].mean()
    ):
        raise ValueError("Incomplete set or inconsistent source moments")
    result = dict(
        references=refs,
        version=dict(version),
        probe_counts=dict(npoints),
        total_worker_seconds=sum(seconds),
        p50_p95_max_seconds=np.quantile(seconds, [0.5, 0.95, 1]).tolist(),
        columns=["corrected_sign_D", "old_sign_D"],
        source_mean=err.mean(0).tolist(),
        source_max=err.max(0).tolist(),
    )
    save_json(result, root / "analysis/qm-audit.json")
    print({k: v for k, v in result.items() if k != "references"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)
