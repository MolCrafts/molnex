"""Verify all inputs, logs, hashes and frame identities before reporting a rank comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cluster_transfer import data
from native_rank import selection
from native_rank.validation import LIMITS
from nonbonded.identity import digest, read, save


def check_case(path, item, row, branch, trial):
    if (
        item != read(path / "result.json")
        or item["number"] != row["number"]
        or item["branch"] != branch
        or item["pair"] != row["pair"]
        or item["frames"] != 3
    ):
        raise ValueError("Wrong or incomplete scan result")
    info = read(path / "first/inference.json", item["first"])
    deck = read(path / "first/deck.json", info["deck"])
    params = read(path / "first/parameters.json", deck["parameters"])
    scan = read(path / "scan/scan.json", item["scan"])
    bounds = read(path / "checks.json", item["validation"])
    settings = data.setting(branch)
    if (
        len(bounds) != 3
        or scan["source"] != item["first"]
        or scan["frames"] != 3
        or scan["network_calls_per_frame"]
        or deck["network_calls_per_step"]
        or info["base"] != selection.R1
        or info["graph_calls_per_step"]
        or info["settings"] != settings
        or params["settings"] != settings
        or params["short_range_release"] != selection.READOUTS[settings["short_range"]]
        or read(path / "first/request.json", info["request"]) != data.request(row, branch)
        or any(c["checked"] != 1 or c["steps"] or c["settings"] != settings for c in bounds)
    ):
        raise ValueError("Model, switches or number of verified snapshots changed")
    for key, lim in LIMITS.items():
        measured = max(c["maximum"][key] for c in bounds)
        if not 0 <= measured <= lim or measured != item["maximum"][key]:
            raise ValueError((path, key, measured, lim))
    for sub, files in [
        ("first", deck["files"]),
        ("scan", scan["files"]),
        ("engine", scan["files"]),
    ]:
        for name, h in files.items():
            f = path / sub / name
            if name == "system.table" and not trial and not f.exists():
                continue
            if digest(f) != h:
                raise ValueError(f)
    for k, name in [("log", "log.lammps"), ("dump", "frames.dump")]:
        if digest(path / "engine" / name) != item["outputs"][k]:
            raise ValueError("Native results changed")
    if trial and not 0 <= item["endpoint"] <= 1e-5:
        raise ValueError("Standalone replay")
    source = path / "observed.npz"
    if digest(source) != item["arrays"]:
        raise ValueError(source)
    with np.load(source, allow_pickle=False) as z:
        if not all(np.isfinite(z[k]).all() for k in z):
            raise ValueError("Non-finite results")
        n = row["n"]
        np.testing.assert_allclose(z["x"], row["x"], atol=1e-10, rtol=0)
        t = z["thermo"]
        e = z["energy"]
        f = z["force"]
        g = (f[:, n:].sum(1) - f[:, :n].sum(1)) * 0.5
        np.testing.assert_allclose(z["translation"], g, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            t[:, 1] - scan["interaction"]["reference_pe"], e, atol=1e-10, rtol=0
        )
        if g.shape != (3, 3) or e.shape != (3,) or f.shape != row["x"].shape:
            raise ValueError("Shape")
        return e, g


def verify(root, base, paths, stamps, approval=None):
    rows, old = data.inputs(base)
    trial = not approval
    program = None
    maximum = {k: 0.0 for k in LIMITS}
    baseline = {"energy": 0.0, "force": 0.0}
    seen = set()
    if digest(root / "evidence/protocol.md") != data.SPEC or len(set(stamps)) != len(paths):
        raise ValueError("Input locations or protocol changed")
    numbers = data.pilot(rows) if trial else list(range(512))
    allowed = None if trial else read(root / "evidence/approved.json", approval)
    output = {k: {} for k in data.BRANCHES}
    for folder, h in zip(paths, stamps, strict=True):
        index = read(folder / "index.json", h)
        src = index["source"]
        if program is None:
            program = src
        nums = index["numbers"]
        keys = {f"{b}-{k:04d}" for b in output for k in nums}
        if (
            src != program
            or index["protocol"] != data.SPEC
            or index["trial"] != trial
            or index["qualifier"] != approval
            or index["engine"] != data.ENGINE
            or len(set(nums)) != len(nums)
            or seen.intersection(nums)
            or keys != set(index["records"])
            or (allowed and (not allowed["passed"] or allowed["source"] != program))
        ):
            raise ValueError("Missing, duplicated or unmatched shard")
        seen.update(nums)
        for name, rec in index["records"].items():
            j = rec["number"]
            b = rec["branch"]
            if name != f"{b}-{j:04d}":
                raise ValueError("Identity")
            e, g = check_case(folder / name, rec, rows[j], b, trial)
            output[b][j] = (e, g)
            for k in maximum:
                maximum[k] = max(maximum[k], rec["maximum"][k])
            if b.endswith("r0"):
                ids = slice(3 * j, 3 * j + 3)
                for k, observed, ref in [
                    ("energy", e, old[b[:3]][ids]),
                    ("force", g, old["f_" + b[:3]][ids]),
                ]:
                    gap = float(np.abs(observed - ref).max())
                    if abs(rec["baseline"][k] - gap) > 1e-10:
                        raise ValueError("Wrong baseline")
                    baseline[k] = max(baseline[k], gap)
        print(folder, len(nums), maximum["force"], baseline, flush=True)
    if sorted(seen) != numbers:
        raise ValueError("Incomplete union")
    if baseline["energy"] > 1e-5 or baseline["force"] > 1e-4:
        raise ValueError(("Rank-zero replay", baseline))
    merged = {}
    for b, d in output.items():
        for i, prefix in enumerate(("", "f_")):
            merged[prefix + b] = np.concatenate([d[n][i] for n in numbers])
    result = "pilot" if trial else "native"
    npz = root / "records" / (result + ".npz")
    np.savez_compressed(npz, **merged)
    return save(
        root / "evidence" / ("approved.json" if trial else "verified.json"),
        dict(
            passed=True,
            source=program,
            numbers=numbers,
            protocol=data.SPEC,
            engine=data.ENGINE,
            snapshots=len(numbers) * len(output) * 3,
            shards=stamps,
            maximum=maximum,
            approval=approval,
            baseline=baseline,
            arrays=digest(npz),
            checker=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base"):
        p.add_argument(k, type=Path)
    p.add_argument("--paths", nargs="+", type=Path, required=True)
    p.add_argument("--stamps", nargs="+", required=True)
    p.add_argument("--approval")
    print(verify(**vars(p.parse_args())))
