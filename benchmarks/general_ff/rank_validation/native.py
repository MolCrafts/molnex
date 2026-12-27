"""Verify LAMMPS archives and exact geometry coverage before accessing QM targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cluster_transfer import audit, data
from native_rank import selection
from native_rank.validation import LIMITS
from nonbonded.identity import digest, read, save
from rank_validation import panel

SUITES = {"30A": ("s30r0", "p30r0", "s30r2", "p30r2"), "60A": ("s60r2", "p60r2")}


def signature(name):
    if name not in SUITES or name not in selection.READOUTS:
        raise ValueError("Missing release")
    return dict(
        design=panel.DESIGN,
        protocol=panel.COMPARISON,
        engine=data.ENGINE,
        weights=selection.READOUTS[name],
        panel=digest(Path(panel.__file__)),
        mode=name,
        branches=list(SUITES[name]),
    )


def layout(rows, shard, count):
    if not 0 <= shard < count <= 8:
        raise ValueError("Worker index")
    trial = panel.pilot(rows)
    order = trial + [i for i in range(len(rows)) if i not in trial]
    return order[shard::count]


def verify(root, name, paths, stamps):
    rows = panel.pairs(root)
    policy = signature(name)
    expected = panel.pilot(rows)
    limits = {k: 0.0 for k in LIMITS}
    peak = 0.0
    seen = set()
    result = {branch: {} for branch in SUITES[name]}
    source = None
    if len(paths) != len(stamps) or len(set(stamps)) != len(paths) or not paths:
        raise ValueError("Missing job output")
    for j, (folder, h) in enumerate(zip(paths, stamps, strict=True)):
        index = read(folder / "index.json", h)
        if not source:
            source = index["source"]
        nums = layout(rows, j, len(paths))
        if (
            index["policy"] != policy
            or index["source"] != source
            or index["numbers"] != nums
            or index["pilot"] != expected
            or seen.intersection(nums)
            or set(index["records"]) != {f"{b}-{i:04d}" for b in result for i in nums}
        ):
            raise ValueError("Incompatible shards")
        seen.update(nums)
        for i in nums:
            for b in result:
                tag = f"{b}-{i:04d}"
                item = index["records"][tag]
                trial = i in expected
                energy, force = audit.check_case(folder / tag, item, rows[i], b, trial)
                if trial:
                    peak = max(peak, item["endpoint"])
                elif item["endpoint"] is not None:
                    raise ValueError("Unexpected pilot")
                result[b][i] = (energy, force)
                for k in limits:
                    limits[k] = max(limits[k], item["maximum"][k])
        print(j, len(seen), limits["force"], flush=True)
    if seen != set(range(512)):
        raise ValueError("Coverage mismatch")
    arrays = dict(
        keys=np.array([r["key"] for r in rows]), x_nearest=np.stack([r["nearest"] for r in rows])
    )
    for b, out in result.items():
        for k, prefix in enumerate(("", "f_")):
            arrays[prefix + b] = np.stack([out[i][k] for i in range(512)])
    dst = root / "predictions" / (name + ".npz")
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(exist_ok=True)
    np.savez(dst, **arrays)
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                policy=policy,
                source=source,
                pilot=expected,
                stamps=stamps,
                maximum=limits,
                endpoint=peak,
                review=digest(Path(__file__)),
                replay=digest(Path(audit.__file__)),
                arrays=digest(dst),
                pairs=512,
                tables=len(result) * 512,
                snapshots=len(result) * 1536,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=tuple(SUITES))
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--stamps", nargs="+", required=True)
    verify(**vars(p.parse_args()))
