"""Run MolPy's LammpsEngine on all archived rigid poses and verify the exported forces."""

from __future__ import annotations

import argparse
import importlib
import os
import time
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import native_angle_release as release
import native_rerun
import native_scan_panel
from cluster_transfer import data
from native_rank import selection
from native_rank.validation import bodies, peak
from native_scans import table
from nonbonded.identity import digest, read, save
from rank_cluster import export, validation


def source():
    return dict(
        code=digest(Path(__file__)),
        recovery=data.RECOVERY,
        panel=digest(Path(data.__file__)),
        launcher=digest(Path(release.__file__)),
        solver=native_scan_panel.sources(),
        support={
            k: digest(importlib.import_module(k).__file__)
            for k in (
                "native_tables.schema",
                "native_tables.inference",
                "native_release.weights",
                "native_release.export",
                "generalization.contacts",
                "generalization.channels",
            )
        },
        molpy=mp.__version__,
    )


def measure(a, r, branch, path, model, info, values, repeat=False):
    path.mkdir(parents=True)
    req = data.request(r, branch)
    cfg, items, elements = export.decode(req)
    if cfg != info["settings"] or not set(elements) <= set(info["elements"]):
        raise ValueError("Wrong slice")
    export.render(path / "first", req, items, model, info)
    xyz = r["x"]
    sha = table.prepare(path / "first", path / "scan", xyz)
    plan = read(path / "scan/scan.json", sha)
    text, out = release.engine_case(
        a.binary, path / "scan", path / "engine", plan["files"], len(xyz)
    )
    params, x, f, t, en = native_rerun.reload(path, plan, text)
    if (
        params["settings"] != cfg
        or params["interaction"] != export.reference_zero(params)
        or params["short_range_release"] != selection.READOUTS[cfg["short_range"]]
    ):
        raise ValueError("Shift, readout or switches changed")
    np.testing.assert_allclose(x, xyz, rtol=0, atol=1e-10)
    checks = [
        validation.compare(params, x[i : i + 1], f[i : i + 1], t[i : i + 1], 0)
        for i in range(len(x))
    ]
    maxima = {k: max(c["maximum"][k] for c in checks) for k in validation.LIMITS}
    net, torque = bodies(params, x, f)
    force = (net[:, 1] - net[:, 0]) * 0.5
    previous = None
    k = r["number"]
    if branch.endswith("r0") and values is not None:
        key = branch[:3]
        index = slice(3 * k, 3 * k + 3)
        previous = dict(
            energy=peak(en - values[key][index]), force=peak(force - values["f_" + key][index])
        )
    endpoint = None
    if repeat:
        last = data.request(r, branch, 2)
        _, items, _ = export.decode(last)
        export.render(path / "last", last, items, model, info)
        deck = read(path / "last/deck.json")
        last_txt, _ = release.engine_case(
            a.binary, path / "last", path / "single", deck["files"], 1
        )
        last_energy = last_txt.split("Rigid interaction kcal/mol ")[-1].splitlines()[0]
        endpoint = abs(float(last_energy) - en[-1])
        if endpoint > 1e-5:
            raise ValueError(("Second export", endpoint))
    ac = path / "observed.npz"
    np.savez_compressed(ac, x=x, force=f, energy=en, thermo=t, translation=force, torque=torque)
    return dict(
        number=k,
        pair=r["pair"],
        branch=branch,
        maximum=maxima,
        scan=sha,
        frames=len(x),
        outputs=out,
        arrays=digest(ac),
        validation=save(path / "checks.json", checks),
        first=digest(path / "first/inference.json"),
        baseline=previous,
        endpoint=endpoint,
    )


def run(a):
    start = time.perf_counter()
    if (
        digest(a.root / "evidence/protocol.md") != data.SPEC
        or digest(a.binary) != data.ENGINE
        or digest(a.root / "evidence/recovery.md") != data.RECOVERY
    ):
        raise ValueError("Protocol or engine mismatch")
    torch.set_num_threads(1)
    rows, values = data.inputs(a.base)
    initial = data.pilot(rows)
    src = source()
    if a.trial:
        nums = initial
        if a.qualification:
            raise ValueError("Unexpected proof")
    else:
        if not a.qualification:
            raise ValueError("Missing preflight")
        report = read(a.root / "evidence/approved.json", a.qualification)
        if report["source"] != src or report["numbers"] != initial or not report["passed"]:
            raise ValueError("Unapproved code or incorrect panel")
        nums = list(range(len(rows)))
    if not 0 <= a.shard < a.count <= 8:
        raise ValueError("Invalid worker")
    nums = nums[a.shard :: a.count]
    elements = sorted({z for j in nums for z in rows[j]["elements"]})
    a.dest.mkdir(parents=True, exist_ok=False)
    records = {}
    for branch in data.BRANCHES:
        info = selection.plan(a.weights, data.setting(branch), elements)
        model = selection.load(a.weights, info)
        print(branch, len(nums), info["retained_r1_parameters"], flush=True)
        for k in nums:
            name = f"{branch}-{k:04d}"
            folder = a.dest / name
            result = measure(a, rows[k], branch, folder, model, info, values, a.trial)
            if not a.trial:
                # Keep every engine result and exact hashes for regenerating the large text tables.
                for sub in ["first", "scan", "engine"]:
                    (folder / sub / "system.table").unlink()
            records[name] = result
            save(folder / "result.json", result)
            if a.trial or len(records) % 16 == 0:
                print(
                    name,
                    len(records),
                    round(time.perf_counter() - start, 2),
                    result["baseline"],
                    flush=True,
                )
        del model
    print(
        save(
            a.dest / "index.json",
            dict(
                records=records,
                source=src,
                protocol=data.SPEC,
                numbers=nums,
                trial=a.trial,
                qualifier=a.qualification,
                engine=data.ENGINE,
                affinity=sorted(os.sched_getaffinity(0)),
                elapsed=time.perf_counter() - start,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "base", "weights", "binary", "dest"]:
        p.add_argument(k, type=Path)
    p.add_argument("--trial", action="store_true")
    p.add_argument("--qualification")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    run(p.parse_args())
