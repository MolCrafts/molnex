"""Audit the frozen dimer scans behind native LAMMPS rerun and independent endpoints."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import native_rank_cluster
import native_rank_probe
import native_rerun
from native_rank import selection
from native_scans import table
from native_shef import SERIAL
from nonbonded.identity import digest, read, save
from rank_cluster import export, validation


def sources():
    return dict(
        panel=digest(Path(__file__)),
        scan=digest(Path(native_rerun.__file__)),
        table=digest(Path(table.__file__)),
        master=digest(Path(native_rank_cluster.__file__)),
        **native_rank_cluster.sources(),
    )


def single_point(path, binary, folder, params, x, f, e):
    sha = digest(folder / "inference.json")
    z, xx, ff, t = native_rank_probe.engine(folder, path, binary, sha)
    delta = dict(
        coordinate=validation.peak(x - xx[0]),
        force=validation.peak(f - ff[0]),
        energy=abs(t[0, 1] - z["interaction"]["reference_pe"] - e),
        reference=abs(z["interaction"]["reference_pe"] - params["interaction"]["reference_pe"]),
    )
    if delta["coordinate"] > 1e-10 or max(delta.values()) > 1e-5:
        raise ValueError(("Standalone disagreement", delta))
    return dict(
        source=sha,
        log=digest(path / "log.lammps"),
        frames=digest(path / "frames.dump"),
        delta=delta,
    )


def execute(book, row, mode, binary, model, info, folder, compare):
    folder.mkdir()
    req = table.request(book, row, mode, 0)
    _, items, _ = export.decode(req)
    export.render(folder / "first", req, items, model, info)
    xyz = np.array([p["x"] for p in row["poses"]])
    sha = table.prepare(folder / "first", folder / "scan", xyz)
    params, x, f, t, en = native_rerun.run(folder, binary, sha)
    np.testing.assert_allclose(x, xyz, rtol=0, atol=1e-10)
    if len(x) != 10 or params["settings"] != selection.flags(req):
        raise ValueError("Missing input")
    zero = export.reference_zero(params)
    if zero != params["interaction"]:
        raise ValueError("Wrong zero")
    np.savez(folder / "observed.npz", x=x, f=f, thermo=t, energy=en)
    checks = []
    for i in range(len(x)):
        c = validation.compare(params, x[i : i + 1], f[i : i + 1], t[i : i + 1], 0)
        if c["checked"] != 1:
            raise ValueError("Missing validation")
        checks.append(c)
    maxima = {k: max(v["maximum"][k] for v in checks) for k in validation.LIMITS}
    old = {}
    if compare:
        req_last = table.request(book, row, mode, 9)
        _, last, _ = export.decode(req_last)
        export.render(folder / "last", req_last, last, model, info)
        for k, i in (("first", 0), ("last", 9)):
            old[k] = single_point(
                folder / ("solo-" + k), binary, folder / k, params, x[i], f[i], en[i]
            )
    return dict(
        scan=sha,
        log=digest(folder / "engine/log.lammps"),
        frames=digest(folder / "engine/frames.dump"),
        arrays=digest(folder / "observed.npz"),
        checks=save(folder / "validation.json", checks),
        endpoints=old,
        values=en.tolist(),
        maximum=maxima,
        zero=zero,
        passed=True,
    )


def allowed(root, phase, pilot, code):
    if phase == "pilot":
        return
    if phase != "development":
        raise ValueError("Unknown or unsealed split")
    doc = read(root / "evidence/pilot.json", pilot)
    if not pilot or doc["source"] != code or not doc["passed"] or doc["frames"] != 240:
        raise ValueError("Missing valid preflight")


def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    if digest(a.binary) != SERIAL or digest(a.root / "evidence/spec.md") != table.SPEC:
        raise ValueError("Changed engine or protocol")
    code = sources()
    allowed(a.root, a.phase, a.pilot, code)
    book = read(a.base / "records/design.json", table.DESIGN)
    test = a.phase == "pilot"
    rows = [r for r in book["records"] if r["role"] in {"fit", "dev"} and (r["pilot"] or not test)]
    if len(rows) != (4 if test else 48) or test and any(r["role"] != "fit" for r in rows):
        raise ValueError("Ineligible pair")
    a.path.mkdir()
    results = {}
    failures = 0
    for mode in table.MODES:
        blocks = {}
        for r in rows:
            req = table.request(book, r, mode, 0)
            cfg, _, elements = export.decode(req)
            blocks.setdefault(tuple(elements), []).append((cfg, r))
        for elements, group in blocks.items():
            info = selection.plan(a.weights, group[0][0], list(elements))
            model = selection.load(a.weights, info)
            for _, r in group:
                key = r["key"] + "-" + mode
                try:
                    result = execute(book, r, mode, a.binary, model, info, a.path / key, test)
                except (
                    ValueError,
                    AssertionError,
                    RuntimeError,
                    FloatingPointError,
                    np.linalg.LinAlgError,
                ) as exc:
                    result = dict(passed=False, error=str(exc)[-1200:])
                    failures += 1
                    print("FAILED", key, str(exc)[-470:], flush=True)
                results[key] = dict(
                    pair=r["key"], identity=r["identity"], role=r["role"], mode=mode, **result
                )
            del model
            print(len(results), failures, mode, round(time.monotonic() - start, 2), flush=True)
    if sources() != code:
        raise ValueError("Changed code")
    print(
        save(
            a.path / "index.json",
            dict(
                phase=a.phase,
                pilot=a.pilot,
                source=code,
                spec=table.SPEC,
                design=table.DESIGN,
                engine=SERIAL,
                records=results,
                failures=failures,
            ),
        ),
        flush=True,
    )
    if failures or len(results) != len(rows) * 6:
        raise ValueError("Incomplete rerun")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "weights", "binary", "path"):
        p.add_argument(k, type=Path)
    p.add_argument("phase", choices=("pilot", "development"))
    p.add_argument("--pilot")
    run(p.parse_args())
