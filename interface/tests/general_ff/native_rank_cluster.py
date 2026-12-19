"""Replay the finite templates in a separate LAMMPS executable and retain complete evidence."""

from __future__ import annotations

import argparse
import importlib
import time
from pathlib import Path

import numpy as np
import torch

import native_rank_probe
from native_rank import contact, selection
from nonbonded.identity import digest, save
from rank_cluster import export, panel, validation


def sources():
    modules = (
        "native_rank_probe",
        "native_short_range",
        "native_switches",
        "native_rank.reference",
        "native_rank.frames",
        "native_rank.selection",
        "native_rank.export",
        "native_rank.validation",
        "native_rank.contact",
        "native_rank.fixtures",
        "native_release.finite",
        "nonbonded.induction",
        "nonbonded.pair_export",
        "native_tables.oracle",
        "rank_cluster.export",
        "rank_cluster.panel",
        "rank_cluster.validation",
    )
    return {m: digest(importlib.import_module(m).__file__) for m in modules}


def run_case(entry, binary, req, items, model, info, target):
    source = entry / "input"
    dest = entry / "engine"
    report = export.render(source, req, items, model, info)
    if report["settings"] != selection.flags(req) or report["cluster_spec"] != export.SPEC:
        raise ValueError("Wrong switches or provenance")
    sha = digest(source / "inference.json")
    params, x, f, t = native_rank_probe.engine(source, dest, binary, sha)
    np.savez(entry / "observed.npz", x=x, f=f, thermo=t)
    shift = report["interaction"]
    if params["interaction"] != shift or params["cluster_spec"] != export.SPEC:
        raise ValueError("Wrong zero")
    interaction = t[:, 1] - shift["reference_pe"]
    lines = (dest / "log.lammps").read_text().splitlines()
    (printed,) = [
        float(v.split()[-1]) for v in lines if v.startswith("Rigid interaction kcal/mol ")
    ]
    if not abs(printed - interaction[-1]) <= 1e-9:
        raise ValueError(("Printed value", printed, interaction[-1]))
    comp = validation.compare(params, x, f, t, req["steps"])
    if target is not None and not abs(interaction[0] - target) <= 1e-5:
        raise ValueError(("Unexpected scalar", interaction[0], target))
    return dict(
        passed=True,
        source=sha,
        energy=float(interaction[0]),
        final=printed,
        reference_pe=shift["reference_pe"],
        comparison=comp,
        log=digest(dest / "log.lammps"),
        dump=digest(dest / "frames.dump"),
        arrays=digest(entry / "observed.npz"),
    )


def evaluate(a):
    torch.set_num_threads(1)
    if (
        digest(a.binary) != native_rank_probe.SERIAL
        or digest(a.root / "evidence/protocol.md") != export.SPEC
    ):
        raise ValueError("Unrecognized experiment or engine")
    start = time.monotonic()
    a.path.mkdir()
    records = panel.load(a.rank, a.contacts)
    code = sources()
    program = digest(Path(__file__))
    results = {}
    tasks = {}
    for name, num, mode, req, target in panel.requests(records, a.phase):
        try:
            cfg, items, elements = export.decode(req)
            tasks.setdefault((mode, tuple(elements)), []).append(
                (name, num, req, cfg, items, target)
            )
        except ValueError as exc:
            results[name] = dict(number=num, mode=mode, passed=False, error=str(exc))
    failures = len(results)
    for (mode, elements), batch in tasks.items():
        info = selection.plan(a.weights, batch[0][3], list(elements))
        model = selection.load(a.weights, info)
        for name, num, req, cfg, items, target in batch:
            entry = a.path / name
            entry.mkdir()
            try:
                proof = run_case(entry, a.binary, req, items, model, info, target)
            except (
                ValueError,
                AssertionError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as exc:
                failures += 1
                proof = dict(passed=False, error=str(exc)[-1400:])
                print("FAILED", name, str(exc)[-830:], flush=True)
            results[name] = dict(number=num, mode=mode, **proof)
        del model
        print(
            "processed",
            len(results),
            mode,
            "failed",
            failures,
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    if sources() != code or digest(Path(__file__)) != program:
        raise ValueError("Program changed during the panel")
    print(
        save(
            a.path / "index.json",
            dict(
                phase=a.phase,
                spec=export.SPEC,
                study=contact.STUDY,
                program=program,
                sources=code,
                binary=digest(a.binary),
                records=results,
            ),
        )
    )
    if len(results) != {"pilot": 126, "all": 6168, "example": 18}[a.phase] or failures:
        raise ValueError("Incomplete panel")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "rank", "contacts", "weights", "binary", "path"):
        p.add_argument(name, type=Path)
    p.add_argument("phase", choices=("pilot", "all", "example"))
    evaluate(p.parse_args())
