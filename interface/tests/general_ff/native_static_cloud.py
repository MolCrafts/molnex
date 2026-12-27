"""Independent native single points for static charge plus penetration exports."""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch

import native_rank_probe
from native_rank import validation
from nonbonded.identity import digest, read, save
from static_cloud import export, lookup, panel, reproduce


def validate_graphs(weights, path):
    req = panel.graphs()
    report = export.execute(weights, req, path)
    sites = read(path / "sites.json", report["table"])
    table = sites["molecules"]
    if (
        report["graphs"] != 3
        or report["copies"] != 4
        or report["graph_calls_per_step"]
        or report["signed"] != lookup.SIGNED
        or sites["index"] != [1, 2, 1, 3]
        or "deck" in report
        or digest(path / "sites.tsv") != sites["sites"]
    ):
        raise ValueError("Changed graph cache or selection")

    def rows(row):
        return sorted(zip(row["z"], row["q"], row["core"], row["grid"], strict=True))

    np.testing.assert_allclose(rows(table[0]), rows(table[2]), atol=1e-10, rtol=0)
    return digest(path / "inference.json")


def test_case(entry, binary, req, items, smiles, info, model):
    src = entry / "input"
    out = entry / "engine"
    report = export.render(src, req, items, smiles, model, info)
    proof = digest(src / "inference.json")
    if (
        report["graphs"] != len(set(smiles))
        or report["copies"] != len(smiles)
        or report["signed"] != lookup.SIGNED
        or report["settings"] != lookup.SETTINGS
    ):
        raise ValueError("Reused a different model")
    params, x, f, t = native_rank_probe.engine(src, out, binary, proof)
    record = validation.compare(params, x, f, t, 0)
    np.savez(entry / "observed.npz", x=x, f=f, thermo=t)
    ions = {}
    for name, table in params["molecules"].items():
        ions[name] = (table, items[name][1])
    reference = sum(
        float(reproduce.predict(left, right, np.concatenate((a, b), axis=1))[0])
        for (left, a), (right, b) in itertools.combinations(ions.values(), 2)
    )
    energy = float(t[0, 1])
    if not abs(energy - reference) <= 1e-5:
        raise ValueError(("NumPy cloud mismatch", energy, reference))
    return dict(
        passed=True,
        source=proof,
        log=digest(out / "log.lammps"),
        dump=digest(out / "frames.dump"),
        arrays=digest(entry / "observed.npz"),
        energy=energy,
        reference=reference,
        comparison=record,
        point=float(t[0, 2]),
        penetration=float(t[0, 3]),
    )


def run(a):
    torch.set_num_threads(1)
    check = read(a.root / "evidence/reproduce.json", a.reproduced)
    code = {
        k.__name__: digest(Path(k.__file__))
        for k in (lookup, export, panel, reproduce, native_rank_probe, validation)
    }
    program = digest(Path(__file__))
    sha = digest(a.binary)
    if (
        check["lookup"] != code["static_cloud.lookup"]
        or check["program"] != code["static_cloud.reproduce"]
        or check["release"] != lookup.SIGNED
        or digest(a.root / "evidence/spec.md") != lookup.SPEC
        or sha != native_rank_probe.SERIAL
    ):
        raise ValueError("Missing valid reproduction")
    if a.phase == "full":
        if not a.pilot or not a.sha:
            raise ValueError("Need pilot")
        trial = read(a.pilot / "index.json", a.sha)
        if (
            trial["program"] != program
            or trial["sources"] != code
            or trial["phase"] != "pilot"
            or len(trial["records"]) != 18
            or not all(r["passed"] for r in trial["records"].values())
        ):
            raise ValueError("Need a successful pilot under identical code")
    start = time.monotonic()
    a.path.mkdir()
    graph = validate_graphs(a.root / "weights", a.path / "graphs")
    batches = {}
    results = {}
    for name, number, req in panel.requests(a.contacts, a.phase):
        try:
            elements, smiles, items = export.decode(req)
            batches.setdefault(tuple(elements), []).append((name, number, req, smiles, items))
        except ValueError as e:
            results[name] = dict(number=number, passed=False, error=str(e))
    for elements, cases in batches.items():
        info = lookup.plan(a.root / "weights", list(elements))
        model = lookup.load(a.root / "weights", info)
        for name, number, req, smiles, items in cases:
            path = a.path / name
            path.mkdir()
            try:
                case = test_case(path, a.binary, req, items, smiles, info, model)
            except (
                ValueError,
                AssertionError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as exc:
                case = dict(passed=False, error=str(exc)[-1200:])
                print("FAILED", name, str(exc)[-480:], flush=True)
            results[name] = dict(number=number, **case)
        del model
        print(
            "processed",
            len(results),
            sum(not r["passed"] for r in results.values()),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    print(
        save(
            a.path / "index.json",
            dict(
                phase=a.phase,
                spec=lookup.SPEC,
                reproduction=a.reproduced,
                engine=sha,
                program=program,
                sources=code,
                graphs=graph,
                pilot=a.sha,
                records=results,
            ),
        )
    )
    if len(results) != {"pilot": 18, "full": 514}[a.phase] or not all(
        v["passed"] for v in results.values()
    ):
        raise ValueError("Audit failure")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "path", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("reproduced")
    p.add_argument("phase", choices=("pilot", "full"))
    p.add_argument("--pilot", type=Path)
    p.add_argument("--sha")
    run(p.parse_args())
