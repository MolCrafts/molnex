"""Cross-check periodic AMOEBA between direct LAMMPS and MolPy's LammpsEngine."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import run_with_molpy
from native_rigid_cost import BINARY, LIBRARY
from native_switches import run_engine
from nonbonded.identity import digest, read, save
from polar_box import audit, export, fixtures, pins, reference


def inputs(folder, index, version):
    h = read(folder / "inference.json", index["cases"][folder.name])
    req = read(folder / "request.json", h["request"])
    deck = read(folder / "deck.json", h["deck"])
    params = read(folder / "parameters.json", deck["parameters"])
    other = read(folder / "mp/summary.json")
    if (
        h["version"] != version
        or h["signed"] != export.weights.SEALED[version]
        or h["spec"] != export.SPEC
        or h["graphs"] != len(req["templates"])
        or h["graph_calls_per_step"] != 0
        or deck["network_calls_per_step"] != 0
        or deck["mesh"] != list(pins.MESH)
        or deck["solver"] != "amoeba-pme"
        or deck["steps"] != (16 if folder.name in ("mix", "water") else 0)
        or other["inputs"] != deck["files"]
        or other["steps"] != deck["steps"]
        or set(deck["files"]) != set(export.FILES)
        or any(
            digest(d / k) != v for d in (folder, folder / "mp") for k, v in deck["files"].items()
        )
        or deck["charges"] != digest(folder / "charges.tsv")
        or params["frozen"] != h["signed"]
    ):
        raise ValueError(f"Inconsistent input for {folder.name}")
    return req, deck, params


def compare(a, path, index):
    req, deck, params = inputs(path, index, a.version)
    mp = audit.frames(path / "mp", deck, params)
    signed = a.kind == "direct"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        try:
            run_engine(path, work, export.FILES, a.lmp, a.lib)
        finally:
            if (work / "log.lammps").is_file():
                (path / (a.kind + ".log")).write_bytes((work / "log.lammps").read_bytes())
        direct = audit.frames(work, deck, params)
    deviations = {
        k: audit.peak(u - v)
        for k, u, v in zip(("x", "f", "thermo"), mp[:3], direct[:3], strict=True)
    }
    if max(deviations.values()) > (1e-10 if signed else 1.0e-6):
        raise ValueError((path.name, deviations))
    check, arr = audit.compare(deck, params, req, direct, signed and path.name == "water")
    traj = path / (a.kind + ".npz")
    np.savez_compressed(traj, **arr)
    check.update(
        deck=index["cases"][path.name],
        log=digest(path / (a.kind + ".log")),
        archive=digest(traj),
        mp_log=digest(path / "mp/log.lammps"),
        mp_dump=digest(path / "mp/frames.dump"),
        mp_loop_s=mp[-1],
        reproduction=deviations,
    )
    print(path.name, check["passed"], check["energies"], check["force"], deviations, flush=True)
    return check, arr, params


def main(a):
    torch.set_num_threads(1)
    path = a.root / "cases" / a.version / "check"
    index = read(path / "index.json", a.stamp)
    if (
        not a.stamp
        or index["version"] != a.version
        or index["mesh"] != list(pins.MESH)
        or set(index["cases"]) != {"mix", "shifted", "reordered", "water"}
        or index["program"] != digest(Path(export.__file__))
        or index["fixtures"] != digest(Path(fixtures.__file__))
        or digest(a.root / "evidence/mesh.md") != audit.CRITERIA
        or digest(a.root / "evidence/spec.md") != export.SPEC
        or digest(a.root / "records/pilot-pilot5.json") != audit.CALIBRATION
        or digest(a.lmp) != a.binary
    ):
        raise ValueError("Changed binary, study or examples")
    if a.kind == "direct":
        if a.binary != BINARY or digest(a.lmp.parent / "liblammps.so") != LIBRARY:
            raise ValueError("Use the same binary as the MolPy run")
    elif a.binary == BINARY:
        raise ValueError("The second build must be distinct")
    state = {k: compare(a, path / k, index) for k in ("water", "mix", "shifted", "reordered")}
    m, arrays, params = state["mix"]
    box = params["box_A"]
    starts = [q["start_id"] - 1 for q in params["instances"][1:]]
    indices = np.arange(m["atoms"])
    reverse = np.concatenate(np.split(indices, starts)[::-1])
    symmetry = dict(
        shifted=audit.sensitivity(arrays, state["shifted"][1], box, [4.85, -11.225, 1.4], indices),
        reordered=audit.sensitivity(arrays, state["reordered"][1], box, [0, 0, 0], reverse),
    )
    contact = m["checks"]["contacts"]
    passed = (
        all(q[0]["passed"] for q in state.values())
        and all(q["passed"] for q in symmetry.values())
        and min(contact[k] for k in ("near", "switch", "outside", "wrapped")) > 0
    )
    result = dict(
        cases={k: q[0] for k, q in state.items()},
        version=a.version,
        binary=a.binary,
        criteria=audit.CRITERIA,
        calibration=audit.CALIBRATION,
        index=a.stamp,
        library=LIBRARY if a.kind == "direct" else None,
        sensitivity=symmetry,
        passed=passed,
        solver=digest(Path(reference.__file__)),
        analysis=digest(Path(audit.__file__)),
        exporter=index["program"],
        program=digest(Path(__file__)),
        molpy=digest(Path(run_with_molpy.__file__)),
    )
    print(symmetry)
    print(save(path / (a.kind + ".json"), result))
    if not passed:
        raise ValueError("Periodic AMOEBA verification failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("version")
    p.add_argument("stamp")
    p.add_argument("lmp", type=Path)
    p.add_argument("--kind", choices=("direct", "fftw"), default="direct")
    p.add_argument("--binary", default=BINARY)
    p.add_argument("--lib", default="")
    main(p.parse_args())
