"""LAMMPS readback of fixed multipoles under coordinate and cell-strain probes.

Displacements are numerical derivative tests of the intermolecular model.
The exported monomer energy zero has no role in the finite differences.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_graph_frame as graph
from field_response import common as c
from graph_frame import convert
from native_rank.validation import peak
from native_scans import table
from offline import outputs
from split_readout.kernel import checked

ENGINE = "ec5cdf3110c18d4f3db20b73af8738b7485acd6c7b8a84fa7263136daf57cb86"
NKT = 68568.415  # LAMMPS real, src/update.cpp for 30 Sep 2026
COMPONENTS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
TAGS = ("dev-2599", "confirm-2913", "confirm-3163", "dev-2863")
DELTA = 1.0e-5


def directions(params):
    xyz = np.asarray(params["initial"])
    sites = set()
    for item in params["axis_policy"]["recovered"]:
        atom = item["atom_id"]
        row = params["molecules"][item["molecule"]]
        frame = row["frames"][row["tinker"].index(atom)]
        sites.add(atom - 1)
        sites.update(row["tinker"][k] - 1 for k in frame["atoms"])
    # A completely stock path uses the same displacements as a control.
    if not sites:
        sites = {0, 1, len(xyz) - 2, len(xyz) - 1}
    rng = np.random.default_rng(80225)
    distorted = xyz + rng.uniform(-0.012, 0.012, size=xyz.shape)
    rel = distorted - distorted.mean(axis=0)
    tests = []
    for i in sorted(sites):
        for j in range(3):
            d = np.zeros_like(xyz)
            d[i, j] = 1.0
            tests.append(d)
    for i, j in COMPONENTS:
        d = np.zeros_like(xyz)
        d[:, i] += 0.5 * rel[:, j]
        d[:, j] += 0.5 * rel[:, i]
        tests.append(d)
    directions = np.array(tests)
    trials = distorted + DELTA * np.stack([directions, -directions], axis=1).reshape(-1, *xyz.shape)
    return np.concatenate(([xyz, distorted], trials)), sorted(sites)


def prepare(ready, xyz):
    info, deck = outputs.readback(ready)
    script = ready / "system.in"
    code = table.rerun(script.read_text())
    checked(
        code.count(" v_interaction\n") == 1 and code.count("thermo_style custom") == 1,
        "Unrecognized pressure readout",
    )
    code = code.replace(
        "thermo_style custom", "compute stress all pressure NULL virial\nthermo_style custom"
    ).replace(" v_interaction\n", " vol " + " ".join(f"c_stress[{i}]" for i in range(1, 7)) + "\n")
    script.write_text(code)
    box = table.bounds((ready / "system.data").read_text())
    poses = ready / "poses.dump"
    poses.write_text(table.dump(xyz, box))
    return deck["files"] | {p.name: c.digest(p) for p in (script, poses)}


def decode(path, log, xyz):
    lines = log.splitlines()
    (i,) = [
        k
        for k, s in enumerate(lines)
        if s.split()[:2] == ["Step", "PotEng"] and s.split()[-1] == "c_stress[6]"
    ]
    count = len(xyz)
    values = np.loadtxt(lines[i + 1 : i + 1 + count], ndmin=2)
    checked(
        values.shape == (count, 16) and np.isfinite(values).all() and values[:, 9].min() > 0,
        "Invalid stress data",
    )
    slim = "\n".join(" ".join(s.split()[:9]) for s in lines[i : i + count + 1])
    x, f, t = graph.reader.frames(path / "frames.dump", slim, xyz.shape[1], count - 1, True)
    np.testing.assert_allclose(x, xyz, rtol=0, atol=1.0e-11)
    return x, f, t, values[:, 10:] * values[:, 9:10] / NKT


def work(params, sites, x, f, t, reported):
    error = graph.errors(params, x, f, t)
    rel = x - x.mean(axis=1, keepdims=True)
    product = np.einsum("kni,knj->kij", rel, f)
    tensor = np.stack([0.5 * (product[:, i, j] + product[:, j, i]) for i, j in COMPONENTS], axis=1)
    derivative = -(t[2::2, 1] - t[3::2, 1]) / (2 * DELTA)
    predicted = f[1, sites].reshape(-1)
    checked(len(predicted) + 6 == len(derivative), "Missing displacement")
    error.update(
        fd_atom=peak(predicted - derivative[:-6]),
        fd_strain=peak(derivative[-6:] - reported[1]),
        fd_tensor=peak(derivative[-6:] - tensor[1]),
        virial=peak(tensor - reported),
        change=peak(f[1] - f[0]),
    )
    return dict(
        error=error,
        atom_ids=[int(i + 1) for i in sites],
        frames=len(x),
        virial=reported[1].tolist(),
        moment=tensor[1].tolist(),
        strain=derivative[-6:].tolist(),
        difference=(derivative[:-6] - predicted).tolist(),
    )


def case(ready, binary, dest):
    info, deck = outputs.readback(ready)
    params = c.read(ready / "parameters.json", deck["parameters"])
    xyz, sites = directions(params)
    files = prepare(ready, xyz)
    tmp = ready.parent / "engine"
    text, proof = graph.runner.engine_case(binary, ready, tmp, files, len(xyz))
    result = work(params, sites, *decode(tmp, text, xyz))
    dest.mkdir()
    for k in ("system.in", "system.prm", "poses.dump", "frames.dump", "log.lammps"):
        (tmp / k).rename(dest / k)
    return dict(
        result,
        files=files,
        engine=proof,
        sites=len(info["axes"]["recovered"]),
        per_frame=deck["network_calls_per_step"],
    )


def run(a):
    torch.set_num_threads(1)
    proof = graph.signature(a.root, a.binary)
    full = c.read(a.root / "records/engine.json", ENGINE)
    checked(proof == full["signature"], "Wrong graph version")
    a.work.mkdir()
    records = {}
    for mode in "JSP":
        for tag in TAGS:
            label = mode + "-" + tag
            row = full["records"][label]
            src = a.suite / label
            checked(c.digest(src / "inference.json") == row["source"], "Changed original")
            with tempfile.TemporaryDirectory(dir=a.work) as tmp:
                tmp = Path(tmp)
                token = convert.convert(src, tmp / "raw")
                checked(token == row["converted"], "Changed graph deck")
                ready = tmp / "compact"
                outputs.compact(tmp / "raw", ready)
                r = case(ready, a.binary, a.work / label)
            print(label, r["frames"], r["error"])
            records[label] = r
    maxes = {k: max(t["error"][k] for t in records.values()) for k in r["error"]}
    payload = dict(
        records=records,
        maximum=maxes,
        frames=sum(v["frames"] for v in records.values()),
        program=c.digest(__file__),
        source=ENGINE,
        step=DELTA,
        real=NKT,
    )
    print(c.save(a.work / "observed.json", payload))
    for k, v in maxes.items():
        if k == "change":
            checked(v > 1.0e-3, "Unchanged forces")
        else:
            tol = 1.0e-5 if k in ("energy", "terms") else 1.0e-4
            checked(0 <= v < tol, (k, v, tol))
    print(c.save(a.root / "records/work.json", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "suite", "binary", "work"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
