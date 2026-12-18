"""Paired LAMMPS evaluations of the actual atomic force difference. No integration."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

import native_rerun
from angle_native import morse
from angular_profile import samples
from directional_fit import native
from native_angle_release import engine_case
from native_profile import check_config
from nonbonded.identity import digest, read, save


def formula(x, indices, c):
    pos = torch.tensor(np.asarray(x), dtype=torch.float64, requires_grad=True)
    triplet = pos[:, list(indices)]
    radial, angular, switch, _ = morse.pieces(triplet, native.values(c))
    r = (triplet[:, 1] - triplet[:, 2]).norm(dim=-1)
    energy = radial * angular * switch + c["amplitude"] * torch.exp(-c["beta"] * (r - 2.5))
    (grad,) = torch.autograd.grad(energy.sum(), pos)
    return energy.detach().numpy(), -grad.detach().numpy()


def peak(v):
    return float(np.max(np.abs(v)))


def evaluate(engine, source, dst, row, plan, q, base, arm, w):
    cid = native.ELEMENTS.index(row["element"])
    c = native.coefficients(row["element"], q, arm, w[cid])
    original = (source / "scan/system.in").read_text()
    if native.attach(original, row, None) != original:
        raise ValueError("Inactive feature changed deck")
    changed = native.attach(original, row, c)
    work = dst / "scan"
    work.mkdir(parents=True)
    (dst / "first").mkdir()
    for k in ("inference.json", "deck.json", "parameters.json"):
        shutil.copyfile(source / "first" / k, dst / "first" / k)
    for f, h in plan["files"].items():
        if f != "system.in":
            shutil.copyfile(source / "scan" / f, work / f)
            if digest(work / f) != h:
                raise ValueError(f)
    (work / "system.in").write_text(changed)
    files = dict(plan["files"], **{"system.in": digest(work / "system.in")})
    text, outputs = engine_case(engine, work, dst / "engine", files, len(row["poses"]))
    _, x, f, t, e = native_rerun.reload(dst, plan, text)
    np.testing.assert_array_equal(x, base["x"])
    delta, forces = formula(x, row["triplet"], c)
    check = dict(
        energy=peak(e - base["energy"] - delta),
        forces=peak(f - base["f"] - forces),
        electrostatic=peak(t[:, [2, 7, 8]] - base["thermo"][:, [2, 7, 8]]),
        overlay=peak(t[:, 3] - base["thermo"][:, 3] - delta),
        net=peak(f.sum(1)),
    )
    if not all(0 <= x < 1e-5 for x in check.values()):
        raise ValueError((row["key"], arm, check))
    path = dst / "observed.npz"
    np.savez(path, x=x, f=f, thermo=t, energy=e, extra=delta)
    return dict(
        parameters=c,
        inputs=files,
        outputs=outputs,
        maximum=check,
        values=e.tolist(),
        arrays=digest(path),
        frames=len(x),
        graph_calls=0,
    )


def header(root, engine):
    native.validate_morse()
    if digest(root / "evidence/training.md") != native.PROTOCOL:
        raise ValueError("Changed signed plan")
    return dict(
        base=check_config(engine),
        readout=digest(Path(native.__file__)),
        runner=digest(Path(__file__)),
    )


def pilot(root, profile, original, previous, engine, dst):
    torch.set_num_threads(1)
    provenance = header(root, engine)
    book = read(previous / "index.json", native.BASE)
    _, rows = samples.join(profile, original)
    picked = [r for r in rows if r["pilot"] and r["role"] == "fit"]
    if (
        len(picked) != 4
        or not book["passed"]
        or book["phase"] != "development"
        or book["engine"] != samples.ENGINE
    ):
        raise ValueError("Invalid pilot set")
    results = {}
    dst.mkdir()
    for row in picked:
        k = row["key"]
        source = previous / k / "p2"
        data = native.load_source(source, row, book["records"][k])
        for arm in native.NAMES:
            label = k + "-" + arm
            result = evaluate(engine, source, dst / label, row, *data, arm, native.probe(arm))
            results[label] = result
            print(label, result["maximum"], flush=True)
    if provenance != header(root, engine) or sum(r["frames"] for r in results.values()) != 960:
        raise ValueError("Changed sources or missing frames")
    print(
        save(
            dst / "index.json",
            dict(
                protocol=native.PROTOCOL,
                source=provenance,
                records=results,
                base=native.BASE,
                passed=True,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "profile", "original", "previous", "engine", "dst"):
        p.add_argument(k, type=Path)
    pilot(**vars(p.parse_args()))
