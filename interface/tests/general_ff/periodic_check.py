"""Independent Ewald verification of the frozen direct/project charge tables."""

from __future__ import annotations

import argparse
import math
import re
import subprocess
from pathlib import Path

import molpy as mp
import numpy as np
from scipy.special import erfc

from native_tables import frames
from train import save_json

L = 32.0
MODES = ("direct", "project", "project_body")
ACCURACIES = (1e-4, 1e-6, 1e-8, 1e-10)


def ewald(x, q, scale, alpha, ke, box=L):
    """Tin-foil cubic cell. Sum over both signs of each reciprocal lattice vector."""
    if abs(q.sum()) > 1e-10:
        raise ValueError("Not a neutral cell")
    r = mp.Box.cube(box).pairwise_delta(x, x).transpose(1, 0, 2)
    d = mp.op.vector_lengths(r)
    np.fill_diagonal(d, 1.0)
    pair = np.outer(q, q)
    np.fill_diagonal(pair, 0.0)
    # The nearest omitted image has d >= box/2. alpha >= .36 makes its contribution tiny.
    diff = erfc(alpha * d) - (1 - scale)
    e = 0.5 * (pair * diff / d).sum() - alpha / math.sqrt(math.pi) * (q @ q)
    radial = diff / d**3 + 2 * alpha / math.sqrt(math.pi) * np.exp(-((alpha * d) ** 2)) / d**2
    f = ((pair * radial)[:, :, None] * r).sum(1)
    lattice = np.mgrid[-25:26, -25:26, -25:26].reshape(3, -1).T
    norm2 = np.sum(lattice**2, axis=1)
    vectors = lattice[(norm2 > 0) & (norm2 <= 25**2)] * (2 * math.pi / box)
    for i in range(0, len(vectors), 4096):
        k = vectors[i : i + 4096]
        k2 = (k * k).sum(1)
        factor = 2 * math.pi / box**3 * np.exp(-k2 / (4 * alpha**2)) / k2
        phase = x @ k.T
        c, s = np.cos(phase), np.sin(phase)
        re, im = q @ c, q @ s
        e += factor @ (re**2 + im**2)
        f += 2 * q[:, None] * (((s * re - c * im) * factor) @ k)
    return float(ke * e), ke * f


def inputs(parent, folder):
    folder.mkdir(parents=True, exist_ok=False)
    frame = frames.numbered(parent / "system.data", 39)
    frame.box = mp.Box.cube(L)
    (folder / "system.data").write_bytes(frames.encode(frame, amoeba=False))
    setting = (parent / "system.in.settings").read_text()
    setting, n = re.subn(
        r"(?m)^pair_style lj/cut/coul/cut .+$", "pair_style lj/cut/coul/long 12", setting
    )
    if n != 1:
        raise ValueError("Unexpected pair style")
    (folder / "system.in.settings").write_text(setting)
    dielectric = next(
        line
        for line in (parent / "system.in").read_text().splitlines()
        if line.startswith("dielectric ")
    )
    body = f"""units real
atom_style full
boundary p p p
neighbor 2 nsq
read_data system.data
include system.in.settings
{dielectric}
pair_modify table 0
group cat id 19:23
group ani id 24:30
displace_atoms cat move -5.5 0 0 units box
displace_atoms ani move 15 0 0 units box
kspace_style ewald ${{accuracy}}
thermo_style custom step pe ecoul elong
thermo_modify norm no
run 0
print "$(ecoul+elong:%.17g)" file energy
write_dump all custom forces id fx fy fz modify sort id format float %.17g
"""
    (folder / "system.in").write_text(body)
    frame = mp.io.read_lammps_data(folder / "system.data")
    a = frame["atoms"]
    x = frame.coords.copy()
    np.testing.assert_array_equal(a["id"], np.arange(1, 40))
    x[18:23, 0] -= 5.5
    x[23:30, 0] += 15.0
    if x.min() <= 0 or x.max() >= L:
        raise ValueError("Wrapped molecule")
    hops = mp.Topology.from_frame(frame).distance_matrix()
    scale = np.where((hops < 0) | (hops > 3), 1.0, np.where(hops == 3, 1 / 1.2, 0.0))
    q = np.array(a["charge"])
    ke = 332.06371 / float(dielectric.split()[1])
    ref = ewald(x, q, scale, 0.36, ke)
    test = ewald(x, q, scale, 0.42, ke)
    diff = [abs(ref[0] - test[0]), float(np.max(np.abs(ref[1] - test[1])))]
    if max(diff) > 1e-8:
        raise ValueError(diff)
    return ref, diff


def run(parent, folder, lmp):
    refs = {}
    out = {}
    results = {}
    for mode in MODES:
        dest = folder / mode
        refs[mode], diff = inputs(parent / mode, dest)
        out[mode] = dict(reference=refs[mode][0], reference_convergence=diff, errors=[])
        results[mode] = []
        for acc in ACCURACIES:
            r = subprocess.run(
                [lmp, "-in", "system.in", "-var", "accuracy", str(acc), "-log", "none"],
                cwd=dest,
                env=dict(PATH="/usr/bin:/bin", HOME=str(dest), OMP_NUM_THREADS="1"),
                timeout=120,
                text=True,
                capture_output=True,
            )
            if r.returncode:
                raise RuntimeError((r.stdout + r.stderr)[-900:])
            e = float((dest / "energy").read_text())
            f = frames.single_dump(dest / "forces", ("id", *frames.FORCE), 39, step=0)
            results[mode].append(f[:, 1:])
            out[mode]["errors"].append(abs(e - refs[mode][0]))
    out["accuracy"] = ACCURACIES
    for mode, label in [
        ("project", "force_delta_errors"),
        ("project_body", "body_force_delta_errors"),
    ]:
        force = refs[mode][1] - refs["direct"][1]
        observed = np.stack(results[mode]) - np.stack(results["direct"])
        out[label] = np.abs(observed - force).max((1, 2)).tolist()
    save_json(out, folder / "checks.json")
    print(out)
    errors = [out[k]["errors"][-1] for k in MODES] + [
        out["force_delta_errors"][-1],
        out["body_force_delta_errors"][-1],
    ]
    if not max(errors) <= 1e-4:
        raise ValueError("Periodic test outside tolerance")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mixture", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("lmp", type=Path)
    args = p.parse_args()
    run(args.mixture.resolve(), args.folder.resolve(), args.lmp.resolve())
