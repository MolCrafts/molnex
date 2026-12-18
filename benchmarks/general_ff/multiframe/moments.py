"""Exact compression of one ESP surface and the molecular dipole before fitting.

For an atom-charge vector q the ESP mean squared error is
q' G q - 2 b' q + c. Both the uncompressed grid and independent NumPy
and PyTorch probes are checked first. Charges do not enter the target side.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from multiframe.first import TRAIN
from multiframe.latent import roster
from nonbonded.identity import digest, read, save
from qm_report import raw_parameters, tensor
from reference import COULOMB, DEBYE, points


def source(row, surface):
    q, fields = raw_parameters(row)
    x = tensor(row["x"])
    grid = mp.ff.charge.EspGrid(surface, x.numpy(), coulomb=COULOMB)
    shells = mp.ff.charge.SlaterShells(
        fields["shell_population"].numpy(), fields["shell_inverse_width"].numpy()
    )
    moments = mp.ff.charge.AtomicMultipoles(fields["dipole"].numpy(), fields["quadrupole"].numpy())
    y = grid.density_potential(fields["core"].numpy(), shells, moments)
    # Independent direct sum over shells, without packing or rank-dependent masks.
    delta = surface[:, None, :] - np.asarray(row["x"])[None]
    d = np.linalg.norm(delta, axis=2)
    val = np.asarray(row["z"], float)[None, :] / d
    for a, pop, width in row["reference"]["shells"]:
        i = int(a)
        k = d[:, i] * width
        val[:, i] -= pop * (1.0 - (1.0 + k * 0.5) * np.exp(-k)) / d[:, i]
    mu = fields["dipole"].numpy()
    theta = fields["quadrupole"].numpy()
    val += (delta * mu[None]).sum(-1) / d**3
    val += ((delta[:, :, None, :] * theta[None]).sum(-1) * delta).sum(-1) / d**5
    err = float(np.max(abs(COULOMB * val.sum(1) - y)))
    dipole, _ = mp.ff.charge.molecular_moments(x.numpy(), q.numpy(), mu, theta)
    if err > 1e-8 or not np.isfinite(dipole).all():
        raise ValueError("Different MBIS convention")
    return y, dipole, err


def operators(row, surface):
    x = np.asarray(row["x"])
    reference = points(row["z"], x, (1.6,), count=80, phase=0.31)
    np.testing.assert_array_equal(surface, reference)
    if np.max(abs(x.mean(0))) > 1e-9 or len(x) != len(row["z"]) or not len(surface):
        raise ValueError("Expected surface relative to the geometric centre")
    return mp.ff.charge.EspGrid(surface, x, coulomb=COULOMB), x * DEBYE


def compress(op, y, dipole, check):
    grid, x = op
    m = grid.charge_design
    length = len(y)
    if (
        not np.isfinite(y).all()
        or y.shape != (len(m),)
        or not np.isfinite(dipole).all()
        or dipole.shape != (3,)
    ):
        raise ValueError("Bad field labels")
    gram, b, c = grid.charge_quadratic(y)
    mu = dipole * DEBYE
    q = np.asarray(check)
    es = (q @ gram * q).sum(1) - 2 * q @ b + c
    direct = np.square(q @ m.T - y).mean(1)
    delta = float(np.max(abs(es - direct)))
    if delta > 1.0e-8:
        raise ValueError("Changed ESP")
    dip = np.linalg.norm(q @ x - mu, axis=1)
    manual = np.linalg.norm(q @ (x / DEBYE) - dipole, axis=1) * DEBYE
    np.testing.assert_allclose(dip, manual, atol=1e-12, rtol=1e-13)
    return dict(
        gram=gram.ravel(),
        linear=b,
        constant=np.asarray([c]),
        xyz=x,
        moment=mu[None, :],
        count=np.asarray([length], np.int32),
    ), delta


def concatenate(blocks):
    arrays = {k: np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite electrostatics")
    return arrays


def panel(folder, name, stack):
    status = read(folder / "panels.json", TRAIN)
    d = folder / name
    book = read(d / "panel.json", status["panels"][name])
    if (
        book["origin"] != "geometric centre"
        or book["scales"] != [1.0, 1.2, 1.6, 2.0]
        or book["points_sha256"] != digest(d / "points.npz")
    ):
        raise ValueError("Different field surface")
    return stack.enter_context(np.load(d / "points.npz", allow_pickle=False))


@torch.inference_mode()
def stage(root):
    torch.set_num_threads(1)
    data, _ = roster(root)
    blocks = []
    err = 0.0
    test = 0.0
    charge = 0.0
    with ExitStack() as stack:
        archive = panel(root, "independent", stack)
        for i, row in enumerate(data, 1):
            p = archive[row["uid"] + "_base_1.6"]
            op = operators(row, p)
            y, mu, difference = source(row, p)
            ref = np.asarray(row["reference"]["q"])
            formal = np.asarray(row["graph"]["formal"])
            dummy = np.cos(np.arange(len(ref))) * 0.12
            fields, delta = compress(op, y, mu, [ref, formal, ref + dummy - dummy.mean()])
            err = max(err, difference)
            test = max(test, delta)
            charge = max(charge, abs(float(ref.sum() - row["net"])))
            blocks.append(fields)
            if i % 256 == 0:
                print(i, err, test, charge, flush=True)
    packed = concatenate(blocks)
    folder = root / "cache"
    folder.mkdir(exist_ok=True)
    dst = folder / "mbis.npz"
    np.savez(dst, **packed)
    report = dict(
        records=[r["uid"] for r in data],
        input=TRAIN,
        code=digest(Path(__file__)),
        scale=1.6,
        source="THEMol MBIS electronic multipoles converted to physical signs",
        max_field_error=err,
        max_quadratic_error=test,
        max_source_charge_deviation=charge,
        grids=int(packed["count"].sum()),
        arrays=digest(dst),
    )
    print(report["grids"], save(dst.with_suffix(".json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    stage(p.parse_args().root)
