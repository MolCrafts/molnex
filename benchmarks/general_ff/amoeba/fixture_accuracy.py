"""Separate gas-phase diagnostics from agreement with the native MD engine."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from verify_moments import vectors

DEBYE = 4.803204712570263
COULOMB = 332.0637132991921


def read(path):
    return json.loads(path.read_text())


def uniform_response(x, response):
    """Isolated water. An externally applied uniform field drives all three sites."""
    values = response["alpha_A3"]
    alpha = np.array([values["O"], values["H"], values["H"]])
    blocks = np.zeros((3, 3, 3, 3))
    for i in range(3):
        blocks[i, :, i, :] = np.eye(3) / alpha[i]
        for j in range(i):
            r = x[i] - x[j]
            d = np.linalg.norm(r)
            u = response["thole"] * d**3 / np.sqrt(alpha[i] * alpha[j])
            t = (
                np.eye(3) * (1 - np.exp(-u)) / d**3
                - 3 * np.outer(r, r) * (1 - (1 + u) * np.exp(-u)) / d**5
            )
            blocks[i, :, j, :] = blocks[j, :, i, :] = t
    matrix = blocks.reshape(9, 9)
    if np.linalg.eigvalsh(matrix).min() <= 0:
        raise ValueError("Non-positive response")
    rhs = np.tile(np.eye(3), (3, 1))
    moments = np.linalg.solve(matrix, rhs)
    np.testing.assert_allclose(matrix @ moments, rhs, rtol=0, atol=1e-11)
    return moments.reshape(3, 3, 3).sum(0)


def gas_values(x, p, params):
    q = np.array(params["q_e"])
    mu, tensor = vectors(
        torch.as_tensor(x), torch.as_tensor(params["coefficients"], dtype=torch.double)
    )
    mu, Q = mu.numpy(), tensor.numpy()
    r = p[:, None] - x[None]
    d = np.linalg.norm(r, axis=2)
    phi = (
        q[None] / d
        + np.einsum("pij,ij->pi", r, mu) / d**3
        + 3 * np.einsum("pij,ijk,pik->pi", r, Q, r) / d**5
    )
    return COULOMB * phi.sum(1), q @ x + mu.sum(0)


def calculate(folder, arm):
    targets = read(folder / "qm/pbe0.json")
    path = folder / "qm/geometry.json"
    if targets["geometry"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Changed QM configuration")
    examples = folder / "inputs" / arm
    response = read(examples / "water2/r2-p1/base/request.json")["response"]
    report = dict(
        weights=read(examples / "catalogue.json")["weights"],
        reference=hashlib.sha256((folder / "qm/pbe0.json").read_bytes()).hexdigest(),
        scope="Two fixed monomer geometries, independent of the engine parity tests.",
    )
    for name, geometry in read(path).items():
        cmp = targets[name]
        x = np.array(geometry["x"])
        pts = np.array(geometry["probe"])
        ref = np.array(cmp["dipole_eA"])
        values = {}
        for rank in (0, 1, 2):
            table = read(examples / f"mixed/r{rank}-p0/base/permanent.json")[name]
            y, dip = gas_values(x, pts, table)
            values[str(rank)] = dict(
                esp=float(np.sqrt(np.mean((y - cmp["potential"]) ** 2))),
                dipole_D=float(np.linalg.norm(ref - dip) * DEBYE),
                magnitude_D=float(np.linalg.norm(dip) * DEBYE),
            )
        section = dict(points=len(pts), qm_D=float(np.linalg.norm(ref) * DEBYE), scores=values)
        if name == "H2O":
            a = uniform_response(x, response)
            b = np.array(cmp["fields"][-1]["alpha_A3"])
            section["response"] = dict(
                inherited_A3=a.tolist(),
                isotropic_A3=float(np.trace(a) / 3),
                reference_A3=float(np.trace(b) / 3),
                relative_isotropic=float(np.trace(a) / np.trace(b) - 1),
                tensor_frobenius_A3=float(np.linalg.norm(a - b)),
            )
        report[name] = section
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("arm")
    args = p.parse_args()
    report = calculate(args.folder, args.arm)
    (args.folder / f"analysis/{args.arm}-accuracy.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name in ("H2O", "H2S"):
        print(name, report[name]["scores"])
    print(report["H2O"]["response"])
