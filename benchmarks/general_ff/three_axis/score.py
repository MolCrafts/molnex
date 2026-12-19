"""Compare entire synthetic symmetry scans. No training or selection by a QM value."""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

import reference
from field_response import common as c
from nitrogen_transfer.score import compare
from recorded_sources import sources_for
from three_axis import forecast, labels, moments


def peak(x):
    return float(np.max(np.abs(x)))


def endpoints(row, length):
    values = []
    for h in (-1.0e-7, 0.0, 1.0e-7):
        pairs = forecast.calculate(row, forecast.shape(length, h))
        values.append([(m[0], q[0]) for m, q in pairs])
    out = {}
    for i, name in enumerate(("r1", "smooth")):
        a, b, d = [v[i] for v in values]
        out[name] = dict(
            dipole_eA=peak(a[0] - d[0]),
            quadrupole_eA2=max(peak(a[1] - b[1]), peak(d[1] - b[1])),
            at_plane=peak(b[1]),
        )
    c.require(
        out["smooth"]["dipole_eA"] < 1e-5
        and out["smooth"]["quadrupole_eA2"] < 1e-5
        and out["smooth"]["at_plane"] > 1.0e-8,
        "Wrong limiting moment",
    )
    # Orthogonal changes of basis, odd and even reference permutations, and
    # the Jacobian of the otherwise-suppressed normal dipole at the plane.
    error = 0.0
    q = np.linalg.qr(np.random.default_rng(122337).normal(size=(3, 3)))[0]
    for h in (0.0, 0.20, -0.4):
        x = forecast.shape(length, h, (0.0, 116.0, 247.0))
        mu, the = forecast.calculate(row, x)[1]
        for order in permutations([1, 2, 3]):
            idx = [0, *order]
            for orient in (q, -q):
                a, b = forecast.calculate(row, x[idx] @ orient + [1.0, -0.5, 0.43])[1]
                error = max(
                    error, peak(a - mu[idx] @ orient), peak(b - orient.T @ the[idx] @ orient)
                )
    c.require(error < 1.0e-10, "Frame changed upon relabelling")
    out["permutation"] = error
    return out


def run(root):
    torch.set_num_threads(1)
    d, rows = labels.load(root)
    code = sources_for(root / "records/lock.json")
    c.require(
        d["program"] == code(forecast.__file__)
        and d["axis"] == code(moments.__file__)
        and d["spec"] == c.digest(root / "evidence/spec.md") == moments.SPEC
        and {p.name for p in (root / "qm").iterdir()} == {r["uid"] + "_base.npz" for r in rows},
        "Unsealed scan or missing QM poses",
    )
    graphs = c.read(root / "evidence/predictions.json", d["predictions"])["graphs"]
    summary = {}
    receipts = {}
    for name, g in graphs.items():
        data = [r for r in rows if r["band"] == name]
        c.require(tuple(r["h"] for r in data) == forecast.HEIGHTS, "Incomplete inversion")
        cases = []
        for r in data:
            path = root / "qm" / (r["uid"] + "_base.npz")
            receipts[r["uid"]] = labels.verify(path, r, d)
            with np.load(path, allow_pickle=False) as ref:
                err, _ = compare(r, ref)
                vectors = np.vstack([r["dipoles"], ref["dipole"]]) * reference.DEBYE
            cases.append(dict(height=r["h"], dipole_D=vectors.tolist(), errors=err.tolist()))
        dm = np.asarray([r["dipole_D"] for r in cases])
        errors = np.asarray([r["errors"] for r in cases])
        center = len(cases) // 2
        jump = dm[center + 1, :, 2] - dm[center - 1, :, 2]
        limit = endpoints(g, forecast.MOLECULES[name][2])
        paired = peak(dm[:, 2, 2] + dm[::-1, 2, 2])
        transverse = peak(dm[:, 2, :2])
        c.require(max(paired, transverse) < 1.0e-4, "RKS symmetry check failed")
        summary[name] = dict(
            points=cases,
            mean=errors.mean(0).tolist(),
            near=errors[np.abs(forecast.HEIGHTS) <= 0.025].mean(0).tolist(),
            two_sided_delta_D=jump.tolist(),
            center=limit,
            mirror_error_D=paired,
            transverse_D=transverse,
        )
        print(
            name, "across", jump, "mean errors", errors.mean(0).round(6).tolist(), "center", limit
        )
    c.require(len(receipts) == len({r["file"] for r in receipts.values()}) == 52, "Reused label")
    print(
        c.save(
            root / "records/results.json",
            dict(
                program=c.digest(__file__),
                source=labels.LOCK,
                order=["R1", "C2", "PBE0"],
                metrics=["dipole_D", "esp16", "esp20"],
                synthetic=True,
                trained=False,
                validation_only=True,
                receipts=receipts,
                summary=summary,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
