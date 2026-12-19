"""Per-graph response references and independent derivative checks. No trimer labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import response_verify

from field_response import common as c
from field_response import induced as m

GRAPHS = "3f3415b9e717bfb8307258ede1c7b985db9e88090073b2e97ec247ab89dface4"
PILOT = "26676ee8bbfb8ce3a9775752a419aeca4a68b37ebf3392e2eb96cece16ab30de"


def quantum_records(root, parts):
    roster = c.roster(root, GRAPHS)
    rows = roster["records"]
    here = Path(__file__).resolve().parent
    c.require(
        c.digest(here / "data.py") == roster["program"]
        and roster["source"] == "4c167c9312ea004db87351c7a957cea06d6d67829ed4bb7a71e8be8e9ee86114",
        "Geometry program changed",
    )
    pilot = c.read(root / "records/pilot.json", PILOT)
    meta = pilot["header"]
    c.require(
        meta["graphs"] == GRAPHS
        and meta["common"] == c.digest(c.__file__)
        and meta["spec"] == c.SPEC
        and meta["source"] == c.digest(here / "quantum.py")
        and meta["method"]["length_A"] == c.LENGTH
        and set(pilot["outputs"]) == {"00", "01"}
        and len(parts) == 2
        and len(set(parts)) == 2,
        "Wrong quantum program or pilot",
    )
    stamps = dict(pilot["outputs"])
    for j, h in enumerate(parts):
        part = c.read(root / f"records/part-2-{j}.json", h)
        c.require(
            part["approval"] == PILOT
            and part["header"] == meta
            and set(part["outputs"]) == {f"{i:02d}" for i in range(2 + j, len(rows), 2)},
            "Incomplete response data",
        )
        stamps.update(part["outputs"])
    c.require(len(rows) == len(stamps) == 24, "Coverage mismatch")
    for i, row in enumerate(rows):
        h = stamps[f"{i:02d}"]
        rec = c.read(root / f"qm/{i:02d}.json", h)
        c.require(rec["index"] == row["index"] == i and rec["header"] == meta, "Mismatched graph")
        yield row, rec, h


def validate(rec):
    t = np.asarray(rec["tensor"], float)
    num = rec["numerics"]
    c.require(
        t.shape == (8, 8)
        and np.isfinite(t).all()
        and abs(t - t.T).max() < 1.0e-10
        and num["lowest"] > 0
        and abs(np.linalg.eigvalsh(t).min() - num["lowest"]) < 1.0e-10
        and num["residual"] < 1.0e-7
        and num["asymmetry"] < 2.0e-6
        and num["charge"] < 1.0e-8
        and num["gap"] > 0
        and rec["scf"]["electrons"] < 1.0e-7
        and len(rec["fd"]) == (2 if rec["index"] < 2 else 0)
        and all(q["delta"] < 0.002 for q in rec["fd"]),
        "Unverified quantum result",
    )
    return t


def verify(row, result):
    x = np.asarray(row["xyz"])
    op = m.Operator(x)
    rng = np.random.default_rng(137 + row["index"])
    rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    transfer = np.zeros((8, 8))
    transfer[:3, :3] = rot.T
    basis = c.basis()
    transfer[3:, 3:] = np.einsum("nij,mij->nm", basis, rot.T @ basis @ rot)
    order = rng.permutation(len(x))
    transformed = m.Operator(x[order] @ rot.T + [2.5, -7.5, 1.25])
    stats = dict(independent=0.0, residual=0.0, symmetry=0.0, derivative=0.0, trace=0.0)
    low = []
    iso = m.isotropic(np.asarray(result["target"]))
    d = rng.standard_normal(len(x))
    d /= np.linalg.norm(d)
    for mode, item in result["values"].items():
        a = np.asarray(item["alpha"])
        expected = np.asarray(item["tensor"])
        ref, res, eig = response_verify.solve(x, a)
        low.append(eig)
        stats["independent"] = max(stats["independent"], float(abs(ref - expected[:3, :3]).max()))
        stats["residual"] = max(stats["residual"], float(res))
        if mode.endswith("_iso"):
            stats["trace"] = max(stats["trace"], abs(m.isotropic(ref) - iso))
        k, dk = op.solve(a)
        new, dnew = transformed.solve(a[order])
        stats["symmetry"] = max(
            stats["symmetry"],
            float(abs(new - transfer.T @ k @ transfer).max()),
            float(abs(dnew - transfer.T @ dk[order] @ transfer).max()),
        )
        # A central difference in site parameters, separate from the electronic field pilot.
        step = 1e-5
        fd = (op.solve(a + step * d, False) - op.solve(a - step * d, False)) / (2 * step)
        stats["derivative"] = max(
            stats["derivative"], float(abs(fd - np.einsum("i,ijk->jk", d, dk)).max())
        )
    c.require(
        stats["derivative"] < 1e-6
        and max(v for k, v in stats.items() if k != "derivative") < 1e-9
        and min(low) > 0,
        "Site derivative, covariance, stability or uniform response mismatch",
    )
    return dict(stats, minimum_eigenvalue=float(min(low)))


def run(root, parts):
    results = []
    for row, rec, h in quantum_records(root, parts):
        result = m.calibrate(row, validate(rec))
        audit = verify(row, result)
        results.append(dict(result, checks=audit, quantum=h))
        print(
            row["index"],
            [(k, v["rank"], v["variables"]) for k, v in result["info"].items()],
            {k: round(v["relative"], 4) for k, v in result["values"].items()},
            flush=True,
        )
    print(
        c.save(
            root / "records/fits.json",
            dict(
                spec=c.SPEC,
                graphs=GRAPHS,
                pilot=PILOT,
                parts=parts,
                source=c.digest(__file__),
                induced=c.digest(m.__file__),
                baseline=c.digest(response_verify.__file__),
                records=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs=2)
    run(**vars(p.parse_args()))
