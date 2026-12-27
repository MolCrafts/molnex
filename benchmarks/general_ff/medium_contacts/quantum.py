"""Single-point energies and relative analytic forces for pre-registered rigid dimers."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import molpy as mp
import numpy as np
from scipy.linalg import block_diag

from generalization import dft
from rigid_force import gradient
from rigid_force import references as ref
from rigid_force.references import digest, read, write

SPEC = "e6840724e36021bbf8a64feba96ff1ea0f22a513739a5129243d3686b344bf7c"
DESIGN = "3a6f82bb9fca49a5bc1118465d5c9bd9156568ec3d4c6db2b7ef86ee561888d4"
DFT = "1b115dd243390cd0b226b4915152a3a126863b5468a9bb389f889a367af99d78"
LIMITS = dict(energy=0.001, force=0.005, net=0.002)


def manifest(root):
    if (
        digest(root / "evidence/spec.md") != SPEC
        or digest(Path(dft.__file__)) != DFT
        or digest(Path(gradient.__file__)) != ref.GRAD
    ):
        raise ValueError("Changed reference or protocol")
    doc = read(root / "records/design.json", DESIGN)
    if doc["spec"] != SPEC or len(doc["probes"]) != 6 or len(doc["records"]) != 3264:
        raise ValueError("Missing panel or wrong specification")
    calibration = {r["key"] for r in doc["records"] if r["split"] == "fit" and r["block"] < 8}
    if (
        len(calibration) != 512
        or len({k for k, _ in doc["probes"]}) != 6
        or any(k not in calibration or j not in range(3) for k, j in doc["probes"])
    ):
        raise ValueError("Unexpected calibration split or size")
    return doc


def geometry(data, uid):
    a = data["orientations"][uid]
    spec = data["monomers"][a["id"]]
    x = np.array(a["x"], float)
    if x.shape != (spec["n"], 3) or not np.isfinite(x).all():
        raise ValueError("Unusable geometry")
    return spec["z"], x, spec["basis"]


def monomer(data, uid, gpu):
    z, x, basis = geometry(data, uid)
    r, dm = dft.scf(z, x, dft.method(), gpu)
    if r["nao"] != basis or not 1 <= r["cycles"] <= 80 or dm.shape != (basis, basis):
        raise ValueError("Invalid isolated density")
    return r, dm


def translate(za, zb, x, dm, gpu, force):
    n = len(za)
    v = mp.op.normalize(mp.op.centroid(x[n:]) - mp.op.centroid(x[:n]))

    def energy(offset):
        delta = 0.5 * offset * v
        r = np.concatenate(
            (
                mp.op.transform_points(x[:n], np.eye(3), -delta),
                mp.op.transform_points(x[n:], np.eye(3), delta),
            )
        )
        return dft.scf(za + zb, r, dft.method(), gpu, first=dm)[0]["energy"]

    h = 0.0004
    a, b = energy(h), energy(-h)
    reference = -(a - b) * dft.KCAL / (2 * h)
    analytic = float(np.dot(v, force))
    return dict(
        step=h,
        positive=a,
        negative=b,
        axis=v.tolist(),
        numeric=reference,
        analytic=analytic,
        error=abs(analytic - reference),
    )


def check(row, basis):
    _, net = ref.validate(row, row, basis, LIMITS)
    if (
        row["initial"] not in ("default", "fragment")
        or (row["initial"] == "default") != bool(row["initial_failure"])
        or len(row["monomers"]) != 2
        or not np.isfinite(row["interaction"])
        or not abs(row["interaction"] - (row["energy"] - sum(row["monomers"])) * dft.KCAL)
        < 1e-8
    ):
        raise ValueError("Invalid energy zero or solver history")
    return net


def frame(data, record, j, monos, gpu, *, finite=False):
    pose = record["poses"][j]
    a, b = pose["a"], pose["b"]
    za, xa, _ = geometry(data, a)
    zb, xb, _ = geometry(data, b)
    x = np.concatenate([xa, mp.op.transform_points(xb, np.eye(3), pose["shift"])])
    la, da = monos(a)
    lb, db = monos(b)
    if (
        data["orientations"][a]["id"] != record["left"]
        or data["orientations"][b]["id"] != record["right"]
        or abs(
            mp.Box(mp.core.Cell.undefined()).pairwise_distances(xa, x[len(za) :]).min()
            - pose["nearest"]
        )
        > 1e-10
    ):
        raise ValueError("Invalid transform")
    fail = None
    try:
        r, dm = gradient.gradient(za + zb, x, len(za), dft.method(), gpu, block_diag(da, db))
    except ValueError as exc:
        if (
            not exc.args
            or not isinstance(exc.args[0], tuple)
            or exc.args[0][0] != "Non-converged RKS"
        ):
            raise
        fail = str(exc)
        r, dm = gradient.gradient(za + zb, x, len(za), dft.method(), gpu)
    ea, eb = la["energy"], lb["energy"]
    r.update(
        key=record["key"],
        pair=record["pair"],
        pose=j,
        n=len(za),
        orientation=[a, b],
        initial="default" if fail else "fragment",
        initial_failure=fail,
        monomers=[ea, eb],
        interaction=(r["energy"] - (ea + eb)) * dft.KCAL,
    )
    r["translation"] = check(r, record["basis"])
    if finite:
        r["fd"] = translate(za, zb, x, dm, gpu, r["force"])
    if gpu:
        import cupy as cp

        r["pool"] = cp.get_default_memory_pool().total_bytes()
    return r


def probes(root, output, indices, gpu):
    if (
        output.exists()
        or len(set(indices)) != len(indices)
        or not set(indices) <= set(range(6))
    ):
        raise ValueError("Invalid subset or repeated output")
    start = time.monotonic()
    doc = manifest(root)
    status = dft.versions(gpu)
    by_key = {r["key"]: r for r in doc["records"]}
    records = {}
    for i in indices:
        key, j = doc["probes"][i]
        record = by_key[key]
        if record["split"] != "fit" or record["block"] >= 8:
            raise ValueError("Unexpected calibration source")
        p = record["poses"][j]
        molecules = {uid: monomer(doc, uid, gpu) for uid in (p["a"], p["b"])}
        print(
            "monomers", i, [round(v[0]["seconds"], 2) for v in molecules.values()], flush=True
        )
        r = frame(doc, record, j, molecules.__getitem__, gpu, finite=gpu and i in (1, 3))
        records[str(i)] = dict(isolated={k: v[0] for k, v in molecules.items()}, dimer=r)
        print(
            "dimer",
            i,
            r["nao"],
            r["cycles"],
            r["translation"],
            r.get("fd", {}).get("error"),
            round(r["wall"], 2),
            round(time.monotonic() - start, 2),
            flush=True,
        )
        del molecules
    print(
        write(
            output,
            dict(
                design=DESIGN,
                spec=SPEC,
                program=digest(Path(__file__)),
                gpu=gpu,
                config=dft.method(),
                status=status,
                affinity=sorted(os.sched_getaffinity(0)),
                seconds=time.monotonic() - start,
                records=records,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--gpu", action="store_true")
    probes(**vars(p.parse_args()))
