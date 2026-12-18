"""Molecular moments from signed isolated densities. No dimer label or model input."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import molpy as mp
import numpy as np
from pyscf.data.nist import BOHR
from pyscf.scf.hf import dip_moment, quad_moment

from field_response import common as c
from field_response.common import require
from medium_coulomb import basis

SPEC = "1501b978927f529da203056ef01343188b96b78cf53b526b91171ef03f864ddc"
GUARD = "159a6031194557b078c0ef2ceb2c3a21fff3f717a245daffa5bbbfbf65a883d6"
COUNTS = {"fit": (319, 1187), "dev": (64, 228), "confirm": (128, 376)}
_STATE = {}


def align(x, reference):
    pose = mp.op.superpose(x, reference)
    transformed = mp.op.transform_points(x, pose.rotation, pose.translation)
    gap = float(np.max(abs(transformed - reference)))
    require(gap < 1e-8, "Rigid alignment or atom order")
    # Dipoles and quadrupoles below use row-vector rotations.
    return pose.rotation.T, gap


def traceless(matrix):
    return 0.5 * (3 * matrix - np.trace(matrix) * np.eye(3))


def integrate(mol, dm, origin):
    xyz = mol.atom_coords() - origin
    z = mol.atom_charges()
    n = len(dm)
    with mol.with_common_orig(origin):
        qr = mol.intor("int1e_r", comp=3)
        qrr = mol.intor("int1e_rr", comp=9).reshape(3, 3, n, n)
    mu = (z @ xyz - np.einsum("kij,ji->k", qr, dm)) * BOHR
    raw = np.einsum("k,ki,kj->ij", z, xyz, xyz) - np.einsum("abij,ji->ab", qrr, dm)
    theta = traceless(raw) * BOHR**2
    require(
        np.isfinite(mu).all()
        and np.isfinite(theta).all()
        and abs(theta.trace()) < 1e-10
        and np.max(abs(theta - theta.T)) < 1e-9,
        "Invalid molecular tensor",
    )
    return mu, theta


def compute(site, reference, pilot):
    dm = site["dm"]
    mol = basis.molecule(site["z"], site["x"])
    require(
        mol.charge == 0 and mol.spin == 0 and not mol.cart and dm.shape == (mol.nao, mol.nao),
        "Closed shell and matching density required",
    )
    origin = mp.op.centroid(mol.atom_coords())
    mu, theta = integrate(mol, dm, origin)
    a = dip_moment(mol, dm, unit="AU", origin=origin, verbose=0) * BOHR
    b = quad_moment(mol, dm, unit="AU", origin=origin, verbose=0) * BOHR**2
    worst = float(max(abs(a - mu).max(), abs(b - theta).max()))
    require(worst < 1e-8, "Contraction and PySCF conventions disagree")
    shift_error = None
    if pilot:
        shift = np.array([1.1, -0.7, 0.45])
        m2, q2 = integrate(mol, dm, origin + shift / BOHR)
        overlap = mol.intor_symmetric("int1e_ovlp")
        charge = mol.nelectron - np.einsum("ij,ji->", overlap, dm)
        change = traceless(
            charge * np.outer(shift, shift) - np.outer(shift, mu) - np.outer(mu, shift)
        )
        shift_error = float(
            max(abs(m2 - mu + shift * charge).max(), abs(q2 - theta - change).max())
        )
        require(shift_error < 1e-8, "Traceless tensor wrong origin")
    transform, gap = align(site["x"], reference)
    return dict(
        source=site["source"],
        dipole=(mu @ transform).tolist(),
        quadrupole=(transform.T @ theta @ transform).tolist(),
        max_check=worst,
        rigid=gap,
        origin_check=shift_error,
    )


def combine(rows):
    out = {}
    for k in ("dipole", "quadrupole"):
        values = np.array([r[k] for r in rows.values()])
        mean = values.mean(0)
        deviations = np.linalg.norm((values - mean).reshape(len(rows), -1), axis=1)
        out[k] = mean.tolist()
        out["spread_" + k] = float(deviations.max()) if len(rows) > 1 else None
    return dict(**out, orientations=rows)


def prepare(jobs):
    # The parent has verified the roster and split before forking. No threading in PySCF.
    _STATE["jobs"] = jobs


def one(tag):
    roster = _STATE["roster"]
    entries = _STATE["jobs"][tag]
    ref = roster.doc["monomers"][tag]
    x = np.array(ref["x"])
    out = {}
    for uid in entries:
        site = roster.load(uid)
        require(
            site["z"] == ref["z"] and roster.doc["orientations"][uid]["id"] == tag,
            "Unexpected isolated sample",
        )
        out[uid] = compute(site, x, _STATE["pilot"])
    roster.load.cache_clear()
    return tag, combine(out)


def run(root, source, contacts, guard, split, workers, pilot, predictions):
    import multiprocessing

    start = perf_counter()
    require(
        c.digest(root / "evidence/spec.md") == SPEC and 1 <= workers <= 8, "Changed protocol"
    )
    skip = c.read(guard / "records/geometry.json", GUARD)["quarantine"]
    require(len(skip) == 1, "Wrong geometry quarantine")
    phase = "fit" if split == "pilot" else split
    out = root / f"records/{split}-moments.json"
    require(not out.exists(), "Cannot replace labels")
    if phase != "fit":
        require(
            predictions and c.digest(root / "records/predictions.json") == predictions,
            "Lock model output before labels",
        )
    else:
        require(predictions is None, "Fit labels do not consume predictions")
    roster = basis.Roster(source, contacts, phase)
    grouped = {}
    for uid in sorted(roster.allowed):
        tag = roster.doc["orientations"][uid]["id"]
        if tag not in skip:
            grouped.setdefault(tag, []).append(uid)
    require(
        (len(grouped), sum(map(len, grouped.values()))) == COUNTS[phase], "Orientation census"
    )
    sig = dict(
        spec=SPEC,
        program=c.digest(__file__),
        source=c.digest(basis.__file__),
        archive=basis.ISOLATED,
        guard=GUARD,
        reader=basis.ledger.DESIGN,
        units=["e Angstrom", "e Angstrom squared"],
        origin="unweighted centroid",
    )
    checked = {}
    if split == "pilot":
        require(not pilot and workers == 1, "Pilot first")
        grouped = {k: grouped[k] for k in list(grouped)[:6]}
    else:
        require(pilot, "Missing probe")
        probe = c.read(root / "records/pilot-moments.json", pilot)
        require(
            probe["signature"] == sig
            and probe["split"] == "pilot"
            and len(probe["targets"]) == 6
            and all(
                v["origin_check"] < 1e-8
                for a in probe["targets"].values()
                for v in a["orientations"].values()
            ),
            "Bad probe",
        )
        if phase == "fit":
            checked = probe["targets"]
    _STATE.update(roster=roster, pilot=split == "pilot")
    prepare(grouped)
    results = {}

    def receive(iterator):
        for tag, rec in iterator:
            if tag in checked:
                for key in ("dipole", "quadrupole"):
                    np.testing.assert_allclose(rec[key], checked[tag][key], atol=1e-11, rtol=0)
            results[tag] = rec
            if len(results) % 32 == 0:
                print(split, len(results), round(perf_counter() - start, 2), flush=True)

    if workers == 1:
        receive(map(one, grouped))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            receive(pool.map(one, grouped))
    require(set(results) == set(grouped), "Missing graph")
    entries = [t for r in results.values() for t in r["orientations"].values()]
    audit = {k: max(row[k] for row in entries) for k in ("max_check", "rigid")}
    for name in ("spread_dipole", "spread_quadrupole"):
        audit[name] = np.percentile(
            [r[name] for r in results.values() if r[name] is not None], [50, 95, 100]
        ).tolist()
    print(split, len(results), len(entries), audit)
    print(
        c.save(
            out,
            dict(
                signature=sig,
                split=split,
                pilot=pilot,
                predictions=predictions,
                targets=results,
                count=len(entries),
                audit=audit,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "contacts", "guard"):
        p.add_argument(k, type=Path)
    p.add_argument("split", choices=("pilot", *COUNTS))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pilot")
    p.add_argument("--predictions")
    run(**vars(p.parse_args()))
