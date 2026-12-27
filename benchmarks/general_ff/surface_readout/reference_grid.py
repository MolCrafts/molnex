"""Potentials and vector fields from one signed, isolated AO density per graph."""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import molpy as mp
import numpy as np
from pyscf.data.nist import BOHR

import reference
from field_response import common as c
from field_response.common import require
from medium_coulomb import basis
from molecular_anchor import density
from recorded_sources import sources_for
from water_fields import external

SPEC = "53267a5487f5b28bc64c8fc89b5a9671bda85a4f315569345e29084e45604e06"
SCALES = (1.10, 1.30, 1.60)
PHASES = (0.31, 1.17, 2.03)
SIZE = 48
PINS = {
    "fit": "62447b98a0e9fa5b1b57f0f752558f6586bf1aed8faee3257b9f5c52e7749eb6",
    "dev": "54700a8621a29f0c0f126ea6f2798e57bbe4bac9e5a9af2352027ff68a531ffa",
    "confirm": "70ce7c4ace70754334c85ed37981a99ed1ff310994b12f659a80b303976bfca6",
}
STATE = {}


def signature(code=c.digest):
    return dict(
        spec=SPEC,
        program=code(__file__),
        archive=basis.ISOLATED,
        reader=code(basis.__file__),
        rotation=code(density.__file__),
        check=code(external.__file__),
        sampler=code(reference.__file__),
        shells=list(SCALES),
        phases=list(PHASES),
        size=SIZE,
        units=["angstrom", "kcal/(mol e)", "kcal/(mol e angstrom)"],
        bohr=BOHR,
        coulomb=reference.COULOMB,
    )


def grids(mol, dm, p):
    out = []
    for start in range(0, len(p), 32):
        q = p[start : start + 32] / BOHR
        grid = mp.ff.charge.EspGrid(q, mol.atom_coords())
        v_nuc, e_nuc = grid.site_potential_field(mol.atom_charges().astype(float))
        v = np.einsum("pij,ji->p", mol.intor("int1e_grids", grids=q), dm)
        ip = mol.intor("int1e_grids_ip", comp=3, grids=q)
        elec = 2 * np.einsum("apij,ji->pa", ip, dm)
        out.append(np.column_stack((v_nuc.sum(1) - v, e_nuc.sum(1) + elec)))
    return np.vstack(out)


def one(tag):
    roster = STATE["roster"]
    m = roster.doc["monomers"][tag]
    orientations = STATE["targets"][tag]["orientations"]
    uid = min(orientations)
    site = roster.load(uid)
    roster.load.cache_clear()
    require(
        site["z"] == m["z"]
        and roster.doc["orientations"][uid]["id"] == tag
        and site["source"] == orientations[uid]["source"],
        "Density not assigned to this graph",
    )
    mol = basis.molecule(site["z"], site["x"])
    dm = site["dm"]
    x = site["x"]
    clusters = [
        reference.points(site["z"], x, scales=(s,), count=SIZE, phase=angle)
        for s, angle in zip(SCALES, PHASES, strict=True)
    ]
    count = list(map(len, clusters))
    p = np.vstack(clusters)
    f = grids(mol, dm, p)
    require(
        min(count) > 10 and f.shape == (len(p), 4) and np.isfinite(f).all(),
        "Missing or incorrect grid",
    )
    worst = fd = 0.0
    for i in np.cumsum([0, *count[:-1]]):
        ref, field = external.potential(mol, dm, p[i] / BOHR)
        worst = max(worst, float(abs(f[i] - np.r_[ref, field]).max()))
        if STATE["pilot"]:
            err = external.check_field(mol, dm, p[i] / BOHR, field)
            fd = max(fd, float(err))
    require(worst < 1e-8 and fd < 1e-7, "Integral cross-check or difference")
    xyz = np.asarray(m["x"])
    rotation, gap = density.align(x, xyz)
    mapped = mp.op.transform_points(
        p, rotation.T, mp.op.centroid(xyz) - mp.op.centroid(x) @ rotation
    )
    values = f[:, 0] * reference.COULOMB / BOHR
    force = (f[:, 1:] @ rotation) * (reference.COULOMB / BOHR**2)
    block = np.column_stack((mapped, values, force))
    return (
        tag,
        dict(
            uid=uid,
            density=site["source"],
            integral=worst,
            derivative=fd if STATE["pilot"] else None,
            alignment=gap,
            count=count,
        ),
        block,
    )


def run(root, previous, contacts, anchors, phase, workers, pilot, model):
    require(
        c.digest(root / "evidence/spec.md") == SPEC and 1 <= workers <= 8, "Unexpected protocol"
    )
    primary = "fit" if phase == "pilot" else phase
    path = root / f"records/{phase}.npz"
    require(not path.exists() and not path.with_suffix(".json").exists(), "Repeated run")
    prior = {}
    if phase == "pilot":
        require(not pilot and not model and workers == 1, "Pilot uses one worker")
    else:
        check = c.read(root / "records/pilot.json", pilot)
        require(
            pilot
            and len(check["records"]) == 6
            and check["signature"] == signature(sources_for(root / "records/pilot.json"))
            and check["phase"] == "pilot",
            "Invalid grid pilot",
        )
        if phase == "fit":
            require(not model, "Fit consumes no candidate")
            with np.load(root / "records/pilot.npz", allow_pickle=False) as f:
                prior = dict(f)
            require(
                c.digest(root / "records/pilot.npz") == check["arrays"], "Changed pilot array"
            )
        else:
            require(
                model and c.digest(root / "records/predictions.json") == model,
                "Lock prediction first",
            )
    source = c.read(anchors / f"records/{primary}-moments.json", PINS[primary])
    entries = source["targets"]
    require(
        source["split"] == primary and len(entries) == density.COUNTS[primary][0],
        "Unexpected split",
    )
    roster = basis.Roster(previous, contacts, primary)
    STATE.update(roster=roster, targets=entries, pilot=phase == "pilot")
    tags = sorted(entries)[:6] if phase == "pilot" else sorted(entries)
    evidence = {}
    values = {}
    start = perf_counter()

    def accept(seq):
        for tag, data, arr in seq:
            if tag in prior:
                np.testing.assert_allclose(prior[tag], arr, atol=1e-8, rtol=0.0)
            evidence[tag] = data
            values[tag] = arr
            if phase == "pilot" or len(values) % 16 == 0:
                print(
                    phase,
                    len(values),
                    tag,
                    data["count"],
                    data["integral"],
                    data["derivative"],
                    round(perf_counter() - start, 2),
                    flush=True,
                )

    if workers == 1:
        accept(map(one, tags))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            accept(pool.map(one, tags))
    require(set(values) == set(tags) and set(prior) <= set(values), "Incomplete grid")
    count = np.sum([r["count"] for r in evidence.values()], axis=0).tolist()
    np.savez(path, **values)
    print(phase, len(tags), count, perf_counter() - start)
    print(
        c.save(
            path.with_suffix(".json"),
            dict(
                signature=signature(),
                phase=phase,
                source=PINS[primary],
                pilot=pilot,
                model=model,
                count=count,
                records=evidence,
                arrays=c.digest(path),
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "contacts", "anchors"):
        parser.add_argument(k, type=Path)
    parser.add_argument("phase", choices=("pilot", *PINS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot")
    parser.add_argument("--model")
    run(**vars(parser.parse_args()))
