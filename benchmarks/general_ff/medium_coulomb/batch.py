"""Resume isolated projections and three-geometry electrostatic receipts on CPU."""

from __future__ import annotations

import argparse
import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf.scf.hf import dip_moment

from medium_coulomb import approval, basis, project
from medium_coulomb.approval import require
from rigid_force.references import digest, read, write

STATE = {}


def gate(root, split, seal):
    if split == "confirm":
        require(seal and len(seal) == 64, "Require a frozen prediction receipt")
        ref = read(root / "evidence/predictions.json", seal)
        require(
            ref["protocol"] == basis.SPEC
            and ref["plan"] == basis.PLAN
            and ref["source"] == basis.ISOLATED
            and ref["split"] == "confirm"
            and ref["pairs"] == 384
            and ref["rows"] == 1152
            and len(ref["manifest"]) == 64
            and ref["arrays"] == digest(root / "evidence/predictions.npz"),
            "Missing predictions or wrong panel",
        )
    else:
        require(split in ("fit", "dev") and seal is None, "Invalid split")


def init(root, parent, split, token, seal):
    gate(root, split, seal)
    roster = basis.Roster(root, parent, split)
    folder = root / "qm" / split
    STATE.update(
        roster=roster,
        folder=folder,
        signature=dict(
            split=split,
            approval=token,
            plan=basis.PLAN,
            spec=basis.SPEC,
            receipt=seal,
            program=digest(Path(__file__)),
        ),
    )
    cached.cache_clear()


def dipole(site):
    mol = basis.molecule(site["z"], site["x"])
    dm = site["dm"]
    expected = dip_moment(mol, dm, unit="Debye", verbose=0, origin=(0.0, 0.0, 0.0))
    electron = np.einsum("kij,ji->k", mol.intor_symmetric("int1e_r", comp=3), dm)
    value = (mol.atom_charges() @ mol.atom_coords() - electron) * 2.541746473
    np.testing.assert_allclose(value, expected, atol=1.0e-6, rtol=0.0)
    return expected.tolist()


def monomer(key):
    roster = STATE["roster"]
    require(key in roster.allowed, "Unregistered orientation")
    f = STATE["folder"] / "own" / (key + ".json")
    saved = f.exists()
    if not saved:
        site = roster.load(key)
        start = perf_counter()
        v = project.own(site)
        item = dict(
            signature=STATE["signature"],
            key=key,
            source=site["source"],
            identity=roster.doc["orientations"][key]["id"],
            density=roster.files[key],
            errors=site["errors"],
            dipole_D=dipole(site),
            seconds=perf_counter() - start,
            projection=v.tolist(),
        )
        write(f, item)
    code = digest(f)
    own = read(f, code)
    validate_own(roster, key, own, STATE["signature"])
    return key, code, saved


def validate_own(roster, key, rec, sign):
    require(
        rec["signature"] == sign
        and rec["key"] == key
        and rec["identity"] == roster.doc["orientations"][key]["id"]
        and rec["density"] == roster.files[key]
        and rec["seconds"] > 0.0
        and len(rec["dipole_D"]) == 3
        and len(rec["projection"]) > 0
        and np.isfinite(rec["dipole_D"] + rec["projection"]).all()
        and 0 <= max(rec["errors"].values()) < 1.0e-7,
        "Invalid projection",
    )


@functools.lru_cache(maxsize=256)
def cached(key, hashcode):
    row = read(STATE["folder"] / "own" / (key + ".json"), hashcode)
    validate_own(STATE["roster"], key, row, STATE["signature"])
    return row["source"], np.asarray(row["projection"])


def verify_record(data, record, idx, refs, signature):
    require(
        data["signature"] == signature
        and data["number"] == idx
        and data["pair"] == record["pair"]
        and data["key"] == record["key"]
        and data["orientations"] == refs
        and data["seconds"] > 0.0
        and len(data["values"]) == len(record["poses"]) == 3,
        "Wrong pair record",
    )
    for j, (res, pose) in enumerate(zip(data["values"], record["poses"], strict=True)):
        require(
            res["pose"] == j
            and res["a"] == pose["a"]
            and res["b"] == pose["b"]
            and res["nearest"] == pose["nearest"]
            and res["shift"] == pose["shift"],
            "Wrong pose",
        )
        approval.validate_projection(res)


def pair(task):
    roster = STATE["roster"]
    i, refs = task
    record = roster.doc["records"][i]
    f = STATE["folder"] / "pairs" / f"{i}.json"
    saved = f.exists()
    if not saved:
        start = perf_counter()
        frames = []
        for j, pose in enumerate(record["poses"]):
            a, b, mol = roster.frame(i, j)
            aid, l = cached(pose["a"], refs[pose["a"]])
            bid, r = cached(pose["b"], refs[pose["b"]])
            require(aid == a["source"] and bid == b["source"], "Different self projections")
            vals = project.compute(a, b, mol, l, r)
            frames.append(
                dict(vals, pose=j, **{k: pose[k] for k in ("a", "b", "nearest", "shift")})
            )
        item = dict(
            key=record["key"],
            pair=record["pair"],
            number=i,
            signature=STATE["signature"],
            orientations=refs,
            seconds=perf_counter() - start,
            values=frames,
        )
        verify_record(item, record, i, refs, STATE["signature"])
        write(f, item)
    h = digest(f)
    verify_record(read(f, h), record, i, refs, STATE["signature"])
    return str(i), h, saved


def generate(pool, worker, items):
    t = perf_counter()
    results = {}
    reused = 0
    for k, h, saved in pool.map(worker, items, chunksize=1):
        require(k not in results, "Duplicate")
        results[k] = h
        reused += int(saved)
        if len(results) in (1, 2, 8, len(items)) or len(results) % 64 == 0:
            print(
                worker.__name__,
                len(results),
                len(items),
                reused,
                round(perf_counter() - t, 1),
                flush=True,
            )
    return results


def inputs(r, i, own):
    return {p[k]: own[p[k]] for p in r.doc["records"][i]["poses"] for k in ("a", "b")}


def run(root, parent, split, token, seal):
    start = perf_counter()
    gate(root, split, seal)
    proof = read(root / "evidence/approval.json", token)
    require(proof == approval.approve(root, parent, proof["receipts"]), "Unverified calibration")
    roster = basis.Roster(root, parent, split)
    folder = root / "qm" / split
    if (folder / "index.json").exists():
        raise FileExistsError("Completed split")
    for leaf in ("own", "pairs"):
        (folder / leaf).mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(
        max_workers=proof["workers"],
        initializer=init,
        initargs=(root, parent, split, token, seal),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        own = generate(pool, monomer, sorted(roster.allowed))
        refs = [(i, inputs(roster, i, own)) for i in roster.indices]
        pairs = generate(pool, pair, refs)
    require(
        set(own) == roster.allowed and set(map(int, pairs)) == set(roster.indices), "Missing labels"
    )
    idx = dict(
        plan=basis.PLAN,
        spec=basis.SPEC,
        source=basis.ISOLATED,
        split=split,
        approval=token,
        receipt=seal,
        program=digest(Path(__file__)),
        own=own,
        pairs=pairs,
        seconds=perf_counter() - start,
    )
    print("ready", split, write(folder / "index.json", idx), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("split", choices=basis.COUNTS)
    p.add_argument("token")
    p.add_argument("--seal")
    run(**vars(p.parse_args()))
