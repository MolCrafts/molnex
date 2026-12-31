"""Training-side multi-frame data. The graph census is immutable and label-blind."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import scaffold_registry as registry
from conformers import pack
from deformation import roster
from field_response.common import require
from nonbonded.identity import digest, read, save
from permanent_export import coordinates as check
from reference import DEBYE

ROSTER = "63309d803d5b550652b475c386168e2bd2673bb42939e8ee3670a33bbac676a3"


def inputs(root):
    meta = read(root / "records/roster.json", ROSTER)
    require(
        meta["spec"] == digest(root / "evidence/spec.md") == roster.SPEC
        and meta["program"] == registry.SPICE_PROGRAM
        and registry.original(meta),
        "Unverified selection",
    )
    rows = meta["records"]
    require(
        len({r["group"] for r in rows}) == len(rows)
        and all(
            roster.registered_partition(r["group"]) == r["split"] != "historical" for r in rows
        ),
        "Holdout leak",
    )
    return rows


def screen(z, bonds, x):
    require(np.ndim(x) == 3, "Expected a batch of coordinate frames")
    findings = check.violations(z, bonds, x)
    counts = Counter(v.kind for v in findings)
    return dict(
        frames=len({v.frame for v in findings}),
        short=counts["short_bond"],
        long=counts["long_bond"],
        contact=counts["short_contact"],
    )


def inspect(g, r):
    z = r["z"]
    k, n = r["frames"], len(z)
    require(
        g["smiles"].asstr()[0] == r["smiles"]
        and g["subset"].asstr()[0].startswith("SPICE PubChem "),
        "Roster input mismatch",
    )
    np.testing.assert_array_equal(g["atomic_numbers"][:], z)
    x = pack.field(g, "conformations", (k, n, 3), "bohr")
    raw = pack.field(g, "scf_dipole", (k, 3), "elementary_charge*bohr")
    x, center = mp.op.center_points(x)
    y = (raw - r["net"] * center) * pack.BOHR * DEBYE
    x *= pack.BOHR
    qa = screen(z, r["bonds"], x)
    mbis = None
    if {"mbis_charges", "mbis_dipoles"} <= set(g):
        q = pack.field(g, "mbis_charges", (k, n, 1), "elementary_charge")
        d = pack.field(g, "mbis_dipoles", (k, n, 3), "elementary_charge*bohr")
        def err(s):
            mu = mp.ff.charge.molecular_dipoles(x, q[..., 0], s * pack.BOHR * d)
            return mp.op.vector_lengths(mu * DEBYE - y)

        v = err(1.0)
        mbis = dict(
            charge=float(abs(q.sum(1) - r["net"]).max()),
            correct_D=float(v.mean()),
            opposite_D=float(err(-1.0).mean()),
            max_D=float(v.max()),
        )
    return x, y, dict(geometry=qa, mbis=mbis)


def make(root, source):
    rows = inputs(root)
    require(digest(source) == pack.SOURCE, "Changed SPICE")
    folder = root / "records"
    coords = []
    dipoles = []
    quality = []
    qf = []
    start = offset = 0
    stats = Counter()
    with h5py.File(source, "r") as f:
        for j, r in enumerate(rows):
            x, y, qa = inspect(f[r["uid"]], r)
            r["offset"] = offset
            r["start"] = start
            k, n, _ = x.shape
            start += k
            offset += k * n
            coords.append(x.reshape(-1, 3))
            dipoles.append(y)
            use = qa["geometry"]["frames"] == 0
            stats[str((r["split"], r["net"], use))] += 1
            quality.append(dict(eligible=use, **qa))
            if qa["mbis"]:
                qf.append(qa["mbis"])
            if j % 256 == 0:
                print(j, start, flush=True)
    info = {
        key: np.quantile([v[key] for v in qf], [0.0, 0.5, 0.95, 1.0]).tolist() for key in qf[0]
    }
    print("quality", stats, start, len(qf), info, flush=True)
    require(
        info["correct_D"][1] < 0.01 and info["correct_D"][1] < info["opposite_D"][1],
        "Invalid dipole units or sign",
    )
    dst = folder / "frames.npz"
    np.savez(dst, coords=np.concatenate(coords), dipoles=np.concatenate(dipoles))
    print(
        save(
            folder / "frames.json",
            dict(
                roster=ROSTER,
                source=pack.SOURCE,
                program=digest(__file__),
                arrays=digest(dst),
                records=rows,
                quality=quality,
                frames=start,
                stats=stats,
                reconstruction=info,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    make(a.root, a.source)
