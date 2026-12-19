"""Count reference inputs that would be rejected by the deployment geometry checks."""

from __future__ import annotations

import argparse
import itertools
import multiprocessing
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
from census_all import inventory
from coverage_scores import items

from chemistry import mapped_mol
from conditioned.outliers import QUESTION, problem, report
from medium.broad import CATALOGUE, part
from medium.validate_reference import checked, digest, read
from train import save_json

FORMAT = np.dtype(
    [("uid", "S32"), ("net", "i4"), ("distances", "f8", (3,)), ("pair", "i4", (2,))]
)


def distances(x, bonds):
    if len(x) < 2 or not len(bonds) or x.shape != (len(x), 3) or not np.isfinite(x).all():
        raise ValueError("Unexpected coordinates")
    pos = np.asarray(x, dtype=np.float64)
    space = mp.Box(mp.core.Cell.undefined())
    radii = space.bond_lengths(pos, bonds)
    nearest = space.pair_distance_bounds(pos)[0]
    return (radii.min(), radii.max(), nearest), bonds[radii.argmax()]


def inspect(task):
    path, rows = task
    result = np.empty(len(rows), dtype=FORMAT)
    with h5py.File(path) as h:
        for i, (record, _, _) in enumerate(rows):
            _, uid, smiles, _, q, n, e = record
            mol = mapped_mol(smiles)
            if mol.n_atoms != n or mol.n_bonds != e:
                raise ValueError("Changed graph")
            group = h[uid]
            x = group["coords"][:].astype(float)
            z = group["atomic_numbers"][:, 0].astype(int)
            if not np.array_equal(z, mol.atomic_numbers()) or len(x) != n:
                raise ValueError("Wrong atom order")
            bonds = mol.topology().bonds()
            d, edge = distances(x, bonds)
            result[i] = (uid, q, d, z[edge])
    return result


def create(a):
    catalogue = read(checked(a.scale / "coverage/manifest.json", CATALOGUE))
    book = inventory(a.scale)
    root = a.root / "geometry"
    root.mkdir(exist_ok=True)
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        for idx in a.parts:
            spec = book[idx]
            out = root / f"{idx}.npz"
            if out.exists():
                raise FileExistsError(out)
            path = checked(a.source / spec["hdf5"], spec["hdf5_sha256"])
            roster = checked(a.scale / f"coverage/{idx}.tsv.gz", catalogue["parts"][str(idx)])
            tasks = ((path, b) for b in itertools.batched(items(roster, idx), 96))
            data = np.concatenate(list(pool.imap(inspect, tasks)))
            if (
                len(data) != catalogue["counts"][idx]
                or not np.isfinite(data["distances"]).all()
            ):
                raise ValueError("Incomplete geometry data")
            np.savez_compressed(out, records=data)
            counts = report(data["distances"], data["net"])
            close = int((data["distances"][:, 2] < 0.35).sum())
            meta = dict(
                code=digest(Path(__file__)),
                source=spec["hdf5_sha256"],
                file=digest(out),
                catalogue=CATALOGUE,
                counts=counts,
                close=close,
            )
            save_json(meta, out.with_suffix(".json"))
            print(idx, len(data), counts["flagged"], close, flush=True)


def aggregate(rows, dist):
    if len(rows) == 0:
        return {"count": 0}
    errors = rows["scores"]
    pos = errors[:, :, 1].argmax(0)
    worst = []
    for j, i in enumerate(pos):
        worst.append(
            dict(
                uid=rows["uid"][i].decode(),
                net=int(dist["net"][i]),
                dipole=float(errors[i, j, 1]),
                longest=float(dist["distances"][i, 1]),
                elements=dist["pair"][i].tolist(),
            )
        )
    return dict(
        count=len(rows),
        mean=errors.mean(0).tolist(),
        p99=np.quantile(errors, 0.99, axis=0).tolist(),
        maximum=errors.max(0).tolist(),
        over1D=(errors[:, :, 1] > 1).sum(0).tolist(),
        over5D=(errors[:, :, 1] > 5).sum(0).tolist(),
        over10D=(errors[:, :, 1] > 10).sum(0).tolist(),
        worst=worst,
    )


def collect(a):
    root = a.root / "geometry"
    coverage = a.root / "coverage"
    checked(a.root / "evidence/tails.md", QUESTION)
    cover = read(coverage / "report.json")
    stamp = cover["manifest"]
    manifest = read(checked(coverage / "manifest.json", stamp))
    files = {}
    raw = []
    parts = []
    for idx, spec in enumerate(inventory(a.scale)):
        f = root / f"{idx}.npz"
        m = read(f.with_suffix(".json"))
        if (
            m["source"] != spec["hdf5_sha256"]
            or m["code"] != digest(Path(__file__))
            or m["catalogue"] != CATALOGUE
        ):
            raise ValueError("Inconsistent source")
        with np.load(checked(f, m["file"])) as dataset:
            d = dataset["records"]
        scores = part(coverage, idx, manifest["parts"][str(idx)])
        np.testing.assert_array_equal(d["uid"], scores["uid"])
        if d.dtype != FORMAT or report(d["distances"], d["net"]) != m["counts"]:
            raise ValueError("Changed metrics")
        raw.append(d)
        parts.append(scores)
        files[str(idx)] = m["file"]
    data = np.concatenate(raw)
    scores = np.concatenate(parts)
    v = data["distances"]
    if len(data) != 643430 or not np.isfinite(v).all():
        raise ValueError("Missing geometry information")
    bad = problem(v)
    reject = bad | (v[:, 2] < 0.35)
    high = np.abs(data["net"]) > 1
    groups = {}
    for name, mask in (
        ("all", np.ones(len(data), bool)),
        ("flagged", bad),
        ("rejected", reject),
        ("accepted", ~reject),
        ("accepted_standard", ~reject & ~high),
        ("accepted_higher", ~reject & high),
        ("rejected_higher", reject & high),
        ("rejected_standard", reject & ~high),
    ):
        groups[name] = aggregate(scores[mask], data[mask])
    for k, arm in enumerate(("baseline", "candidate")):
        np.testing.assert_allclose(
            groups["all"]["mean"][k],
            cover["groups"]["whole/all"]["molecule"][arm],
            atol=1e-10,
            rtol=0,
        )
    out = dict(
        model=manifest["source"],
        code=digest(Path(__file__)),
        files=files,
        manifest=stamp,
        question=QUESTION,
        methods=["b8m", "b8mg"],
        bonds=report(v, data["net"]),
        close=int((v[:, 2] < 0.35).sum()),
        groups=groups,
    )
    save_json(out, root / "report.json")
    for k, r in groups.items():
        print(k, r["count"], r.get("mean"), r.get("over10D"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "scale", "source"):
        p.add_argument(k, type=Path)
    p.add_argument("--parts", type=int, nargs="+", choices=range(8))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.parts:
        create(a)
    else:
        collect(a)
