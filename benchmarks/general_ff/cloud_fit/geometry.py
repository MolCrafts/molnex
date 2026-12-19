"""Build immutable monomer inputs, interatomic distances and DES electrostatic labels.

Link the new DFT dimer energies later, by digest. The feature side has no
access to an external model, coordinates, labels or partner classes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import COULOMB, valence_delta

from cloud_fit import sites
from cloud_fit.diagnostics import SPEC
from cloud_fit.field import REFERENCE
from cross_domain.context import hidden
from cross_domain.freeze import B8M, PROJECTION
from generalization.geometry import audit_roster, inputs, pull
from generalization.joining import GEOMETRY
from medium.shards import load
from nonbonded.identity import digest, save
from nonbonded.polar_cache import BASE
from reference import DEBYE, ELEMENTS


def source_labels(base, old):
    meta, labels = pull(base / "records", "baseline", BASE)
    ok = ~labels["mono"]
    if len(meta["pairs"]) != len(np.unique(labels["id"])):
        raise ValueError("Missing DES group")
    for x, y in (("cp", "cp"), ("sapt_valid", "sapt"), ("dev", "dev"), ("total", "y")):
        np.testing.assert_array_equal(labels[x][ok], old[y])
    z = labels["elec"][ok]
    np.testing.assert_array_equal(z, labels["sapt"][ok, 0])
    return z


def anchors(work, ids, atoms):
    meta, a = pull(work / "records", "isolated", REFERENCE)
    old = len(ids) - len(meta["records"])
    first = int(atoms[:old].sum())
    if (
        ids[old:] != [r["id"] for r in meta["records"]]
        or [r["atoms"] for r in meta["records"]] != atoms[old:].tolist()
        or meta["spec"] != SPEC
    ):
        raise ValueError("Mismatched isolated graph")
    xyz = np.zeros((int(atoms.sum()), 3))
    xyz[first:] = a["x"] * DEBYE
    moment = np.zeros((len(ids), 3))
    moment[old:] = a["mu"]
    anchor = np.zeros(len(ids), np.int32)
    anchor[old:] = [1 if r["phase"] == "fit" else 2 for r in meta["records"]]
    if np.bincount(anchor).tolist() != [359, 242, 23]:
        raise ValueError("Wrong anchor partition")
    return xyz, moment, anchor


def materialize(domains, x, transform, production):
    model, _ = load(production / "shards/b8m", ELEMENTS, "joint", expected_hash=B8M)
    ids = []
    seen = set()
    count = []
    net = []
    blocks = []
    start = 0
    worst = 0.0
    for d, (meta, atoms, roster, names, book) in enumerate(domains):
        pairs, _ = audit_roster(meta, atoms, roster, names, book)
        if seen & pairs:
            raise ValueError("Duplicate dimer")
        seen.update(pairs)
        domain = x["domain"] == bool(d)
        mask = np.repeat(domain, x["n"])
        for k in ("l", "u"):
            np.testing.assert_array_equal(x["lookup"][x[k][mask]] // 16, atoms[k] + start)
        start += len(atoms["features"])
        for name in names:
            site = book[name]
            recon, embedding = hidden(site, model)
            for key in ("q", "core", "effective", "grid"):
                np.testing.assert_allclose(recon[key], site[key], atol=1e-10, rtol=0)
            feat, fields = sites.table_input(site, embedding, transform)
            other = sites.correct(feat, fields, np.zeros((sites.WIDTH, 2)), False)
            np.testing.assert_array_equal(other[0], fields[:, 0])
            np.testing.assert_array_equal(other[1], fields[:, 2])
            blocks.append((feat, fields))
            net.append(site["net"])
            ids.append(name)
            count.append(len(site["z"]))
        print("domain", d, "graphs", len(names), "sites", start, flush=True)
    matrix, params = [np.concatenate(v) for v in zip(*blocks, strict=True)]
    # An independent replay of the per-site R1 context must match all
    # partner expansions of the original 27 descriptors.
    worst = float(abs(matrix[x["lookup"] // 16, :192] - x["features"][:, :192]).max())
    if worst > 1.0e-10 or len(ids) != 624 or matrix.shape != (6654, sites.WIDTH):
        raise ValueError(("Missing graph channels", worst))
    return (
        ids,
        dict(
            features=matrix,
            fields=params,
            count=np.asarray(count, dtype=np.int32),
            net=np.asarray(net, dtype=np.int32),
        ),
        worst,
    )


def verify(x, data):
    if (
        data["n"].sum() != len(data["r"])
        or len(data["r"]) != len(data["l"])
        or min(data["r"]) <= 0
        or data["l"].min() < 0
        or data["u"].min() < 0
    ):
        raise ValueError("Invalid contacts")
    offset = np.cumsum(x["n"], dtype=np.int64) - x["n"]
    worst = 0.0
    for i in range(0, len(offset), 2048):
        j = min(i + 2048, len(offset))
        take = slice(offset[i], offset[j] if j < len(offset) else None)
        r = x["r"][take]

        def at(side):
            q, _, k, c = data["fields"][data[side][take]].T
            return q, (c, c - q, k)

        qa, va = at("l")
        qb, vb = at("u")
        v = COULOMB * (qa * qb + valence_delta(r, va, vb)) / r
        e = np.add.reduceat(v, offset[i:j] - offset[i])
        worst = max(worst, float(abs(e - x["cp"][i:j]).max()))
    if worst > 1e-8:
        raise ValueError(("Wrong cloud mapping", worst))
    return worst


@torch.inference_mode()
def stage(root, base, production, work):
    if digest(work / "evidence/acceptance.md") != SPEC:
        raise ValueError("Different question")
    torch.set_num_threads(1)
    meta, x = pull(root / "cache", "geometry", GEOMETRY)
    if digest(root / "cache/projection.npz") != PROJECTION:
        raise ValueError("Unfrozen transform")
    with np.load(root / "cache/projection.npz") as f:
        transform = dict(f)
    domains = inputs(root, base)
    ids, data, err = materialize(domains, x, transform, production)
    xyz, mu, anchor = anchors(work, ids, data["count"])
    eta = source_labels(base, domains[0][1])
    ok = x["sapt"] | x["domain"]
    data.update(
        xyz=xyz,
        mu=mu,
        anchor=anchor,
        sapt_es=eta,
        original=domains[1][1]["original"],
        valid=ok,
        **{k: x[k] for k in ("dev", "pair", "atoms", "n", "domain", "cp", "r")},
    )
    for k in ("l", "u"):
        data[k] = (x["lookup"][x[k]] // 16).astype(np.int32)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite value")
    energy = verify(x, data)
    stats = {}
    for name, flag in (("fit", False), ("dev", True)):
        for domain, organic in (("des", False), ("new", True)):
            use = (x["dev"] == flag) & (x["domain"] == organic) & ok
            stats[name + "_" + domain] = dict(
                frames=int(use.sum()),
                pairs=len(np.unique(x["pair"][use])),
                contacts=int(x["n"][use].sum()),
            )
    print(stats, err, energy, flush=True)
    dst = work / "cache/geometry.npz"
    np.savez(dst, **data)
    report = dict(
        stats=stats,
        contact_source=GEOMETRY,
        densities=REFERENCE,
        r1=B8M,
        spec=SPEC,
        projection=PROJECTION,
        sites=ids,
        records=meta["records"],
        des=BASE,
        parity=err,
        cloud=energy,
        source=digest(Path(__file__)),
        readout=digest(Path(sites.__file__)),
        arrays=digest(dst),
        unit="kcal/mol",
    )
    print(save(dst.with_suffix(".json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "production", "work"):
        p.add_argument(k, type=Path)
    stage(**vars(p.parse_args()))
