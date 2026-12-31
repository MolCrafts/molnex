"""Read original MBIS values for the graph-imposed ties. Labels never set graph roles."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import reference
from chemistry import net_charge, numbers
from field_response import common as c
from mbis import MbisRecord
from planar_roles import catalog, roles
from recorded_sources import sources_for

SOURCE = {
    1: "8255e3ce6393230d90ab1dae44dcfba3e208b112bdde82f6332c8d9494bd26ad",
    2: "3bcbd55ea787a54234e4bacca03380c823e6923a870bad5b4142ba59fd4d644b",
}
BASE = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"


def inputs(root, shard):
    receipt = root / f"evidence/catalog{shard}.json"
    info = c.read(receipt, SOURCE[shard])
    code = sources_for(receipt)
    c.require(
        info["roles"] == code(roles.__file__)
        and info["spec"] == c.digest(root / "evidence/spec.md") == catalog.SPEC
        and info["program"] == code(catalog.__file__)
        and info["shard"] == shard,
        "Incorrect geometry rule",
    )
    return info["rows"]


def fetch(f, item):
    mol, g, sites = roles.parse(item["smiles"])
    c.require(
        net_charge(mol) == 0 and sites and json.loads(json.dumps(sites)) == item["roles"],
        "Changed graph or sites",
    )
    record = MbisRecord(f[item["uid"]], item["smiles"], numbers(mol), 0)
    x, z, q, dip = record.x, record.z, record.q, record.mu
    edges = g["pairs"]
    length = mp.Box(mp.core.Cell.undefined()).bond_lengths(x, edges)
    c.require(length.min() > 0.55 and length.max() < 2.8, "Extreme covalent distances")
    group = sites[0].family if len({t.family for t in sites}) == 1 else "mixed"
    if any(z[t.twins[0]] != 1 for t in sites):
        group = "halogen"
    ids = []
    names = []
    margins = []
    for role in sites:
        pair, margin = roles.assignment(role, x)
        ids.append(pair)
        names.append(role.family if z[pair[0]] == 1 else "halogen")
        margins.append(margin)
    i, j = np.array(ids).T
    c.require(
        np.all(g["equivalent"][i] == g["equivalent"][j]) and len(set([*i, *j])) == len(i) * 2,
        "Changed ties",
    )
    contrast = 0.5 * (q[i] - q[j])
    induced = reference.DEBYE * contrast[:, None] * (x[i] - x[j])
    return dict(
        item,
        group_kind=group,
        families=names,
        margins=margins,
        install=ids,
        x=x.tolist(),
        z=z.tolist(),
        q=q.tolist(),
        mu=dip.tolist(),
        contrasts=contrast.tolist(),
        strength=np.linalg.norm(induced, axis=1).tolist(),
    )


def stats(values):
    x = np.asarray(values)
    return dict(
        n=len(x),
        mean=float(x.mean()),
        p50=float(np.median(x)),
        p95=float(np.percentile(x, 95)),
        p99=float(np.percentile(x, 99)),
        maximum=float(x.max()),
    )


def summary(table):
    families = {}
    for name in ("alkene", "amide", "halogen"):
        entries = [
            (contrast, strength, margin)
            for item in table
            for tag, contrast, strength, margin in zip(
                item["families"],
                item["contrasts"],
                item["strength"],
                item["margins"],
                strict=True,
            )
            if tag == name
        ]
        if not entries:
            continue
        q, mu, m = np.asarray(entries).T
        families[name] = dict(
            centers=len(q),
            gap=stats(2 * abs(q)),
            per_site_bound=stats(abs(q)),
            charge_dipole=stats(mu),
            minimum_cosine=float(m.min()),
            above_001=int((abs(q) > 0.005).sum()),
            positive=int((q > 0).sum()),
        )
    return families


def run(a):
    rows = inputs(a.root, a.shard)
    _, origin = catalog.metadata(a.data, a.shard)
    file = a.data / str(a.shard) / origin["hdf5"]
    c.require(c.digest(file) == origin["hdf5_sha256"], "Wrong MBIS shard")
    rejected = Counter()
    table = []
    with h5py.File(file, "r") as f:
        for row in rows:
            try:
                table.append(fetch(f, row))
            except ValueError as exc:
                if str(exc) not in (
                    "Undefined planar orientation",
                    "Collinear substituent",
                    "Extreme covalent distances",
                ):
                    raise
                rejected[str(exc)] += 1
            if len(table) and len(table) % 1000 == 0:
                print(len(table))
    groups = dict(Counter(t["group_kind"] for t in table))
    totals = summary(table)
    print(groups, rejected)
    print(totals if a.shard == 1 else "Held values sealed")
    a.work.mkdir()
    fields = dict(shard=a.shard, origin=origin["hdf5_sha256"], records=table)
    saved = c.save(a.work / "data.json", fields)
    print(
        c.save(
            a.work / "record.json",
            dict(
                shard=a.shard,
                catalog=SOURCE[a.shard],
                data=saved,
                program=c.digest(__file__),
                count=len(table),
                rejected=dict(rejected),
                groups=groups,
                summary=totals,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("shard", type=int)
    run(p.parse_args())
