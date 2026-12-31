"""Export independent element and rank slices and audit every held template."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from chemistry import mapped_mol
from field_response import common as c
from medium import shards
from native_rank.reference import rotated
from pyramidal import atoms, coverage, readout, rigid
from pyramidal import observations as o

STEP = 2.0e-5
SHIFT = np.array([0.21, -0.64, 0.23])
SPIN = np.array([-0.2, 0.33, 0.24])


def subset(weights, elems, rank, dest):
    files = [*shards.names(elems, rigid.PROFILES[rank]), "manifest.json", "manifest.sha256"]
    for name in files:
        shutil.copyfile(weights / name, dest / name)
    net, info = rigid.cut(dest, elems, rank)
    c.require(
        set(files) == {p.name for p in dest.iterdir()}
        and ("dipole.pt" in files) == bool(rank)
        and ("quadrupole.pt" in files) == (rank == 2)
        and "cloud.pt" not in files
        and "effective.pt" not in files,
        "Unexpected weight file",
    )
    return net, info["retained"]


def peak(v):
    return float(np.max(np.abs(np.asarray(v))))


def shift(x, amount):
    relative, center = mp.op.center_points(x)
    rotation = mp.op.rotvec_to_matrix(SPIN * amount)
    return mp.op.transform_points(relative, rotation, center + amount * SHIFT)


def audit(template, x, rng):
    t = torch.from_numpy(x)
    q = torch.from_numpy(np.linalg.qr(rng.normal(size=(3, 3)))[0])
    other = torch.from_numpy(rng.normal(size=3))
    values = rigid.lab(template, t)
    p = np.arange(len(x))
    for _, _, _, a, b in template["sites"]:
        p[[a, b]] = p[[b, a]]
    mirrored = rigid.lab(template, (-t @ q) + other)
    swapped = rigid.lab(template, t[p])
    install = rigid.place(template, x)
    actual = rotated(install, t[None])
    return dict(
        rotation=max(
            peak(mirrored[0] + values[0] @ q), peak(mirrored[1] - q.T @ values[1] @ q)
        ),
        exchange=max(
            peak(changed[p] - orig) for orig, changed in zip(values, swapped, strict=True)
        ),
        frame=max(peak(a[0] - b) for a, b in zip(actual, values, strict=True)),
    )


def serialize(dest, records, tag, rank, water, template, x, y, extra=False):
    key = tag + "-r" + str(rank)
    variations = {"point": (template, x)}
    if rank:
        p = np.arange(len(x))
        for _, _, _, a, b in template["sites"]:
            p[[a, b]] = p[[b, a]]
        variations = {
            "off": ({k: v for k, v in template.items() if k not in ("sites", "gamma")}, x),
            "on": (template, x),
            "swap": (template, x[p]),
        }
    if extra:
        variations.update(minus=(template, shift(x, -STEP)), plus=(template, shift(x, STEP)))
    for name, (row, xyz) in variations.items():
        label = key + "-" + name
        path = dest / label
        data = rigid.deck([row, water], (xyz, y), rank, path)
        records[label] = c.save(path / "deck.json", data)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    info = coverage.checked(a.root)
    rows, d = coverage.entries(a.root)
    mode = info["chosen"]
    weights = info["weights"][mode]
    gamma = readout.infer(weights, mode, d.family, d.state)
    expected = dict(
        zip(
            [item["uid"] for item in d.rows],
            np.split(gamma, np.cumsum([len(s["y"]) for s in d.rows])[:-1]),
            strict=True,
        )
    )
    groups = defaultdict(list)
    for r in rows:
        atoms_r = {u["atomic_number"] for u in mapped_mol(r["smiles"]).atoms}
        groups[tuple(sorted(atoms_r | {1, 8}))].append(r)
    a.dest.mkdir()
    rng = np.random.default_rng(11722)
    probes = {}
    records = {}
    checks = []
    summary = []
    with ExitStack() as stack:
        files = o.datafiles(stack, a.data, rows)
        for elems, bucket in sorted(groups.items()):
            prefix = "-".join(str(z) for z in elems)
            choice = {}
            for row in sorted(bucket, key=lambda r: (r["atoms"], r["uid"])):
                choice.setdefault(row["family"], row["uid"])
            recipe = {}
            costs = []
            for rank in (0, 1, 2):
                with tempfile.TemporaryDirectory(dir=a.dest) as path:
                    net, cost = subset(a.weights, elems, rank, Path(path))
                    costs.append(cost)
                    water = rigid.compile_one(net, rigid.WATER, rank)
                    active = (
                        [r for r in bucket if r["uid"] in choice.values()]
                        if rank < 2
                        else bucket
                    )
                    for block in o.blocks(active):
                        result = o.predict(net, [r[1] for r in block])
                        for (r, g, sites, rule), (pred, h) in zip(block, result, strict=True):
                            uid = r["uid"]
                            x = files[r["shard"]][uid]["coords"][:].astype(float)
                            x, _ = mp.op.center_points(x)
                            selected = mode if rank else None
                            row = rigid.table(
                                g,
                                rule,
                                sites,
                                pred,
                                h,
                                rank,
                                selected,
                                weights if rank else None,
                            )
                            test = dict(
                                gamma=peak(expected[uid] - row["gamma"]) if rank else 0.0
                            )
                            if rank == 2:
                                test.update(audit(row, x, rng))
                            if uid in choice.values():
                                tag = r["family"] + "-" + prefix
                                y = rigid.partner(x, sites[0])
                                if rank == 0:
                                    recipe[uid] = row
                                    probes[tag] = dict(
                                        atoms=r["atoms"],
                                        group=r["group"],
                                        composition=elems,
                                        sites=len(sites),
                                    )
                                else:
                                    test["net"] = abs(sum(row["q"]))
                                    test["rank_charge"] = peak(
                                        np.array(row["q"]) - recipe[uid]["q"]
                                    )
                                    if rank == 1:
                                        recipe[uid].update(coeff=row["coeff"])
                                    if rank == 2:
                                        test["rank_coeff"] = peak(
                                            np.asarray(row["coeff"])[:, :2]
                                            - recipe[uid]["coeff"]
                                        )
                                serialize(
                                    a.dest, records, tag, rank, water, row, x, y, rank == 2
                                )
                            checks.append(test)
            summary.append(dict(key=prefix, retained=costs, n=len(bucket)))
            print(prefix, len(bucket), len(choice), len(records))
    maximum = {
        k: max(r.get(k, 0.0) for r in checks) for k in sorted({k for r in checks for k in r})
    }
    c.require(
        max(maximum.values()) < 1.0e-9
        and len(records) == 9 * len(probes)
        and len(rows) == sum(1 for r in checks if "frame" in r),
        "Readback failed",
    )
    decks = c.save(a.dest / "record.json", records)
    proof = dict(
        score=coverage.RESULT,
        decks=decks,
        n=len(rows),
        sets=summary,
        cases=probes,
        maximum=maximum,
        inputs=len(records),
        branch=mode,
        program=c.digest(__file__),
        module=c.digest(rigid.__file__),
        mass=c.digest(atoms.__file__),
    )
    print(maximum)
    print(c.save(a.dest / "proof.json", proof))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "weights", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
