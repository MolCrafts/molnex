"""Freeze graph features and physical baselines. The graph call takes topology only."""

from __future__ import annotations

import argparse
import time
from contextlib import ExitStack
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
import torch

import axes
import reference
from field_response import common as c
from mbis import MbisRecord
from medium import batch, model, shards
from planar_roles import surfaces
from predict import axes_for, graph
from pyramidal import catalog, geometry
from pyramidal import chemistry_n as cn
from recorded_sources import sources_for
from verify_permanent import single_esp

TRIAL = "ae20f84180c3d727a7dc28a9efa11e5967e659b7be05ca2fae0c72916a749fca"
CATALOG = {
    "train": "c93d8ea8dbc31d230b08dc567e05853aef74e47ddf16ed652e1d85ff89fffa63",
    "held": "4d171baf344c5b4dae3fba26c268ea06ce64bbff9f0ef8438325c88099fcf51c",
}
BASE = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
WIDTH = model.WIDTH
LIMIT = 768


def lookup(root, part):
    c.require(
        c.digest(root / "evidence/TRIAL.md")
        == TRIAL
        == c.digest(Path(__file__).with_name("TRIAL.md"))
        and c.digest(root / "evidence/spec.md") == catalog.SPEC,
        "Unexpected protocol",
    )
    receipt = root / "evidence" / (part + "2.json")
    data = c.read(receipt, CATALOG[part])
    expected = catalog.signature(sources_for(receipt))
    c.require(
        all(data[k] == v for k, v in expected.items()) and data["part"] == part,
        "Different catalog",
    )
    return data["rows"]


def signature():
    return dict(
        program=c.digest(__file__),
        geometry=c.digest(geometry.__file__),
        axes=c.digest(axes.__file__),
        model=c.digest(model.__file__),
        surface=c.digest(surfaces.__file__),
        protocol=TRIAL,
        base=BASE,
        catalogs=CATALOG,
        features=WIDTH,
    )


def prepare(smiles):
    mol, g, sites = cn.parse(smiles)
    z = [a["atomic_number"] for a in mol.atoms]
    out = graph(z, g)
    rule = axes_for(out)
    for s in sites:
        k, j, u, v = rule[s.nitrogen].tolist()
        c.require(k == axes.PAIR and j == s.heavy and {u, v} == {s.h1, s.h2}, "Site is not PAIR")
    return out, sites, rule


def blocks(rows):
    group = []
    atoms = 0
    for r in rows:
        if atoms + r["atoms"] > LIMIT:
            yield group
            atoms = 0
            group = []
        g, sites, rule = prepare(r["smiles"])
        c.require(
            len(g["z"]) == r["atoms"] and [list(s) for s in sites] == r["sites"],
            "Changed graph",
        )
        group.append((r, g, sites, rule))
        atoms += r["atoms"]
    if group:
        yield group


@torch.inference_mode()
def predict(net, graphs):
    store = []
    hook = net.backbone.register_forward_hook(
        lambda module, args, result: store.append(result.detach())
    )
    try:
        result = batch.forward_batch(net, graphs)
    finally:
        hook.remove()
    c.require(
        len(store) == 1 and store[0].shape == (sum(len(g["z"]) for g in graphs), WIDTH),
        "Not a single graph pass",
    )
    states = store[0].split([len(g["z"]) for g in graphs])
    return list(zip([r["physical"] for r in result], states, strict=True))


def invalid_geometry(group, g):
    x = group["coords"][:].astype(float)
    c.require(x.shape == (len(g["z"]), 3) and np.isfinite(x).all(), "Bad coordinate matrix")
    i, j = g["pairs"].T.numpy()
    d = mp.Box(mp.core.Cell.undefined()).distances(x[i], x[j])
    if d.min() <= 0.55 or d.max() >= 2.8:
        return dict(
            shortest=float(d.min()),
            longest=float(d.max()),
            elements=g["z"][g["pairs"][int(d.argmax())]].tolist(),
        )
    return None


def source(group, g, smiles):
    record = MbisRecord(group, smiles, g["z"].tolist(), 0)
    d = mp.Box(mp.core.Cell.undefined()).bond_lengths(record.x, g["pairs"].numpy())
    c.require(d.min() > 0.55 and d.max() < 2.8, "Wrong length unit")
    return torch.from_numpy(record.x), torch.from_numpy(record.q), surfaces.components(record)


def moments(x, g, sites, rule, pred):
    basis, mask = axes.basis(x, rule)
    mu, theta = axes.moments(pred["coefficients"], basis, mask)
    parts = geometry.directions(x, sites)
    idx = parts.atom
    overlap = (basis[idx, 1] * parts.normal).sum(1)
    c.require(
        (overlap.abs() - 1).abs().max() < 1.0e-10
        and not mask[idx, 0].any()
        and not mask[idx, 4].any()
        and (mu[idx] * parts.normal).sum(1).abs().max() < 1.0e-12
        and abs(pred["charge"].sum()) < 1.0e-10
        and pred["valence"].min() > 0.05,
        "Unexpected R1 field",
    )
    return parts, (g["z"], pred["shell_population"], pred["shell_inverse_width"], mu, theta)


def field_grams(x, ref, actual, parts, check):
    result = []
    maximum = 0.0
    for scale in surfaces.RADII:
        p = torch.from_numpy(
            reference.points(ref[0].int().tolist(), x.numpy(), (scale,), count=40, phase=0.521)
        )
        grid = mp.ff.charge.EspGrid(p.numpy(), x.numpy(), coulomb=reference.COULOMB)
        target = surfaces.field(grid, ref) - surfaces.field(grid, actual)
        active = mp.ff.charge.EspGrid(p.numpy(), x[parts.atom].numpy(), coulomb=reference.COULOMB)
        g, b, c0 = active.dipole_quadratic(target, parts.normal.numpy())
        gram = np.block([[np.array([[c0]]), -b[None, :]], [-b[:, None], g]])
        if check:
            # Independently evaluate the full perturbed field without quadratic compression.
            truth = single_esp(x, p, *ref)
            delta = 0.04 * torch.cos(parts.atom.double())
            trial = actual[3].index_add(0, parts.atom, parts.normal * delta[:, None])
            direct = single_esp(x, p, *actual[:3], trial, actual[-1]) - truth
            v = torch.cat([delta.new_ones(1), delta])
            maximum = max(
                maximum, abs(float(v @ torch.from_numpy(gram) @ v - direct.square().mean()))
            )
        result.append(gram.tolist())
    c.require(maximum < 1.0e-8, "Incorrect potential update")
    return result, maximum


def observe(group, r, g, sites, rule, pred, states, check):
    x, q, ref = source(group, g, r["smiles"])
    parts, actual = moments(x, g, sites, rule, pred)
    grams, diff = field_grams(x, ref, actual, parts, check)
    dq = pred["charge"] - q
    dmu = actual[3] - ref[3]
    ids = parts.atom
    target = (ref[3][ids] * parts.normal).sum(1)
    global_q = mp.ff.charge.molecular_moments(x.numpy(), dq.numpy())[0]
    global_mu = mp.ff.charge.molecular_moments(x.numpy(), np.zeros(len(x)), dmu.numpy())[0]
    hidden = states[ids].numpy()
    row = dict(
        uid=r["uid"],
        group=r["group"],
        kind=r["family"],
        positions=ids.tolist(),
        t=parts.projection.tolist(),
        y=target.tolist(),
        normal=parts.normal.tolist(),
        dipole=dmu[ids].tolist(),
        q_part=global_q.tolist(),
        mu_part=global_mu.tolist(),
        grams=grams,
    )
    return row, hidden, diff


def datafiles(stack, data, rows):
    groups = {}
    for i in sorted({r["shard"] for r in rows}):
        origin = catalog.metadata(data, i)
        path = data / str(i) / origin["hdf5"]
        c.require(c.digest(path) == origin["hdf5_sha256"], "Unverified MBIS")
        groups[i] = stack.enter_context(h5py.File(path, "r"))
    return groups


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    if a.part == "held":
        from pyramidal.score import sealed

        sealed(a.root)
    rows = lookup(a.root, a.part)
    if a.pilot:
        c.require(a.part == "train", "Use training only for pilot")
        rows = [r for kind in cn.FAMILIES for r in [v for v in rows if v["family"] == kind][:6]]
    a.dest.mkdir()
    net, info = shards.load(a.weights, reference.ELEMENTS, "physical", expected_hash=BASE)
    output = []
    rejected = {}

    features = []
    maximum = 0.0
    pilot = 0.0
    with ExitStack() as stack:
        groups = datafiles(stack, a.data, rows)
        for counter, block in enumerate(blocks(rows)):
            results = predict(net, [b[1] for b in block])
            if counter == 0:
                g = block[0][1]
                reduced, _ = shards.load(
                    a.weights, sorted(set(g["z"].tolist())), "physical", expected_hash=BASE
                )
                ((single, state),) = predict(reduced, [g])
                pilot = max(
                    (state - results[0][1]).abs().max().item(),
                    *((single[k] - results[0][0][k]).abs().max().item() for k in single),
                )
                c.require(pilot < 1.0e-9, "Bad physical slice")
            for b, (pred, h) in zip(block, results, strict=True):
                r = b[0]
                file = groups[r["shard"]]
                issue = invalid_geometry(file[r["uid"]], b[1])
                if issue is not None:
                    rejected[r["uid"]] = dict(**issue, kind=r["family"])
                    continue
                item, vector, diff = observe(
                    file[r["uid"]], *b, pred, h, len(output) < 24 or len(output) % 200 == 0
                )
                maximum = max(maximum, diff)
                features.append(vector)
                output.append(item)
                if len(output) % 500 == 0:
                    print(len(output), maximum, round(time.monotonic() - start, 2))
    rows = [r for r in rows if r["uid"] not in rejected]
    ids = [r["uid"] for r in rows]
    c.require(ids == [r["uid"] for r in output], "Missing graphs")
    path = a.dest / "hidden.npy"
    h = np.concatenate(features)
    c.require(
        h.shape == (sum(len(r["sites"]) for r in rows), WIDTH) and np.isfinite(h).all(),
        "Wrong hidden states",
    )
    np.save(path, h)
    record = c.save(a.dest / "records.json", dict(rows=output))
    proof = dict(
        **signature(),
        part=a.part,
        pilot=a.pilot,
        shard_error=pilot,
        gram_error=maximum,
        graphs=len(output),
        sites=len(h),
        rejected=rejected,
        records=record,
        hidden=c.digest(path),
        parameters=info["retained"],
    )
    print({k: proof[k] for k in ("graphs", "sites", "shard_error", "gram_error")})
    print(c.save(a.dest / "proof.json", proof))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "weights", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("part", choices=CATALOG)
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args())
