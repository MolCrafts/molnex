"""Rebuild isolated-graph coefficients and gas-phase observables without labels.

This is a static comparison to the native LAMMPS scans. No integrator or fit
cache is used. The scalar multipole code is independent of training's batched
axis assembly. One graph pass serves all readouts and every pose.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from axes import recipes
from cross_domain.context import interaction, pair_sites
from fixed_fit.contract import require
from generalization import channels
from medium_contacts import panel
from medium_fit import geometry, kernel
from native_tables import inference
from nonbonded.identity import digest, read, save
from nonbonded.induction import alpha
from rank_fit import terms
from rigid_force import radial

SIZES = {"dev": (64, 320), "confirm": (128, 384)}


@torch.inference_mode()
def profiles(monomer, net, transform, matrices):
    s = monomer["smiles"]
    info, g, ties, result, h = inference.evaluate_graph(s, net)
    table = inference.describe(s, info, ties, result, h)[0]
    site = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
    coeff = result["physical"]["coefficients"].numpy()
    if (
        table["z"] != monomer["z"]
        or table["net"] != 0
        or abs(sum(table["q"])) > 1e-9
        or coeff.shape != (len(monomer["z"]), 5)
        or not np.isfinite(coeff).all()
    ):
        raise ValueError("Unrecognized isolated graph")
    table.update(coeff=coeff.tolist(), recipe=site.tolist(), alpha=alpha(table, "element").tolist())
    return table, {k: channels.parameters(table, h, transform, w) for k, w in matrices.items()}


def pair(left, right, x):
    a, one = left
    b, two = right
    d, r = radial.displacement(x, len(a["z"]))
    cloud, cf = radial.charge(a, b, d, r)
    delta, checks = terms.fixed(a, b, x, force=True, scalar=True, zero=False)
    out = dict(
        cp=cloud + delta["delta"],
        cp_force=cf + delta["delta_force"],
        pol=delta["polar"],
        pol_force=delta["polar_force"],
    )
    for name in one:
        rep, disp = interaction(one[name], two[name], r)
        energy, f = radial.short_range(*pair_sites(one[name], two[name]), d, r)
        np.testing.assert_allclose(energy, rep + disp, atol=1e-10, rtol=1e-12)
        if name.rsplit("_", 1)[-1] not in kernel.MODES:
            raise ValueError("Unrecognized physical branch")
        mutual = name.endswith("mutual")
        out[name] = energy + out["cp"] + mutual * out["pol"]
        out["f_" + name] = f + out["cp_force"] + mutual * out["pol_force"]
    return out, checks


def roster(root, contacts, split):
    doc, _ = geometry.inputs(root, contacts)
    ng, npair = SIZES[split]
    rows = panel.selected(doc, split, npair)
    ids = sorted({row[k] for _, row in rows for k in ("left", "right")})
    if len(ids) != ng or any(doc["monomers"][k]["split"] != split for k in ids):
        raise ValueError("Graph split mismatch")
    return doc, rows, ids


def evaluate(root, contacts, weights, split, matrices=None):
    torch.set_num_threads(1)
    doc, rows, ids = roster(root, contacts, split)
    monomers = doc["monomers"]
    elements = sorted({z for k in ids for z in monomers[k]["z"]})
    net, transform, start, info = geometry.load(weights, elements)
    if matrices is None:
        matrices = {m: start[:, i] for i, m in enumerate(kernel.MODES)}
    cache = {k: profiles(monomers[k], net, transform, matrices) for k in ids}
    values = []
    pivot = np.inf
    err = 0.0
    for j, (_, row) in enumerate(rows):
        x = panel.cartesian(doc, row, verify=True)
        item, check = pair(cache[row["left"]], cache[row["right"]], x)
        pivot = min(pivot, check["minimum_eigenvalue"])
        err = max(err, check["residual"])
        values.append(item)
        if (j + 1) % 64 == 0:
            print(split, j + 1, pivot, err, flush=True)
    arrays = {k: np.concatenate([v[k] for v in values]) for k in values[0]}
    require(
        pivot > 0
        and err < 1e-9
        and all(np.isfinite(v).all() and len(v) == 3 * len(rows) for v in arrays.values()),
        "Invalid scalar response",
    )
    proof = dict(
        graphs=len(ids),
        weights=info,
        initial=geometry.BASE,
        pivot=pivot,
        residual=err,
        program=digest(Path(__file__)),
        helpers={
            m.__name__: digest(Path(m.__file__))
            for m in (terms, radial, channels, geometry, panel, inference)
        },
        pairs=[p["pair"] for _, p in rows],
        indices=[i for i, _ in rows],
        keys=[p["key"] for _, p in rows],
        split=split,
        protocol=geometry.PROTOCOL,
        source=panel.DESIGN,
    )
    return arrays, proof


def native(root, split, version, stamp, arrays, proof, names):
    path = root / "records" / f"{split}-{version}.npz"
    h = read(path.with_suffix(".json"), stamp)
    sign = h["signature"]
    n = SIZES[split][1]
    require(
        sign["protocol"] == geometry.PROTOCOL
        and sign["design"] == panel.DESIGN
        and sign["weights"] == geometry.selection.READOUTS[version]
        and sign["split"] == proof["split"] == split
        and proof["source"] == panel.DESIGN
        and h["cases"] == n * 2
        and h["frames"] == n * 6
        and h["arrays"] == digest(path)
        and set(sign["branches"]) == set(names)
        and len(names) == 2,
        "Native provenance or coverage mismatch",
    )
    errors = {}
    with np.load(path, allow_pickle=False) as f:
        for k in ("keys", "pairs"):
            np.testing.assert_array_equal(f[k], proof[k])
        for key, name in names.items():
            delta = []
            for prefix in ("", "f_"):
                target = arrays[prefix + name]
                diff = f[prefix + key].reshape(target.shape) - target
                delta.append(float(abs(diff).max()))
            require(
                np.all(np.asarray(delta) <= [1e-5, 1e-4]),
                "Native and analytical estimates disagree",
            )
            errors[key] = delta
    return errors


def baseline(root, contacts, weights, split):
    a, proof = evaluate(root, contacts, weights, split)
    out = root / "records" / f"baseline-{split}.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, **a)
    print(save(out.with_suffix(".json"), dict(proof, arrays=digest(out))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "contacts", "weights"):
        p.add_argument(key, type=Path)
    p.add_argument("split", choices=SIZES)
    baseline(**vars(p.parse_args()))
