"""Real neutral graph probes, compiler, gradients and atom-ID equivariance for the projector."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import axes
from axis_support import census
from chemistry import mapped_mol
from medium_contacts import panel
from native_quadrupole import projection as p
from native_rank import frames
from nonbonded.identity import digest, read, save
from rank_coulomb import selection
from split_readout.kernel import ELEMENTS, checked

GEOMETRY = "159a6031194557b078c0ef2ceb2c3a21fff3f717a245daffa5bbbfbf65a883d6"
PARENT = "ed10b81f6de3f6b89ec65f966c247870a121f1c9b0652e17f8af6fb9b45dcb6c"


def source(root, contacts, guard, weights):
    doc = panel.inputs(contacts)
    skip = read(guard / "records/geometry.json", GEOMETRY)["quarantine"]
    checked(
        digest(root / "evidence/spec.md") == p.SPEC
        and selection.SIGNED == PARENT
        and all(doc["monomers"][name]["split"] == "fit" for name in skip),
        "Changed training inputs",
    )
    plan = selection.plan(weights, list(ELEMENTS), 2)
    checked(plan["arm"] == "r2_k_joint" and plan["step"] == 2048, "Wrong head")
    return doc, skip, selection.load(weights, plan)


def permuted(smiles, order):
    mol = mapped_mol(smiles)
    mp.core.AtomMap.from_rows(order).assign(mol)
    return mp.io.smiles.write_smiles(
        mol, canonical=False, hydrogens="explicit_all", include_stereo=True
    )


def parity(row, x, adjusted, gen, rng):
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    y = x @ q + [0.3, -0.8, 1.1]
    order = rng.permutation(len(x))
    rewritten = permuted(row["smiles"], order)
    fresh = selection.predict(rewritten, gen)
    _, rotated, _ = p.fit(row, y)
    _, permutation, _ = p.fit(fresh, y[order])
    for k in ("q", "core", "grid", "coeff"):
        np.testing.assert_allclose(np.array(row[k])[order], fresh[k], atol=1.0e-9, rtol=0.0)
    original = torch.tensor(x)
    g = frames.original(adjusted, original)
    other = frames.original(permutation, torch.tensor(y[order]))
    errs = [
        abs((g[0].numpy() @ q)[order] - other[0].numpy()).max(),
        abs((q.T @ g[1].numpy() @ q)[order] - other[1].numpy()).max(),
    ]
    c = np.asarray(adjusted["coeff"])
    rotation = float(abs(np.asarray(rotated["coeff"]) - c).max())
    exchange = float(abs(np.asarray(permutation["coeff"]) - c[order]).max())
    checked(max(*errs, rotation, exchange) < 1.0e-9, "Rotation or reindexing failed")
    return dict(rotation=rotation, permutation=exchange, lab=float(max(errs)))


def checks(row, x, mode=None):
    xyz, _, _, _, h, d, _ = p.system(row, x)
    args = (xyz, h, d)
    v, g, y = p.solve(*args)
    # Verify the tensor metric independently by square-root least squares.
    k = p.kernel(xyz).numpy()
    u = np.linalg.cholesky(k).T
    w = (u @ h.numpy().reshape(len(x), -1)).reshape(-1, h.shape[-1])
    a = np.vstack((w, np.sqrt(p.RIDGE) * np.eye(h.shape[-1])))
    b = np.r_[(u @ d.numpy()).ravel(), np.zeros(h.shape[-1])]
    cmp = np.linalg.lstsq(a, b, rcond=None)[0]
    err = float(abs(v.numpy() - cmp).max())
    rng = np.random.default_rng(103)
    direction = [torch.from_numpy(rng.normal(size=u.shape)) for u in args]
    op = mode or p.solve
    aa = [el.detach().clone().requires_grad_() for el in args]
    value = op(*aa)[0]
    grad = torch.autograd.grad(value.square().sum(), aa)
    derivative = sum((a * b).sum().item() for a, b in zip(grad, direction, strict=True))

    def at(c):
        return (
            p.solve(*[a + c * b for a, b in zip(args, direction, strict=True)])[0]
            .square()
            .sum()
            .item()
        )

    step = 1.0e-6
    numerical = (at(step) - at(-step)) / (2 * step)
    gap = abs(numerical - derivative)
    delta = float(abs(value.detach() - v).max())
    checked(
        gap < 1.0e-6 and err < 1.0e-10 and delta < 1.0e-10, "Implicit gradient or precision error"
    )
    return dict(grad=gap, solve=err, compiled=delta)


def signature():
    return dict(
        spec=p.SPEC,
        implementation=digest(p.__file__),
        audit=digest(__file__),
        policy=GEOMETRY,
        plan=panel.DESIGN,
        parent=PARENT,
        tables=digest(selection.__file__),
        axes=digest(p.graph_axes.__file__),
    )


def run(root, contacts, guard, weights):
    doc, skip, gen = source(root, contacts, guard, weights)
    rng = np.random.default_rng(103)
    result = {}
    for tag, m in sorted(doc["monomers"].items()):
        if (
            tag in skip
            or m["split"] != "fit"
            or not any(r[0] == axes.PAIR for r in census.prepare(m)["recipe"])
        ):
            continue
        row = selection.predict(m["smiles"], gen)
        x = np.asarray(m["x"])
        direct, adjusted, stats = p.fit(row, x)
        checked(stats["changed"], "Probe needs a correction")
        mode = None
        if not result:
            xyz, _, _, _, h, d, _ = p.system(row, x)
            explain = torch._dynamo.explain(p.solve)(xyz, h, d)
            compiler = dict(graphs=explain.graph_count, breaks=explain.graph_break_count)
            checked(compiler == {"graphs": 1, "breaks": 0}, "Graph break")
            mode = torch.compile(p.solve, fullgraph=True, dynamic=False)
        verified = checks(row, x, mode)
        error = max(census.native_error(p.render(r, x), x, rng) for r in (direct, adjusted))
        checked(error < 1.0e-6, "Non-native derivative")
        result[tag] = dict(
            stats=stats, operator=verified, axis=error, **parity(row, x, adjusted, gen, rng)
        )
        print(tag, stats["source"], stats["distance"], verified, error, flush=True)
        if len(result) == 6:
            break
    dest = root / "records/calibration.json"
    checked(not dest.exists() and len(result) == 6, "Incomplete or previous result")
    print(save(dest, dict(signature=signature(), compiler=compiler, probes=result, passed=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "guard", "weights"):
        parser.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
