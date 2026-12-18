"""Constrain molecular moments, then learn local source fields in the remaining subspace."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from local_readout import physics as phys
from native_rank import frames, reference
from response_transfer import decompose as d
from source_placement import placement as core

SPEC = "d1caef9a41cb2e2f6a7214bb594975757f3acfcacd036715395e3507c4b69d29"
PLACEMENT = "808337d263a35eebbce9185a3b302dbf05e140556c1fb89f706466c897c98480"
RIDGE = 1e-4
SCALE = 0.1
LABELS = (*core.LABELS, "C", "U", "T")


def advance(t, objects, coeff):
    row = deepcopy(t)
    row["coeff"] = (np.array(t["coeff"]) + np.einsum("ijk,k->ij", objects, coeff)).tolist()
    return row


def direction(t, x):
    require(
        t["z"] == [8, 1, 1]
        and t["coeff"][1] == t["coeff"][2]
        and t["recipe"] == [[3, 1, 2, 0], [1, 0, 2, 1], [1, 0, 1, 2]],
        "Expected symmetric OHH water",
    )
    # Each column has physical Cartesian norm 0.1 in dipole or quadrupole units.
    raw = np.zeros((3, 5, 8))
    raw[0, 1:4, :3] = np.eye(3)
    raw[1:, :, 3:] = np.eye(5)
    matrix = []
    for i in range(raw.shape[-1]):
        mu, theta = frames.original(
            dict(t, coeff=raw[:, :, i].tolist()), torch.as_tensor(x, dtype=torch.float64)
        )
        matrix.append(np.r_[mu.numpy().ravel(), theta.numpy().ravel()])
    stack = np.stack(matrix, 1)
    size = np.linalg.norm(stack, axis=0)
    require((size > 1e-7).all(), "Inactive coordinates")
    np.testing.assert_allclose((stack / size).T @ (stack / size), np.eye(8), atol=1e-12, rtol=0)
    return raw * SCALE / size


def linear(base, x, desired):
    objects = direction(base, x)
    y = core.pack(base, x)
    labels = core.pack(desired, x) - y
    matrix = np.stack([core.pack(advance(base, objects, unit), x) - y for unit in np.eye(8)], 1)
    _, s, vt = np.linalg.svd(matrix, full_matrices=False)
    sol, _, rank, _ = np.linalg.lstsq(matrix, labels, rcond=1e-10)
    require(rank == 3 and s[2] > 1e-4 and s[3] < 1e-11, "Unexpected molecular constraint rank")
    null = vt[rank:].T
    np.testing.assert_allclose(matrix @ null, 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(matrix @ sol, labels, atol=1e-11, rtol=0)
    np.testing.assert_allclose(null.T @ sol, 0.0, atol=1e-11, rtol=0)
    return objects, sol, null, s


def field(t, x, sets, *, independent=True):
    values = phys.inputs(t, x, sets)
    coords, q, dip, quad = values
    alpha = torch.tensor(t["alpha"] * 2, dtype=torch.float64)
    outputs = {}
    for name, g in (("U", 1.0e6), ("T", t["thole"])):
        # The large exponent gives the exact undamped kernel in finite precision.
        electric, op = phys.interaction(*values, alpha, g)
        force = electric[:, :3, 3:].sum(2).reshape(-1, 8, 9).numpy()
        outputs[name] = force
        if independent:
            arr = []
            radii = None if name == "U" else alpha.numpy() * (d.THOLE / g)
            for i, r in enumerate(coords.numpy()):
                frame = d.Frame(
                    r,
                    np.repeat([0, 1], 3),
                    q.numpy(),
                    dip[i].numpy(),
                    quad[i].numpy(),
                    np.zeros((6, 6), bool),
                )
                arr.append(d.source(frame, radii)[:3, 3:].sum(1).ravel())
            np.testing.assert_allclose(
                force, np.array(arr).reshape(force.shape), atol=1e-12, rtol=0
            )
    h = op[0, :9, :9].numpy()
    require(np.linalg.eigvalsh(h).min() > 1e-8, "Unstable local inverse")
    outputs["response"] = (
        d.ELECTRIC * outputs["T"] @ np.linalg.solve(h, outputs["T"].transpose(0, 2, 1))
    )
    i, j = torch.cartesian_prod(torch.arange(3), torch.arange(3, 6)).T
    outputs["coulomb"] = d.ELECTRIC * reference.permanent(
        coords, q, dip, quad, i, j
    ).numpy().reshape(-1, 8)
    return outputs


def design(t, x, sets, solutions):
    objects, sol, null, _ = solutions
    control = advance(t, objects, sol)
    fields = field(control, x, sets)
    targets = [field(advance(t, objects, sol + dn), x, sets, independent=False) for dn in null.T]
    return (
        control,
        {key: np.stack([z[key] - fields[key] for z in targets], -1) for key in ("U", "T")},
        fields,
    )


def solve(a, ref, base, penalty):
    scale = torch.linalg.vector_norm(ref, dim=(1, 2), keepdim=True) * ref.shape[0] ** 0.5
    f = (a / scale[..., None]).flatten(0, 2)
    target = ((ref - base) / scale).flatten()
    eye = torch.eye(f.shape[-1], dtype=f.dtype, device=f.device)
    gram = f.T @ f + penalty * eye
    x = torch.linalg.solve(gram, f.T @ target)
    residual = f @ x - target
    loss = residual.square().sum() + penalty * x.square().sum()
    return x, loss, gram, f


def check(source, base, expected, x):
    require(
        source["q"] == base["q"]
        and source["coeff"][1] == source["coeff"][2]
        and source["alpha"] == base["alpha"]
        and source["thole"] == base["thole"],
        "Changed charge or tied sites",
    )
    np.testing.assert_allclose(core.pack(source, x), core.pack(expected, x), rtol=0, atol=1e-11)
    rot = np.linalg.qr(np.random.default_rng(106).normal(size=(3, 3)))[0]
    moved = x[[0, 2, 1]] @ rot + [2.3, 1.5, -0.6]
    np.testing.assert_allclose(
        core.pack(source, moved), core.pack(expected, moved), rtol=0, atol=1e-11
    )


def refs(blocks):
    target = {}
    for name in ("field", "coulomb"):
        target[name] = np.array([[r[name] for r in b["cases"]] for b in blocks]).reshape(
            len(blocks), 8, -1
        )
    require(
        max(v["difference"] for b in blocks for v in b["cases"]) < 1e-8,
        "Invalid reference derivative",
    )
    target["U"] = target.pop("field")
    target["T"] = target["U"].copy()
    target["response"] = np.asarray([b["target"] for b in blocks])
    target["coulomb"] = target["coulomb"].squeeze(-1)
    require(all(np.isfinite(v).all() for v in target.values()), "Invalid labels")
    return target


def measure(fields, target):
    metrics = {}
    for label, truth in target.items():
        parts = []
        for pred, ref in zip(fields[label], truth, strict=True):
            err = pred - ref
            require(np.linalg.norm(ref) > 1e-12, "Degenerate target")
            parts.append(
                dict(
                    relative=float(np.linalg.norm(err) / np.linalg.norm(ref)),
                    mae=float(abs(err).mean()),
                    maximum=float(abs(err).max()),
                )
            )
        metrics[label] = parts
    return metrics


def inputs(root, labels):
    r = c.read(root / "records/results.json", PLACEMENT)
    target = c.read(labels / "records/supervision.json", core.DATA)
    groups = [
        c.read(labels / f"records/set-{j}.json", stamp) for j, stamp in enumerate(target["shells"])
    ]
    x = np.array(target["origin"])
    old = {
        k: {n: z for n, z in t.items() if n != "frames"}
        for k, t in r["header"]["templates"].items()
    }
    require(
        r["spec"] == core.SPEC
        and r["header"]["data"] == core.DATA
        and r["header"]["table"] == core.TABLE
        and set(old) == set(core.LABELS),
        "Changed origin",
    )
    for name in core.LABELS[1:]:
        mu, q = phys.moments(old[name], x)
        for key, value in (("mu", mu), ("theta", q)):
            np.testing.assert_allclose(value, target["moments"][key], rtol=0, atol=1e-7)
    return x, old, [np.array(b["sources"]) for b in groups], refs(groups)
