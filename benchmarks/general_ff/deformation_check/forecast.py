"""Seal both frames of all predetermined competitors before launching independent labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import axes
import reference
import scaffold_registry
from compact_prior import model, review
from compression import activations as act
from compression import measure, prune
from deformation import basis, frozen, records, response
from deformation_check import cohort
from field_response.common import require
from network import group_mean
from nonbonded.identity import digest, read, save
from predict import axes_for
from transfer import challenge_qm
from verify_permanent import single_esp

# This file reads the exact signed selection, including its original producer.
COHORT = "3b6c2ab4cd106ba0bf41b226179e962ce71b553f3d42713c9081674a0753a537"
PANEL = "5bfb805bdd7856182fdfd8435bca3faf8a944b06ed851fa4ecc9853a054bc90c"
PLAN = "d37566ea4ad0abe889513987bc422eab368496547db4d92aad142e1f5eb91d63"
RADII = (1.6, 2.0)
STATIC = ("r1", "both32", "both128", "prior", "direct", "latent")
DYNAMIC = ("all", "local", "angles", "stretch", "fields", "response", "remote", "offset")
METHODS = (*STATIC, *DYNAMIC)


def panel(root):
    d = read(root / "evidence/panel.json", PANEL)
    require(
        d["program"] == COHORT
        and d["spec"] == cohort.SPEC == digest(root / "evidence/spec.md"),
        "Cohort changed",
    )
    for row in d["rows"]:
        scaffold_registry.verify_row(row)
    return d["rows"]


def tables(a, graphs):
    m = act.model(a.base)
    hidden = []
    hook = m.backbone.register_forward_hook(lambda mod, args, y: hidden.append(y))
    try:
        full = measure.forward(m, graphs, 1024)
    finally:
        hook.remove()
    h = torch.cat(hidden)
    output = dict(r1=full)
    plan = prune.load(a.compress, PLAN)
    for name in ("both32", "both128"):
        net = prune.resize(m, plan, *prune.TRIALS[name])
        output[name] = measure.forward(net, graphs, 1024)
    for name, weights in {"prior": None, **review.chosen(a.student)}.items():
        net = model.Compact(m, name, weights)
        output[name] = measure.forward(net, graphs, 1024)
    require(
        set(output) == set(STATIC) and h.shape == (len(full), 512), "Model set or hidden states"
    )
    for b in output.values():
        measure.check(b, graphs)
    return output, h


def states(r, g, full, h):
    hidden = group_mean(h, g["equivalent"], g["count"])
    state = np.column_stack((full[:, 1:7], hidden.numpy()))
    return records.Graph(
        np.asarray(r["z"]),
        g["edge"].numpy(),
        np.asarray(r["bonds"]),
        g["node"].numpy(),
        g["equivalent"].numpy(),
        axes_for(g).numpy(),
        state,
    )


def generate(g, x, w, coefs):
    require(set(DYNAMIC) == set(coefs), "Unspecified response term")
    out = {}
    op = basis.design(g, x, w)
    for kind in DYNAMIC:
        b = coefs[kind]
        table = response.export(g, w, b)
        delta = response.corrections(table, x)
        np.testing.assert_allclose(delta.sum(1) * reference.DEBYE, op @ b, rtol=0, atol=1e-10)
        out[kind] = torch.from_numpy(delta)
    return out


def moments(x, g, static, correction, idx):
    frame, mask = axes.basis(x, torch.from_numpy(g.axes))
    result = {}
    for key in STATIC:
        v = torch.as_tensor(static[key])
        mu, theta = axes.moments(v[:, 2:7], frame, mask)
        np.testing.assert_allclose(g.z - v[:, 7:12].numpy().sum(1), v[:, 1], atol=1e-10, rtol=0)
        result[key] = (v[:, 1], v[:, 7:12], v[:, 12:17], mu, theta)
    q, pop, width, mu, theta = result["r1"]
    for name in DYNAMIC:
        result[name] = q, pop, width, mu + correction[name][idx], theta
    return [result[name] for name in METHODS]


def forecast(row, g, static, x, correction, grids):
    entries = []
    for index, view in enumerate(("original", "alternate")):
        uid = row["uid"] + "_" + view
        u = x[index]
        pos = torch.from_numpy(u)
        z = torch.from_numpy(g.z)
        terms = moments(pos, g, static, correction, index)
        q, _, _, mu, _ = terms[0]
        baseline = dict(q=q.tolist(), mu=mu.tolist())
        dip = torch.stack([v[0] @ pos + v[3].sum(0) for v in terms])
        potentials = {}
        for s in RADII:
            points = reference.points(g.z, u, (s,), count=80, phase=0.31)
            grids[f"{uid}_base_{s}"] = points
            p = torch.from_numpy(points)
            pred = torch.stack([single_esp(pos, p, z, *v[1:]) for v in terms])
            require(torch.isfinite(pred).all() and len(p) > 0, "Invalid ESP")
            potentials[str(s)] = pred.tolist()
        entries.append(
            dict(
                uid=uid,
                parent=row["uid"],
                group=row["group"],
                net=row["net"],
                band=str(row["net"]),
                view=view,
                z=row["z"],
                x=u.tolist(),
                reference=baseline,
                dipoles=dip.tolist(),
                potentials=potentials,
            )
        )
    np.testing.assert_allclose(
        np.asarray([e["dipoles"][0] for e in entries]) * reference.DEBYE,
        basis.base(g, x),
        atol=1e-10,
        rtol=0,
    )
    return entries


@torch.inference_mode()
def run(a):
    root = a.root
    dst = root / "predictions"
    dst.mkdir(exist_ok=True)
    require(
        not (root / "records/lock.json").exists() and not (root / "qm").exists(), "Already sealed"
    )
    rows = panel(root)
    graphs = [frozen.parse(r) for r in rows]
    w = basis.geometry(a.dev)
    coefs = response.chosen(a.dev)
    archive, h = tables(a, graphs)
    np.savez(dst / "static.npz", **archive, hidden=h.numpy())
    out = []
    grids = {}
    start = 0
    for idx, (r, t) in enumerate(zip(rows, graphs, strict=True), 1):
        n = len(r["z"])
        sl = slice(start, start + n)
        static = {k: v[sl] for k, v in archive.items()}
        g = states(r, t, static["r1"], h[sl])
        x = np.asarray([r["x"], r["alternate"]])
        require(np.max(abs(x.mean(1))) < 1e-8, "Centering")
        updates = generate(g, x, w, coefs)
        out.extend(forecast(r, g, static, x, updates, grids))
        start += n
        if idx % 25 == 0:
            print("paired", idx, flush=True)
    require(
        len(out) == len(rows) * 2 and start == len(h) and len(grids) == 2 * len(out),
        "Missing predictions",
    )
    np.savez(dst / "points.npz", **grids)
    pilot = {
        str(k): min(
            (r for r in out if r["net"] == k and r["view"] == "original"),
            key=lambda r: (sum(z != 1 for z in r["z"]), len(r["z"]), r["uid"]),
        )["uid"]
        for k in cohort.NETS
    }
    mark = save(dst / "records.json", dict(rows=out))
    proof = dict(
        panel=PANEL,
        weights=frozen.R1,
        shape=basis.SHAPE,
        study=response.COEFFICIENTS,
        plan=PLAN,
        student=review.FIT,
        program=digest(__file__),
        response=digest(response.__file__),
        calculator=digest(challenge_qm.__file__),
        reader=digest(reference.__file__),
        grids=digest(dst / "points.npz"),
        static=digest(dst / "static.npz"),
        predictions=mark,
        sites=len(rows),
        cases=len(out),
        pilot=pilot,
        methods=METHODS,
        radii=RADII,
        method="density-fitted RKS PBE0",
        basis="def2-tzvpd",
        grid=4,
        production=False,
    )
    print(save(root / "records/lock.json", proof))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "dev", "compress", "student"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
