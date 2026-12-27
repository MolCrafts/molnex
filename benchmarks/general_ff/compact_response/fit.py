"""Exactly the two registered #125 response fits, using only small-model hidden features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from compact_response import encoder
from deformation import basis, dataset, frozen, project, records, response, shape, trial
from field_response.common import require
from nonbonded.identity import digest, save
from predict import axes_for
from reference import DEBYE

SPEC = "624c54a0edcb38a3e0e08a4fe3fc9d76961ebea2cd7b58d66bae52b1d9db5c1e"
ARMS = dict(local=0.001, all=0.01)
GAP = 2.0


def rows(source):
    h, v = records.load_arrays(source / "records", "frames", records.FRAMES, dataset)
    data = dataset.inputs(source)
    require(
        v["coords"].shape == (sum(r["frames"] * len(r["z"]) for r in data), 3), "Coordinate layout"
    )
    out = []
    for r, z, q in zip(h["records"], data, h["quality"], strict=True):
        if not q["eligible"]:
            continue
        require(r["uid"] == z["uid"] and r["z"] == z["z"], "Bad atom map")
        k, m, i, j = r["frames"], len(r["z"]), r["start"], r["offset"]
        x = v["coords"][j : j + m * k].reshape(k, m, 3)
        y = v["dipoles"][i : i + k]
        out.append((z, x, y))
    require(len(out) == 1774, "Source population")
    return out


def graph(g, q, h):
    return records.Graph(
        g["z"].numpy(),
        g["edge"].numpy(),
        g["pairs"].numpy(),
        g["node"].numpy(),
        g["equivalent"].numpy(),
        axes_for(g).numpy(),
        np.column_stack((q[:, 1:7], h)),
    )


def attach(items, graphs, values, variant):
    width = 512 if variant == "shared" else 256
    cases = []
    for (r, x, y), g, (v, h) in zip(items, graphs, values, strict=True):
        z = graph(g, v, h[:, :width])
        require(
            abs(z.q.sum() - r["net"]) < 1.0e-10 and z.nodes.shape == (len(z.q), 24),
            "Unbalanced graph",
        )
        cases.append(records.Example(r["uid"], r["net"], r["split"], z, x, y, True))
    return cases


def check(student, graphs, values):
    check = graphs[:18]
    zs = sorted({int(z) for g in check for z in g["z"]})
    errors = []
    sizes = {}
    for variant in encoder.VARIANTS:
        width = 512 if variant == "shared" else 256
        for k in (0, 1, 2):
            net = encoder.Physical(encoder.prior(student), variant, zs, k, motion=k > 0)
            key = f"{variant}_{k}"
            sizes[key] = sum(v.numel() for v in net.parameters())
            for (v, h), t in zip(
                values[: len(check)], encoder.predict(net, check, 143), strict=True
            ):
                wanted = v[:, 1 : 2 + encoder.RANK[k]]
                if k:
                    wanted = np.column_stack((wanted, h[:, :width]))
                errors.append(float(abs(wanted - t).max()))
    require(max(errors) < 1.0e-10, "Cut prior mismatch")
    return dict(elements=zs, retained=sizes, peak=max(errors), checks=len(errors))


def train(fit, w):
    proof = project.pilot(fit, w)
    print("pilot", proof, flush=True)
    # Same per-net and per-template weighting as #125. Accumulate normal
    # equations directly so a second copy of all design columns is unnecessary.
    counts = {k: sum(r.net == k for r in fit) for k in (-1, 0, 1)}
    first = change = 0.0
    for r in fit:
        view = project.one(r, w)
        scale = 1 / (3 * counts[r.net])

        def gram(d, y):
            m = np.concatenate((d, y[..., None]), axis=-1).reshape(-1, d.shape[-1] + 1)
            return (m.T @ m) * (scale / len(y))

        first += gram(view.matrix, view.y)
        change += gram(view.motion, view.dy)
    a = first + GAP * change
    return {
        k: project.solve(a, trial.indices(trial.ARMS[k], len(a) - 1), reg)
        for k, reg in ARMS.items()
    }, proof


def validate(dev, w, params):
    labels = np.array([r.net for r in dev])
    sizes = np.array([len(r.x) for r in dev])
    scores = {}
    baseline = None
    for mode, b in dict(prior=None, **params).items():
        values = []
        site = 0.0
        replay = 0.0
        for j, r in enumerate(dev):
            p = basis.base(r.g, r.x)
            if b is not None:
                table = response.export(r.g, w, b)
                v = response.corrections(table, r.x)
                add = v.sum(1) * DEBYE
                site = max(site, float(np.linalg.norm(v, axis=-1).max()))
                replay = max(replay, float(np.max(abs(add - basis.design(r.g, r.x, w) @ b))))
                p += add
            op = basis.align(r.x, r.g.z > 1)
            v = r.target - p
            values.append((v, basis.differences(v, op), basis.differences(p, op)))
        require(replay < 1.0e-10, "Different exported moments")
        m = trial.metrics(*(np.concatenate(v) for v in zip(*values, strict=True)), sizes)
        report = trial.describe(m, labels, baseline)
        if b is None:
            baseline = m
        scores[mode] = dict(metrics=report, site_peak_eA=site, gap_D=replay)
        print(mode, [report["all"][k] for k in ("first_D", "other_D", "response_D")], flush=True)
    return scores


@torch.inference_mode()
def run(a):
    require(digest(a.root / "evidence/spec.md") == SPEC, "Plan changed")
    items = rows(a.dev)
    graphs = [frozen.parse(r[0]) for r in items]
    base = encoder.prior(a.student)
    values = list(encoder.joint(base, graphs))
    proof = check(a.student, graphs, values)
    print("branches", proof, flush=True)
    analysis = {}
    params = {}
    for kind in encoder.VARIANTS:
        print(kind, flush=True)
        cases = attach(items, graphs, values, kind)
        fit = [r for r in cases if r.split == "fit"]
        dev = [r for r in cases if r.split == "dev"]
        require(len(fit) == 1434 and len(dev) == 340, "Changed training split")
        w = shape.fit(fit)
        b, pilot = train(fit, w)
        scores = validate(dev, w, b)
        analysis[kind] = dict(
            pilot=pilot, dev=scores, coverage=float(w.pop("coverage")), fit=len(fit), n=len(dev)
        )
        params.update({kind + "." + k: v for k, v in {**w, **b}.items()})
    dst = a.root / "records/response.npz"
    np.savez(dst, **params)
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                program=digest(__file__),
                module=digest(encoder.__file__),
                shape=digest(shape.__file__),
                basis=digest(basis.__file__),
                spec=SPEC,
                archive=encoder.ARCHIVE,
                arrays=digest(dst),
                frames=records.FRAMES,
                branches=proof,
                models=analysis,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dev", "student"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
