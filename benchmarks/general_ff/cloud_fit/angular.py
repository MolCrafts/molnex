"""How much can R1's optional permanent angular terms explain on the dev dimers?

Read-only offline diagnostic. Use molpot's existing SlaterMultipole and
independently sum its radial derivatives in NumPy. No parameter fitting.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from spherical import evaluate
from tensordict import TensorDict

from chemistry import features, mapped_mol
from cloud_fit.diagnostics import DEV, SPEC
from cross_domain.freeze import B8M
from generalization.contacts import cartesian, sources
from generalization.references import extract
from medium.shards import load
from nonbonded.identity import digest, save
from predict import density_field, graph, laboratory
from reference import COULOMB, ELEMENTS
from rigid_force.radial import displacement


def multipoles(left, right, d, r):
    n = d / r[..., None]

    def field(site, lhs):
        def column(k):
            a = site[k].numpy()
            return a[None, :, None] if lhs else a[None, None, :]

        pop = column("shell_population")
        z = column("core")
        t = column("shell_inverse_width") * r[..., None]
        q = z - pop.sum(-1)
        shells = pop * np.exp(-t)
        a = q + np.sum(shells * (1 + t + 0.5 * t * t), axis=-1)
        b = a + np.sum(shells * t**3, axis=-1) / 6.0
        return a, b, column("dipole"), column("quadrupole")

    def dot(a, b):
        return np.sum(a * b, -1)

    def proj(a):
        return (a @ n[..., None])[..., 0]

    a, b, m, h = field(left, True)
    f, g, v, u = field(right, False)
    s = dot(m, n)
    z = dot(v, n)
    p = proj(h)
    t = proj(u)
    sp = dot(p, n)
    st = dot(t, n)
    dip = (s * f - z * a) / r**2 + (dot(m, v) - 3 * s * z) / r**3
    quad = (sp * g + st * b) / r**3
    quad += (5 * (s * st - z * sp) - 2 * (dot(m, t) - dot(v, p))) / r**4
    quad += (35 * sp * st - 20 * dot(p, t) + 2 * (h * u).sum((-2, -1))) / (3 * r**5)
    return COULOMB * np.stack([dip.sum((1, 2)), quad.sum((1, 2))], 1)


def check(x, a, b, comp, oracle):
    nf, na, _ = x.shape
    n = len(a["core"])
    fields = {k: torch.cat((a[k], b[k]), 0).repeat((nf,) + (1,) * (a[k].ndim - 1)) for k in a}
    pairs = torch.cartesian_prod(torch.arange(n), torch.arange(n, na))
    ix = (pairs[None] + torch.arange(nf)[:, None, None] * na).reshape(-1, 2)
    frame = TensorDict(
        dict(
            atoms=dict(pos=torch.from_numpy(x).reshape(-1, 3)),
            pairs=dict(pair_index=ix, relation=torch.zeros(len(ix), dtype=torch.long)),
        ),
        batch_size=[],
    )
    errors = []
    for j in (2, 1, 0):
        _, raw = oracle.pair_energy(frame, **fields)
        t = raw.view(nf, -1).sum(1).numpy()
        expected = comp[:, : j + 1].sum(1)
        errors.append(float(np.max(abs(t - expected))))
        if j:
            col = "quadrupole" if j == 2 else "dipole"
            fields[col] = torch.zeros_like(fields[col])
    return max(errors)


@torch.inference_mode()
def run(root, work, production):
    if digest(work / "evidence/acceptance.md") != SPEC:
        raise ValueError("Unexpected scope")
    torch.set_num_threads(1)
    model, _ = load(production / "shards/b8m", ELEMENTS, "joint", expected_hash=B8M)
    bundle, sites = sources(root)
    reference = extract(root, "dev", DEV)
    poses = bundle["orientations"]
    kernel = density_field()

    @lru_cache(maxsize=None)
    def infer(uid):
        site = sites[uid]
        g = graph(site["z"], features(mapped_mol(site["smiles"])))
        raw = model(g, reference=True)["physical"]
        np.testing.assert_allclose(raw["charge"].numpy(), site["q"], atol=1e-11, rtol=0)
        return raw, g

    @lru_cache(maxsize=None)
    def lab(k):
        view = poses[k]
        return laboratory(*infer(view["id"]), torch.tensor(view["x"], dtype=torch.float64))

    values = []
    cats = []
    worst = 0.0
    for i, p in enumerate(bundle["records"]):
        if p["split"] != "dev":
            continue
        x = cartesian(poses, p)
        a, b = [sites[p[k]] for k in ("left", "right")]
        d, r = displacement(x, len(a["z"]))
        u = evaluate(r, dict(a, b7s=a["effective"]), dict(b, b7s=b["effective"]))
        if not (reference["original"][len(values) : len(values) + 3] == i).all():
            raise ValueError("Reordered targets")
        for j, pose in enumerate(p["poses"]):
            left = lab(pose["a"])
            right = lab(pose["b"])
            v = multipoles(left, right, d[j : j + 1], r[j : j + 1])
            comp = np.column_stack([u[j : j + 1, 2], v])
            worst = max(worst, check(x[j : j + 1], left, right, comp, kernel))
            values.append(np.cumsum(comp[0]))
            cats.append(p["category"])
        if len(values) % 384 == 0:
            print(len(values), worst, flush=True)
    err = np.array(values) - reference["coulomb"][:, None]
    if worst > 1e-6 or not np.isfinite(err).all():
        raise ValueError(("Pair mismatch", worst))
    cats = np.array(cats)
    results = {}
    for key in ("all", *sorted(set(cats))):
        sub = err if key == "all" else err[cats == key]
        cube = sub.reshape(-1, 3, 3)
        out = dict(
            mae=abs(sub).mean(0).tolist(),
            distance=abs(cube).mean(0).tolist(),
            bias=cube.mean(0).tolist(),
        )
        print(key, np.round(out["mae"], 4), np.round(out["distance"][0], 4))
        results[key] = out
    data = dict(
        spec=SPEC,
        dev=DEV,
        model=B8M,
        code=digest(Path(__file__)),
        methods=["spherical", "dipole", "quadrupole"],
        max_delta=worst,
        results=results,
    )
    print(save(work / "evidence/angular.json", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "production"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
