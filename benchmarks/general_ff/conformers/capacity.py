"""Project dipoles onto nested static basis sets, without exporting fitted parameters.

No predictor or training labels are read. Each column corresponds to an allowed
group coefficient. Each molecule sees its own reference, so use only for bounds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

import axes
import chemistry
from conformers.bound import basis, dipole
from conformers.data import DATA, describe, frame, inputs
from nonbonded.identity import digest, save
from reference import DEBYE

SPEC = "f742c1312318ed3625d64b3cbc28bbeedd3c79861e3f4329dd740a7618b154fc"
MODELS = ("tied", "free", "axial", "both", "per_frame")


def local(x, recipe):
    """Use the actual deployable signed axis masks, independently per geometry."""
    m, n, c = x.shape
    if not m or c != 3 or recipe.shape != (n, 4):
        raise ValueError("Recipe layout")
    orient, masks = mp.ff.charge.MultipoleFrames(recipe).basis(x)

    def term(j, k):
        return orient[:, :, j, :] * masks[:, :, k, None]

    return term(2, 1), term(0, 0)


def rotation_check(x, recipe, z, u):
    rng = np.random.default_rng(137)
    orth = np.linalg.qr(rng.standard_normal((len(x), 3, 3)))[0]
    orth[:, 0, :] *= np.linalg.det(orth)[:, None]
    rot = x @ orth + rng.normal(size=(len(x), 1, 3))
    new_z, new_u = local(rot, recipe)
    np.testing.assert_allclose(new_z, z @ orth, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(new_u, u @ orth, rtol=0.0, atol=1e-9)
    for j in {0, len(x) - 1}:
        single = local(x[j : j + 1], recipe)
        for subset, part in zip(single, (z, u), strict=True):
            np.testing.assert_allclose(subset[0], part[j], rtol=0.0, atol=1e-12)


def posewise(d, mu):
    """Fit one symmetric neutral correction per pose, unrestricted across poses."""
    u, s, v = np.linalg.svd(d, full_matrices=False)
    sm = s.max(-1, keepdims=True, initial=0.0)
    active = s > np.finfo(float).eps * max(d.shape[1:]) * sm
    projected = np.einsum("mjk,mj->mk", u, mu) * active
    coeff = np.einsum("mki,mk->mi", v, projected / np.where(active, s, 1.0))
    ref = np.einsum("mjk,mk->mj", u, projected)
    err = np.einsum("mjk,mk->mj", d, coeff) - ref
    if np.max(np.abs(err)) > 1e-7:
        raise ValueError("Unstable per-frame projection")
    return dict(
        rms=float(np.linalg.norm(ref - mu) / np.sqrt(len(mu))),
        rank=int(active.sum()),
        dimensions=len(mu) * d.shape[-1],
    )


def study(x, mu, net, eq, recipe, check=False):
    x = np.asarray(x, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    m, n, c = x.shape
    if (
        mu.shape != (m, 3)
        or c != 3
        or n != len(eq)
        or not np.isfinite(x).all()
        or not np.isfinite(mu).all()
    ):
        raise ValueError("Mismatched or nonfinite geometry")
    z, u = local(x, recipe)
    if check:
        rotation_check(x, recipe, z, u)
    group = mp.core.AtomPartition(eq).membership_matrix()
    x0 = mp.op.center_points(x)[0]
    q0 = np.full(n, net / n, dtype=float)
    y = mu - dipole(x, q0)

    def design(r, b):
        return DEBYE * np.einsum("mnc,nk->mck", r, b)

    b = basis(eq)
    d = design(x0, b)
    nonzero = [
        group[:, np.any(cols != 0.0, axis=(0, 1))]
        for cols in (design(z, group), design(u, group))
    ]

    def oracle(charges, *terms):
        cols = [design(x0, charges)]
        for grid, tie in terms:
            cols.append(design(grid, tie))
        a = np.concatenate(cols, axis=2)
        a = a.reshape(m * c, a.shape[-1])
        v, _, rank, _ = np.linalg.lstsq(a, y.ravel(), rcond=None)
        residual = (a @ v - y.ravel()).reshape(m, 3)
        k = charges.shape[1]
        q = q0 + charges @ v[:k]
        moments = np.zeros_like(x)
        for grid, tie in terms:
            h = tie.shape[1]
            moments += grid * (tie @ v[k : k + h])[None, :, None]
            k += h
        # Rebuild the forward formula by site, no basis-vector contraction.
        np.testing.assert_allclose(dipole(x, q, moments) - mu, residual, rtol=0.0, atol=1e-8)
        norm = np.linalg.norm(a.T @ residual.ravel()) / (
            1 + np.linalg.norm(a) * np.linalg.norm(y)
        )
        if abs(q.sum() - net) > 1e-8 or not 0 <= norm < 1e-8 or k != len(v):
            raise ValueError("Unstable projection")
        return dict(
            rms=float(np.linalg.norm(residual) / np.sqrt(m)),
            rank=int(rank),
            dimensions=len(v),
            peak_q=float(abs(q).max()),
            peak_mu=float(DEBYE * np.linalg.norm(moments, axis=2).max()),
            stationary=float(norm),
        )

    result = dict(
        tied=oracle(b),
        free=oracle(basis(np.arange(n))),
        axial=oracle(b, (z, nonzero[0])),
        both=oracle(b, (z, nonzero[0]), (u, nonzero[1])),
        per_frame=posewise(d, y),
        observations=m * c,
    )
    for k, j in (("free", "tied"), ("per_frame", "tied"), ("both", "axial"), ("axial", "tied")):
        if result[k]["rms"] > result[j]["rms"] + 1e-8:
            raise ValueError("Nested projection failed")
    return result


def aggregate(rows):
    return {
        k: dict(
            **{key: describe([r[k][key] for r in rows]) for key in rows[0][k]},
            rank_fraction=describe([r[k]["rank"] / r["observations"] for r in rows]),
            nearly_full=sum(r[k]["rank"] >= 0.9 * r["observations"] for r in rows),
            rank_deficient=sum(
                r[k]["rank"] < min(r["observations"], r[k]["dimensions"]) for r in rows
            ),
        )
        for k in MODELS
    }


def run(root):
    if digest(root / "evidence/diagnostic.md") != SPEC:
        raise ValueError("Wrong secondary protocol")
    header, a = inputs(root)
    all_results = []
    for i, (r, qa) in enumerate(zip(header["records"], header["quality"], strict=True)):
        x, mu = frame(a, r)
        f = chemistry.features(chemistry.mapped_mol(r["smiles"]))
        eq = f["equivalent"]
        recipe = axes.recipes(np.array(r["z"]), f["pairs"], eq, f["node"])
        result = study(x, mu, r["net"], eq, recipe, check=i % 17 == 0)
        np.testing.assert_allclose(
            result["tied"]["rms"], qa["bound"]["rms"], rtol=0.0, atol=1e-9
        )
        all_results.append(dict(uid=r["uid"], net=r["net"], **result))
        if (i + 1) % 512 == 0:
            print(i + 1, flush=True)
    stats = {}
    for name, neutral in (("neutral", True), ("charged", False)):
        group = [r for r in all_results if (r["net"] == 0) == neutral]
        stats[name] = aggregate(group)
        print(name, len(group), {k: v["rms"]["mean"] for k, v in stats[name].items()})
    sources = {
        p: digest(Path(f))
        for p, f in (
            ("analysis", __file__),
            ("axes", axes.__file__),
            ("features", chemistry.__file__),
        )
    }
    print(
        save(
            root / "evidence/capacity.json",
            dict(sources=sources, data=DATA, protocol=SPEC, stats=stats, results=all_results),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
