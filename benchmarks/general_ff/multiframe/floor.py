"""What can *any* set of equivalent, conserved, conformation-independent monopoles do?

The unconstrained graph-specific solutions here have access to the targets.
Only their objective values are reported. No oracle charge enters a model.
Rows are two poses of the same molecule, in unchanged atom order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from nonbonded.identity import digest, read, save

PILOT = "pilot-48"
DIP = 3.0


def projection(eq):
    groups = mp.core.AtomPartition(eq)
    m = groups.membership_matrix()
    sizes = groups.counts
    # Orthonormal columns in atom space, the first rotated axis moves net charge.
    q, _ = np.linalg.qr(sizes[:, None] ** 0.5, mode="complete")
    return (m / np.sqrt(sizes)[None]) @ q[:, 1:]


def solve(g, b, c, net, z):
    n = len(g)
    q = np.full(n, net / n)
    a = z.T @ g @ z
    rhs = z.T @ (b - g @ q)
    if len(rhs):
        dx = np.linalg.lstsq(a, rhs, rcond=1.0e-13)[0]
        q += z @ dx
    eff = float(q @ g @ q - 2 * b @ q + c)
    grad = float(np.linalg.norm(z.T @ (g @ q - b)))
    if (
        abs(q.sum() - net) > 1.0e-9
        or not np.isfinite(q).all()
        or not -1.0e-7 <= eff
        or grad > 1.0e-5
    ):
        raise ValueError(("Nonstationary or invalid solution", grad, eff))
    return max(0.0, eff), grad, float(np.max(abs(q)))


def parts(a):
    cursor = off = 0
    for i, n in enumerate(a["n"]):
        at = slice(off, off + n)
        terms = slice(cursor, cursor + n * n)
        xyz = a["xyz"][:, at]
        mu = a["moment"][:, i]
        surface = (a["gram"][:, terms].reshape(2, n, n), a["linear"][:, at], a["constant"][:, i])
        moment = (xyz @ xyz.transpose(0, 2, 1), np.einsum("sij,sj->si", xyz, mu), np.sum(mu**2, 1))
        combined = tuple(x + DIP**2 * y for x, y in zip(surface, moment, strict=True))
        yield i, at, dict(esp=surface, dipole=moment, combined=combined)
        off += n
        cursor += n * n
    if off != len(a["eq"]) or cursor != a["gram"].shape[1]:
        raise ValueError("Bad atom or Gram counts")


def report(a, indices):
    data = {}
    worst = largest = 0.0
    for i, at, types in parts(a):
        if not indices[i]:
            continue
        z = projection(a["eq"][at])
        for name, (g, b, c) in types.items():
            entry = data.setdefault(name, [])

            def opt(mat, vec, base):
                nonlocal worst, largest
                result, d, m = solve(mat, vec, base, a["net"][i], z)
                worst = max(worst, d)
                largest = max(largest, m)
                return result

            individual = np.array([opt(g[x], b[x], c[x]) for x in range(2)])
            common = opt(g.mean(0), b.mean(0), c.mean())
            raw = []
            for model in ("b8m", "r1"):
                q = a[model + "_original"][at]
                raw.append(np.einsum("i,sij,j->s", q, g, q) - 2 * b @ q + c)
            scores = np.asarray(raw).mean(1)
            if not individual.mean() - 1.0e-7 <= common <= scores.min() + 1.0e-7:
                raise ValueError("Inconsistent bounds")
            entry.append([*individual, individual.mean(), common, *scores])
    out = {}
    for task, values in data.items():
        raw = np.asarray(values)
        if not len(raw) or not np.isfinite(raw).all():
            raise ValueError("Missing values")
        out[task] = dict(
            sqrt_mean_quadratic=np.sqrt(raw.mean(0)).tolist(),
            mean_sqrt_quadratic=np.sqrt(raw).mean(0).tolist(),
            median_sqrt_quadratic=np.median(np.sqrt(raw), axis=0).tolist(),
        )
    return dict(
        values=out, graphs=int(indices.sum()), max_stationarity=worst, max_abs_oracle_charge=largest
    )


def evaluate(root, stage, stamp):
    src = root / "cache"
    desc = read(src / (stage + ".json"), stamp)
    if digest(src / (stage + ".npz")) != desc["arrays"]:
        raise ValueError("Target digest")
    with np.load(src / (stage + ".npz"), allow_pickle=False) as f:
        a = {
            k: f[k]
            for k in (
                "n",
                "net",
                "eq",
                "gram",
                "linear",
                "constant",
                "xyz",
                "moment",
                "b8m_original",
                "r1_original",
                "dev",
            )
        }
    if stage == PILOT and (len(a["n"]) != 48 or a["dev"].any()):
        raise ValueError("Not the pilot set")
    out = dict(
        source=digest(Path(__file__)),
        inputs=stamp,
        columns=["per_pose_1", "per_pose_2", "per_pose", "one_table", "b8m", "r1"],
        metrics=dict(esp="kcal/mol/e", dipole="D", combined="sqrt(ESP^2+9*dipole^2)"),
        groups={},
    )
    for name, mask in (("fit", ~a["dev"]), ("dev", a["dev"])):
        if mask.any():
            cell = report(a, mask)
            out["groups"][name] = cell
            print(name, cell["graphs"], cell["max_stationarity"], cell["max_abs_oracle_charge"])
            for key, v in cell["values"].items():
                print(key, np.round(v["mean_sqrt_quadratic"], 5))
    print(save(root / "evidence" / (stage + "-floor.json"), out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=(PILOT, "fitting"))
    p.add_argument("stamp")
    evaluate(**vars(p.parse_args()))
