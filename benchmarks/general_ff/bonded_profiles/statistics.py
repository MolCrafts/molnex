"""Sufficient statistics for all graph parameters. Recreate and discard after use.

For coefficient vector c the mean squared force error is [c;1]' H [c;1].
The relative energy residual is U [c;1]. Thus parameter learning never
needs to reopen a trajectory, approximate a derivative or differentiate twice.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg.blas import dsyrk

from bonded_profiles import embeddings, graph, physics, targets, vdw
from chemistry import mapped_mol
from field_response.common import digest, read, require, save

W = (537, 2, 13, 3, 3, 7, 3, 5, 8, 6, 4, 1)
KINDS = (0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4)
INTEGER = (1, 4, 7, 10)
DATA = None


def generate(g, x, e, f, work):
    keep = physics.label_quality(x, f)
    require(keep.sum() >= 5, "Too few usable frames")
    if not keep.all():
        x, e, f = x[keep], e[keep], f[keep]
    n = g.width + 1
    y = work[: x.size * n].reshape(*x.shape, n)
    u, _ = physics.design(g, x, storage=y)
    nb, fn = physics.nonbonded(g, x)
    y[..., -1] = fn - f
    z = physics.centered(np.column_stack((u, nb.sum(1) - e)))
    m = y.reshape(-1, n)
    # Compute only the upper triangle, with each force component weighted equally.
    upper = dsyrk(1.0 / len(m), m.T, lower=0)
    c = np.r_[physics.prior(g), 1.0]
    v = z @ c
    w = m @ c
    direct = np.array([(w * w).mean(), (v * v).mean()])
    require(np.isfinite(upper).all() and np.isfinite(direct).all(), "Invalid design")
    return upper, z, keep, direct


def full(upper):
    return upper + np.triu(upper, 1).T


def params(root, base, lj, split):
    t = targets.Targets(root, base, split)
    h = embeddings.load(root, base, split)
    offsets = np.cumsum([0] + [len(r["z"]) for r in t.rows])
    m = vdw.decode(read(lj, graph.LJ_DIGEST)["tables"]["arithmetic"])
    require(h.shape == (offsets[-1], 513), "State count")
    return t, h, offsets, m


def block(args):
    dest, start, end = args
    t, h, offsets, table = DATA
    path = dest / f"{start:05d}.bin"
    meta = path.with_suffix(".json")
    require(not path.exists() and not meta.exists(), "Nonempty cache")
    records = []
    start_time = perf_counter()
    work = np.empty(0)
    with path.open("xb") as output:
        for i in range(start, end):
            r = t.rows[i]
            g = graph.build(mapped_mol(r["smiles"]), h[offsets[i] : offsets[i + 1]], table)
            x, e, f = t[i]
            size = x.size * (g.width + 1)
            if len(work) < size:
                work = np.empty(int(size * 1.2))
            upper, z, keep, mse = generate(g, x, e, f, work)
            arrays = g.inputs()
            counts = (len(g.vertex), *g.counts)
            require(
                all(a.shape == (counts[k], d) for a, k, d in zip(arrays, KINDS, W, strict=True)),
                "Feature shape",
            )
            pos = output.tell() // 4
            for a in arrays:
                np.asarray(a, dtype="<f4", order="C").tofile(output)
            # A contiguous half-matrix reduces temporary storage, and is expanded exactly once.
            upper = upper.astype("<f4")
            for j in range(len(upper)):
                output.write(upper[j, j:].tobytes())
            np.asarray(z, dtype="<f4", order="C").tofile(output)
            if i in range(start, start + 2):
                c = np.r_[physics.prior(g), 1.0]
                delta = physics.evaluate(g, x[keep], c[:-1])
                check = [
                    np.mean((delta[1] - f[keep]) ** 2),
                    np.mean(physics.centered(delta[0].sum(1) - e[keep]) ** 2),
                ]
                np.testing.assert_allclose(check, mse, rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(c @ full(upper) @ c, mse[0], rtol=1e-5, atol=5e-4)
            records.append(
                [i, pos, *counts, g.width, len(z), len(g.z), r["frames"] - len(z), *mse.tolist()]
            )
    token = save(meta, dict(file=digest(path), rows=records))
    print(t.rows[start]["pool"], start, end, round(perf_counter() - start_time, 1), flush=True)
    return meta.name, token


def signature():
    return {
        Path(m.__file__).name: digest(m.__file__)
        for m in (embeddings, graph, physics, targets, vdw)
    } | {"statistics.py": digest(__file__)}


def build(a):
    import multiprocessing as mp

    global DATA
    require(
        1 <= a.workers <= 12 and os.environ["OPENBLAS_NUM_THREADS"] == "1", "Unexpected CPU load"
    )
    for split in ("dev", "fit"):
        start = perf_counter()
        DATA = params(a.root, a.base, a.lj, split)
        n = len(DATA[0].rows)
        folder = a.base / split / "design"
        folder.mkdir(exist_ok=True)
        parts = {}
        tasks = []
        for i in range(0, n, 128):
            part = folder / f"{i:05d}.json"
            if part.exists():
                rec = read(part)
                require(
                    digest(part.with_suffix(".bin")) == rec["file"]
                    and rec["rows"][0][0] == i
                    and rec["rows"][-1][0] == min(i + 128, n) - 1,
                    "Incomplete part",
                )
                parts[part.name] = digest(part)
            else:
                tasks.append((folder, i, min(i + 128, n)))
        if tasks:
            with ProcessPoolExecutor(
                max_workers=a.workers, mp_context=mp.get_context("fork")
            ) as pool:
                parts.update(dict(pool.map(block, tasks)))
        records = [r for name in sorted(parts) for r in read(folder / name, parts[name])["rows"]]
        require([r[0] for r in records] == list(range(n)), "Order")
        summary = dict(
            signature=signature(),
            split=split,
            pieces=parts,
            lj=graph.LJ_DIGEST,
            census=targets.CENSUS,
            graphs=n,
            atoms=sum(r[9] for r in records),
            excluded=sum(r[10] for r in records),
            frames=sum(r[8] for r in records),
            seconds=perf_counter() - start,
            labels=targets.QUANTILES,
            widths=np.quantile([r[7] for r in records], targets.QUANTILES).tolist(),
            prior_rms=np.sqrt([r[11:13] for r in records]).mean(0).tolist(),
            total_bytes=sum(p.stat().st_size for p in folder.glob("*.bin")),
        )
        print(
            split,
            {k: v for k, v in summary.items() if k not in ("signature", "pieces")},
            save(a.root / "records" / (split + "-design.json"), summary),
            flush=True,
        )
        DATA = None


class Records:
    def __init__(self, root, base, split):
        folder = base / split / "design"
        data = read(root / "records" / (split + "-design.json"))
        require(
            data["signature"] == signature()
            and data["lj"] == graph.LJ_DIGEST
            and data["census"] == targets.CENSUS
            and data["split"] == split,
            "Stale design",
        )
        self.rows = []
        self.arrays = []
        for name, h in sorted(data["pieces"].items()):
            info = read(folder / name, h)
            path = (folder / name).with_suffix(".bin")
            require(digest(path) == info["file"], "Damaged training design")
            raw = np.memmap(path, dtype="<f4", mode="r")
            self.rows.extend(info["rows"])
            self.arrays.extend([raw] * len(info["rows"]))
        require(len(self.rows) == data["graphs"], "Molecule coverage")

    def __getitem__(self, i):
        a = self.arrays[i]
        row = self.rows[i]
        require(row[0] == i, "Incorrect sample index")
        pos = row[1]
        result = []
        for k, w in zip(KINDS, W, strict=True):
            size = w * row[2 + k]
            result.append(a[pos : pos + size].reshape(-1, w))
            pos += size
        n, m = row[7] + 1, row[8]
        size = n * (n + 1) // 2
        upper = a[pos : pos + size]
        pos += size
        energy = a[pos : pos + n * m].reshape(m, n)
        return result, upper, energy


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "lj"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    build(p.parse_args())
