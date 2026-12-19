"""Verify all exported site responses and score the predeclared splits using only NumPy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ("element", "atom", "context")
COMPARISONS = (("atom", "element"), ("context", "element"), ("context", "atom"))
TABLE = "8528b443e8edaa83649b9d63231f03b8376028ea4b79d74a1887ccec05d21dee"
GRAPHS = "a528febff09f51a28ec08193f2252c889c01e98476d8862e03172aca83b03cd3"
COLUMNS = ("tensor_A3_per_atom", "iso_A3", "anisotropy_A3", "relative_F_percent", "iso_signed_A3")


def file_sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(f, digest):
    if file_sha(f) != digest:
        raise ValueError("Incorrect data checksum")
    return json.loads(f.read_bytes())


def solve(x, a):
    """Assemble the full matrix from pair interactions in physical units."""
    n = len(x)
    if a.shape != (n,) or not ((a > 0.03) & (a < 4)).all():
        raise ValueError("Invalid static site value")
    distances = x[:, None] - x[None, :]
    r = np.linalg.norm(distances, axis=2)
    np.fill_diagonal(r, 1.0)
    if r.min() < 0.2:
        raise ValueError("Overlapping atoms")
    t = -0.39 * r**3 / np.sqrt(np.outer(a, a))
    fac = 1 - np.exp(t)
    damp = fac + t * np.exp(t)
    blocks = np.eye(3) * (fac / r**3)[:, :, None, None] - (3 * damp / r**5)[
        :, :, None, None
    ] * np.einsum("ijx,ijy->ijxy", distances, distances)
    np_index = np.arange(n)
    blocks[np_index, np_index] = np.eye(3) / a[:, None, None]
    system = blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    rhs = np.tile(np.eye(3), (n, 1))
    induced = np.linalg.solve(system, rhs)
    residual = float(np.abs(system @ induced - rhs).max())
    eigen = float(np.linalg.eigvalsh(system)[0])
    if not residual < 1e-9 or not eigen > 0:
        raise ValueError("Indefinite or ill-conditioned response")
    return rhs.T @ induced, residual, eigen


def anisotropy(p):
    return np.sqrt(1.5) * np.linalg.norm(p - p.trace() / 3 * np.eye(3))


def scores(p, target, n):
    delta = p - target
    iso = delta.trace() / 3
    fro = np.linalg.norm(delta)
    return np.array(
        [
            fro / n,
            abs(iso),
            abs(anisotropy(p) - anisotropy(target)),
            100 * fro / np.linalg.norm(target),
            iso,
        ]
    )


def sampled(diff, idx, counts):
    totals = np.stack([np.bincount(idx, weights=x) for x in diff.T], axis=1)
    sample = np.empty((4096, diff.shape[1]))
    rng = np.random.default_rng(137)
    for start in range(0, len(sample), 64):
        pick = rng.integers(0, len(counts), size=(64, len(counts)))
        sample[start : start + 64] = totals[pick].sum(1) / counts[pick].sum(1)[:, None]
    lower, upper = np.quantile(sample, [0.025, 0.975], axis=0)
    return dict(
        delta=diff.mean(0).tolist(),
        lower=lower.tolist(),
        upper=upper.tolist(),
        smaller=(diff < 0).mean(0).tolist(),
        passes=bool((upper[:2] < 0).all()),
    )


def choose(test):
    comp = test["pairs"]
    raw = comp["atom-element"]["passes"]
    ctx = comp["context-element"]["passes"]
    if raw:
        return "context" if ctx and comp["context-atom"]["passes"] else "atom"
    return "context" if ctx else "element"


def summarize(rows, by_key, primary):
    idxs = np.array([r["group"] for r in rows])
    _, idx, counts = np.unique(idxs, return_inverse=True, return_counts=True)
    idx = idx.reshape(-1)
    matrices = {arm: np.stack([by_key[r["uid"]][arm] for r in rows]) for arm in ARMS}
    stats = {}
    for arm, value in matrices.items():
        group_mean = np.stack([np.bincount(idx, weights=x) / counts for x in value.T], 1)
        stats[arm] = dict(
            mean=value.mean(0).tolist(),
            median=np.median(value, axis=0).tolist(),
            p90=np.quantile(value, 0.9, axis=0).tolist(),
            maximum=value.max(0).tolist(),
            equal_group_mean=group_mean.mean(0).tolist(),
            largest_fro=[rows[int(i)]["uid"] for i in np.argsort(-value[:, 0])[:5]],
        )
    pairs = {}
    if primary:
        for lhs, rhs in COMPARISONS:
            pairs[lhs + "-" + rhs] = sampled(matrices[lhs] - matrices[rhs], idx, counts)
    return dict(
        molecules=len(rows),
        scaffolds=len(counts),
        largest_group=int(counts.max()),
        scores=stats,
        pairs=pairs,
    )


def audit(folder):
    raw = read(folder / "tensors.json", TABLE)
    graphs = read(folder / "graphs.json", GRAPHS)
    lookup = {r["uid"]: r for r in raw}
    entries = graphs["records"]
    table = json.loads((folder / "response_tables.json").read_bytes())
    keys = [r["uid"] for r in entries]
    if (
        len(entries) != 7250
        or len(keys) != len(set(keys))
        or set(table) != set(ARMS)
        or any(set(table[a]) != set(keys) for a in ARMS)
    ):
        raise ValueError("Wrong prediction roster")
    maxima = {}
    by_key = {i: {} for i in keys}
    for arm in ARMS:
        largest = worst = 0.0
        lowest = np.inf
        groups = {}
        for rec in entries:
            uid = rec["uid"]
            item = lookup[uid]
            pred = table[arm][uid]
            alpha = np.asarray(pred["alpha"])
            xyz = np.asarray(item["x"])
            output, res, minimum = solve(xyz, alpha)
            worst = max(worst, res)
            lowest = min(lowest, minimum)
            matrix = np.array(pred["tensor"])
            gap = float(np.abs(output - matrix).max())
            if matrix.shape != (3, 3) or not gap < 1e-8 or not np.linalg.eigvalsh(output)[0] > 0:
                raise ValueError("Response solution mismatch")
            largest = max(largest, gap)
            by_key[uid][arm] = scores(output, np.asarray(item["A"]), rec["atoms"])
            for z, val in zip(item["z"], alpha.tolist(), strict=True):
                groups.setdefault(z, []).append(val)
        if arm == "element" and any(np.ptp(v) > 1e-12 for v in groups.values()):
            raise ValueError("Inconsistent elemental parameters")
        maxima[arm] = dict(
            matrices=len(keys),
            max_matrix_error=largest,
            max_residual=worst,
            minimum_eigenvalue=lowest,
            alpha_ranges={
                str(z): np.quantile(v, [0, 0.5, 1]).tolist() for z, v in sorted(groups.items())
            },
        )
    sets = {}
    for s in ("train", "validation", "test", "showcase", "extra_CCSD", "extra_B3LYP"):
        rows = [r for r in entries if r["part"] == s]
        sets[s] = summarize(rows, by_key, s == "test")
        if sets[s]["molecules"] != graphs["groups"][s]["molecules"]:
            raise ValueError("Incomplete split")
    for label, z in (("with_S", 16), ("with_Cl", 17)):
        part = [r for r in entries if r["part"] == "test" and z in lookup[r["uid"]]["z"]]
        sets[label] = summarize(part, by_key, False) if part else None
    chosen = choose(sets["test"])
    return dict(
        selection=chosen,
        columns=list(COLUMNS),
        sets=sets,
        checks=maxima,
        tables_sha256=file_sha(folder / "response_tables.json"),
        repeats=4096,
        seed=137,
        thole=0.39,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    r = audit(a.folder)
    a.dest.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    test = r["sets"]["test"]
    print("selected", r["selection"])
    for arm in ARMS:
        print(arm, test["scores"][arm]["mean"], r["checks"][arm]["minimum_eigenvalue"])
    for comparison, entry in test["pairs"].items():
        print(comparison, entry["delta"][:2], entry["lower"][:2], entry["upper"][:2])


if __name__ == "__main__":
    main()
