"""Subset of completed fitting pairs for bounded feasibility checks, never a fit manifest."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from multiframe.direct import LATENT, MBIS, NAMES, restore
from multiframe.first import TRAIN
from multiframe.latent import MODELS, roster
from multiframe.moments import compress, concatenate, operators, panel
from nonbonded.identity import digest, read, save


def choose(root, rows, n):
    pairs = []
    if n % 3:
        raise ValueError("Use equal-sized charge bands")
    bands = {-1: 0, 0: 0, 1: 0}
    for i, r in enumerate(rows):
        if r["split"] != "fit" or bands[r["net"]] >= n // 3:
            continue
        files = [root / k / (r["uid"] + "_base.npz") for k in NAMES]
        if not all(p.is_file() for p in files):
            continue
        pairs.append(i)
        bands[r["net"]] += 1
        if len(pairs) == n:
            break
    if len(pairs) != n:
        raise ValueError("Incomplete pilot")
    return np.asarray(pairs)


def make(root, n=48):
    rows, other = roster(root)
    ids = [r["uid"] for r in rows]
    h = restore(root, "latent", LATENT, ids)
    b = restore(root, "mbis", MBIS, ids)
    info = read(root / "panels.json", TRAIN)
    selected = choose(root, rows, n)

    def ranges(counts):
        start = np.cumsum(counts) - counts
        return np.concatenate([np.arange(start[i], start[i] + counts[i]) for i in selected])

    atoms, bonds, grams = [ranges(counts) for counts in (h["n"], h["m"], h["n"] ** 2)]
    cache = {
        k: v[{len(rows): selected, len(h["formal"]): atoms, len(h["ij"]): bonds}[len(v)]]
        if k not in ("b8m_w", "r1_w")
        else v
        for k, v in h.items()
    }
    cache.update(
        mbis_constant=b["constant"][selected],
        mbis_linear=b["linear"][atoms],
        mbis_moment=b["moment"][selected],
    )
    parts = []
    receipts = []
    offsets = np.cumsum(h["n"]) - h["n"]
    with ExitStack() as stack:
        for name in NAMES:
            surfaces = panel(root, name, stack)
            out = []
            for ix in selected:
                item = rows[ix]
                uid = item["uid"]
                r = item if name == "independent" else other[uid]
                path = root / name / (uid + "_base.npz")
                with np.load(path, allow_pickle=False) as f:
                    if (
                        str(f["panel_hash"]) != info["panels"][name]
                        or str(f["calculator"]) != info["calculator"]
                        or abs(float(f["electrons"]) - sum(r["z"]) + r["net"]) > 1.0e-6
                    ):
                        raise ValueError("Different PBE0 pilot setup")
                    p = surfaces[uid + "_base_1.6"]
                    sl = slice(offsets[ix], offsets[ix] + h["n"][ix])
                    q = [h[k + "_original"][sl] for k in MODELS]
                    v, _ = compress(operators(r, p), f["1.6"], f["dipole"], q)
                    out.append(v)
                receipts.append([name, uid, digest(path)])
            parts.append(concatenate(out))
    np.testing.assert_array_equal(parts[0]["gram"], b["gram"][grams])
    cache.update({k: np.stack([a[k] for a in parts]) for k in parts[0]})
    path = root / "cache" / f"pilot-{n}.npz"
    if path.exists():
        raise ValueError("Pilot already sealed")
    np.savez(path, **cache)
    print(
        len(selected),
        cache["n"].min(),
        cache["n"].max(),
        np.unique(cache["net"], return_counts=True),
    )
    print(
        save(
            path.with_suffix(".json"),
            dict(
                role="tiny-preflight-only",
                header=TRAIN,
                rows=selected.tolist(),
                source=digest(Path(__file__)),
                references=receipts,
                arrays=digest(path),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--n", type=int, default=48)
    make(**vars(p.parse_args()))
