"""Pool every open, labelled ``train-*`` block of the ordinary-verlet studies.

Reads only ``<source>/data/train-{1,5}-NN.npz`` (never ``dev``/``eval`` pools),
keeps dimer and in-place monomer E/F and dipoles, and drops any frame whose
coordinates coincide with a dev or stress frame. Output: ``pool/train-{1,5}.npz``.
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

from data import ROOT

SRC = ROOT.parents[1] / "ordinary-verlet"
SOURCES = ["campaign158", "physics202", "physics354", "physics335", "physics256", "physics309", "physics240", "contact163", "bridge169"]
HELD = "s7581216"  # seed universe of the held-out test set (qm/test): never trained on
OUT = Path(__file__).parent / "pool"
OUT.mkdir(exist_ok=True)

for c in (1, 5):
    n = 10 if c == 1 else 12
    na = n - 6
    held = np.concatenate([np.load(ROOT / f"{s}-{c}.npz")["x"] for s in ("dev", "stress")]).reshape(-1, n * 3)
    parts = []
    fresh = Path(__file__).parent / "qm" / "data"
    files = [(int(src[-3:]), f) for src in SOURCES for f in sorted(glob.glob(str(SRC / src / "data" / f"train-{c}-*.npz")))]
    files += [(901, f) for f in sorted(glob.glob(str(fresh / f"dev-{c}-*.npz")))]  # dev distribution, new seeds
    files += [(902, f) for f in sorted(glob.glob(str(fresh / f"train-{c}-*.npz")))]  # near-field enriched, new seeds
    assert not any(HELD in f for _, f in files), "held-out test blocks live in qm/test, never in qm/data"
    for code, f in files:
        if True:
            d = np.load(f)
            x, m, pair, a, b = d["x"], d["meta"], d["pair"], d["a"], d["b"]
            assert x.shape[1] == n and np.isfinite(pair).all() and np.isfinite(a).all() and np.isfinite(b).all(), f
            parts.append(
                dict(
                    x=x, E=pair[:, 0], F=pair[:, 1:].reshape(-1, n, 3),
                    EA=a[:, 0], FA=a[:, 1:].reshape(-1, na, 3), EB=b[:, 0], FB=b[:, 1:].reshape(-1, 6, 3),
                    D=d["dip_pair"], DA=d["dip_a"], DB=d["dip_b"],
                    strong=m[:, 3] >= 0, rho=m[:, 4],
                    source=np.full(len(x), code),
                )
            )
            z, frag = d["z"], d["frag"]
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    flat = data["x"].reshape(-1, n * 3)
    # exact-coordinate leak check against held-out frames, then against itself
    key = lambda v: {r.tobytes() for r in np.round(v, 6)}
    heldset = key(held)
    keep = np.array([r.tobytes() not in heldset for r in np.round(flat, 6)])
    _, first = np.unique(np.round(flat, 6), axis=0, return_index=True)
    uniq = np.zeros(len(flat), bool)
    uniq[first] = True
    keep &= uniq
    data = {k: v[keep] for k, v in data.items()}
    net = np.abs(data["F"].sum(1)).max()
    np.savez(OUT / f"train-{c}.npz", z=z.astype("i8"), frag=frag.astype("i8"), **data)
    print(f"C{c}: {len(keep)} read, {int((~keep).sum())} dropped, {keep.sum()} kept; strong {data['strong'].mean():.3f}; "
          f"E [{data['E'].min():.2f},{data['E'].max():.2f}] Frms {np.sqrt((data['F']**2).mean()):.3f} net {net:.1e}; "
          f"by source {dict(zip(*np.unique(data['source'], return_counts=True)))}")
