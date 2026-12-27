"""Held-out test set: dev-distribution blocks from a seed universe nothing else uses.

Reads ``qm/test/dev-{1,5}-s7581216-*.npz`` (128 ordinary + 128 strong dimers a
block, same generator and RHF/6-31G* protocol as the published dev blocks) and
writes ``test/test-{1,5}.npz`` in the layout of the project's ``dev-*.npz``.
No model selection may look at it; it exists to check the dev ranking once.
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

from data import ROOT

HERE = Path(__file__).parent
(HERE / "test").mkdir(exist_ok=True)
for c in (1, 5):
    n = 10 if c == 1 else 12
    files = sorted(glob.glob(str(HERE / "qm" / "test" / f"dev-{c}-s7581216-*.npz")))
    blocks = [np.load(f) for f in files]
    x = np.concatenate([d["x"] for d in blocks])
    pair = np.concatenate([d["pair"] for d in blocks])
    meta = np.concatenate([d["meta"] for d in blocks])
    assert np.isfinite(pair).all() and x.shape[1] == n
    seen = np.concatenate(
        [np.load(ROOT / f"{s}-{c}.npz")["x"] for s in ("train", "dev", "stress")] + [np.load(HERE / "pool" / f"train-{c}.npz")["x"]]
    ).reshape(-1, n * 3)
    seen = {r.tobytes() for r in np.round(seen, 6)}
    leak = sum(r.tobytes() in seen for r in np.round(x.reshape(-1, n * 3), 6))
    assert leak == 0, f"{leak} test frames also appear in training/dev data"
    np.savez(
        HERE / "test" / f"test-{c}.npz",
        z=blocks[0]["z"].astype("i8"), frag=blocks[0]["frag"].astype("i8"),
        x=x, E=pair[:, 0], F=pair[:, 1:].reshape(-1, n, 3), strong=meta[:, 3] >= 0,
    )
    print(f"C{c}: {len(files)} blocks, {len(x)} dimers, strong {np.mean(meta[:, 3] >= 0):.3f}, 0 shared with train/dev/stress/pool")
