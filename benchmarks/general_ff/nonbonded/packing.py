"""Signed contact-budget packs, built once. No Python molecule loop in an optimizer step."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from nonbonded.identity import digest, read
from nonbonded.kernel import SEED

MANIFEST = "560fb1cc679cd9e669a140a30570149be61462476972750d06562897b9720933"
PROTOCOL = "82164c01feb835bcbcae8200996717122d15223aba0aa7a78bb5d47b74178e7d"


def power(n):
    return 1 << max(0, (int(n) - 1).bit_length())


def hashids(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def partition(ids, counts, cap):
    n = counts[ids]
    if len(ids) < 1 or np.min(n) < 1 or np.max(n) >= cap:
        raise ValueError("Capacity cannot hold the largest real frame")
    c = np.cumsum(n, dtype=np.int64)
    nb = max(1, math.ceil(c[-1] / (cap - n.max())))
    cuts = np.searchsorted(c, np.arange(1, nb) * c[-1] / nb) + 1
    return list(np.split(ids, cuts))


class Samples:
    def __init__(self, root, device):
        root = Path(root)
        self.device = device
        if digest(root / "evidence/training.md") != PROTOCOL:
            raise ValueError("Protocol changed")
        h = read(root / "cache/fitting.json", MANIFEST)
        path = root / "cache/fitting.npz"
        if digest(path) != h["arrays"]:
            raise ValueError("Cache changed")
        self.meta = h
        with np.load(path, allow_pickle=False) as f:
            s = {k: f[k] for k in f.files}
        self.arr = s
        if not all(np.isfinite(v).all() for v in s.values()):
            raise ValueError("Nonfinite")
        self.starts = np.cumsum(s["n"], dtype=np.int64) - s["n"]
        self.ns = len(s["features"])
        self.sitecap = power(self.ns + 1)
        f = np.zeros((self.sitecap, 64), float)
        a = np.ones((self.sitecap, 4), float)
        f[: self.ns] = s["features"]
        a[: self.ns] = s["prior"]
        self.fixed = tuple(torch.from_numpy(t).to(device) for t in (f, a, s["limits"]))
        if not ((s["r"] > 0).all() and (s["n"] >= s["atoms"]).all() and (a > 0).all()):
            raise ValueError("Geometry, contact or atom capacity")
        if any(np.min(s[k]) < 0 or np.max(s[k]) >= self.ns for k in ("l", "u")):
            raise ValueError("Site index")
        if self.starts[-1] + s["n"][-1] != len(s["r"]):
            raise ValueError("Missing contacts")
        pair = s["pair"]
        self.fit = np.flatnonzero(~s["dev"])
        self.dev = np.flatnonzero(s["dev"])
        if np.intersect1d(pair[self.fit], pair[self.dev]).size or len(set(h["records"])) != len(
            h["records"]
        ):
            raise ValueError("Split contamination")
        for k, ids in (("fit", self.fit), ("dev", self.dev)):
            ref = h["stats"][k]
            if (len(ids), len(np.unique(pair[ids])), int(s["n"][ids].sum())) != (
                ref["frames"],
                ref["pairs"],
                ref["contacts"],
            ):
                raise ValueError("Sample count")
        self.rng_order = np.random.default_rng(SEED).permutation(self.fit)

    def plan(self, cap, buckets=True):
        s = self.arr
        routes = {"fit": self.rng_order, "dev": self.dev}
        if buckets:
            sizes = s["atoms"][self.rng_order]
            for k, ok in (
                ("small", sizes <= 12),
                ("mid", (sizes > 12) & (sizes <= 20)),
                ("large", sizes > 20),
            ):
                routes[k] = self.rng_order[ok]
        plans = {k: partition(ids, s["n"], cap) for k, ids in routes.items()}
        for name, seq in plans.items():
            if not np.array_equal(np.concatenate(seq), routes[name]):
                raise ValueError("Packing dropped a sample")
            if max(s["n"][batch].sum() for batch in seq) > cap:
                raise ValueError("Contact capacity exceeded")
        maxframes = power(1 + max(len(block) for seq in plans.values() for block in seq))
        return plans, (cap, maxframes)

    def pack(self, ids, capacity, *, masses=None):
        cap, frames = capacity
        s = self.arr
        n = s["n"][ids]
        count = int(n.sum())
        if count > cap or len(ids) >= frames:
            raise ValueError("Overflow")
        owner = np.repeat(np.arange(len(n), dtype=np.int64), n)
        local = np.cumsum(n, dtype=np.int64) - n
        select = np.arange(count) + (self.starts[ids] - local)[owner]
        index = np.empty((3, cap), dtype=np.int64)
        index[0, :count] = s["l"][select]
        index[1, :count] = s["u"][select]
        index[2, :count] = owner
        # Spread masked padding over dead rows to avoid a GPU atomic hotspot.
        pad = np.arange(cap - count, dtype=np.int64)
        index[:2, count:] = self.ns + pad % (self.sitecap - self.ns)
        index[2, count:] = len(ids) + pad % (frames - len(ids))
        dist = np.full(cap, 8.0, dtype=float)
        dist[:count] = s["r"][select]
        frame = np.zeros((frames, 6), dtype=float)
        weights = np.full(len(ids), 1.0 / len(ids)) if masses is None else masses[ids]
        frame[: len(ids)] = np.stack(
            (
                s["y"][ids] - s["cp"][ids],
                s["pol"][ids],
                s["dispersion"][ids],
                s["sapt"][ids],
                weights,
                np.ones(len(ids)),
            ),
            1,
        )
        return tuple(torch.from_numpy(a).to(self.device) for a in (index, dist, frame))

    def batchset(self, plans, capacity, mode):
        seq = plans[mode]
        ids = np.concatenate(seq)
        group = self.arr["pair"]
        n = np.bincount(group[ids], minlength=len(self.meta["records"]))
        mass = np.zeros(len(group), float)
        mass[ids] = len(seq) / (np.count_nonzero(n) * n[group[ids]])
        total = np.bincount(group[ids], weights=mass[ids], minlength=len(n))
        np.testing.assert_allclose(total[n > 0], len(seq) / np.count_nonzero(n), rtol=0, atol=1e-10)
        if np.any(total[n == 0]):
            raise ValueError("Nonzero weight outside the split")
        if abs(float(mass[ids].sum()) - len(seq)) > 1e-8:
            raise ValueError("Pair mass")
        return [self.pack(batch, capacity, masses=mass) for batch in seq]

    def describe(self, plans, cap):
        n = self.arr["n"]
        result = {
            "contact_capacity": cap[0],
            "frame_capacity": cap[1],
            "site_capacity": self.sitecap,
            "sites": self.ns,
        }
        for name, seq in plans.items():
            ids = np.concatenate(seq)
            result[name] = dict(
                frames=len(ids),
                batches=len(seq),
                id_hash=hashids(ids),
                contacts=int(n[ids].sum()),
                fill=float(n[ids].sum() / (len(seq) * cap[0])),
                min_atoms=int(self.arr["atoms"][ids].min()),
                max_atoms=int(self.arr["atoms"][ids].max()),
                max_live_frames=max(map(len, seq)),
            )
        return result
