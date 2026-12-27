"""Build all packed batches once and hash the ordered live indices for each capacity."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from fixed_fit.contract import SEED, require


def power(n):
    return 1 << max(0, (int(n) - 1).bit_length())


def partition(ids, counts, cap):
    n = counts[ids]
    require(
        len(ids) > 0 and n.min() >= 1 and n.max() < cap, "Capacity smaller than largest live row"
    )
    c = np.cumsum(n, dtype=np.int64)
    nb = max(1, math.ceil(c[-1] / (cap - n.max())))
    cuts = np.searchsorted(c, np.arange(1, nb) * c[-1] / nb) + 1
    batches = np.split(ids, cuts)
    require(
        all(len(row) and counts[row].sum() <= cap for row in batches)
        and np.array_equal(np.concatenate(batches), ids),
        "Bad capacity plan",
    )
    return batches


def ranges(counts, ids):
    starts = np.cumsum(counts, dtype=np.int64) - counts
    lengths = counts[ids]
    owner = np.repeat(np.arange(len(ids), dtype=np.int64), lengths)
    local = np.cumsum(lengths, dtype=np.int64) - lengths
    return owner, np.arange(len(owner)) + (starts[ids] - local)[owner]


def tensors(device, *arrays):
    return tuple(torch.from_numpy(np.ascontiguousarray(x)).to(device) for x in arrays)


class Batches:
    def splits(self, fit, dev, groups, counts, atoms, thresholds):
        self.fit = fit
        self.dev = dev
        self.counts = counts
        self.rng_order = np.random.default_rng(SEED).permutation(fit)
        s = atoms[self.rng_order]
        low, high = thresholds
        require(
            not len(np.intersect1d(groups[fit], groups[dev]))
            and len(fit) == len(np.unique(fit))
            and len(dev) == len(np.unique(dev)),
            "Group leakage",
        )
        self.routes = dict(
            fit=self.rng_order,
            dev=self.dev,
            small=self.rng_order[s <= low],
            mid=self.rng_order[(s > low) & (s <= high)],
            large=self.rng_order[s > high],
        )
        require(all(len(a) > 0 for a in self.routes.values()), "Empty bucket")

    def sizes(self, cap, batches):
        return cap, power(max(len(ids) for ids in batches) + 1)

    def plan(self, cap):
        plans = {k: partition(ids, self.counts, cap) for k, ids in self.routes.items()}
        capacity = self.sizes(cap, [ids for batches in plans.values() for ids in batches])
        return plans, capacity

    def layout(self, plans, capacity):
        profile = dict(caps=list(capacity))
        for name, blocks in plans.items():
            ids = np.concatenate(blocks)
            sizes = np.array([len(x) for x in blocks], dtype="<i8")
            rows = int(self.counts[ids].sum())
            profile[name] = dict(
                batches=len(blocks),
                units=rows,
                samples=len(ids),
                min_rows=int(sizes.min()),
                max_rows=int(sizes.max()),
                fill=rows / (len(blocks) * capacity[0]),
                order=hashlib.sha256(sizes.tobytes() + ids.astype("<i8").tobytes()).hexdigest(),
            )
        return profile

    def batchset(self, plans, capacity, name):
        batches = plans[name]
        return [self.pack(ids, capacity, steps=len(batches)) for ids in batches]

    def valid_output(self, seq, fn, w):
        y = torch.cat([fn(w, self.fixed, b) for b in seq], 0)
        out = y.cpu().numpy()
        batch_rows = np.concatenate([self.live(b).cpu().numpy() for b in seq]) > 0
        require(
            batch_rows.sum() == len(self.dev)
            and np.isfinite(out).all()
            and (out[~batch_rows] == 0).all(),
            "Incomplete or non-finite validation",
        )
        return out[batch_rows]
