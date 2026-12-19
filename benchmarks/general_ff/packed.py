"""Resident compact graph arrays with disjoint ghost rows and static batch shapes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from reference import VERSION

# Exact manifests. The complete replay of signed roles is audit-only.
ORIGINAL_CACHE = "e215ef6b75dc044e86fc5414b1020d74410a0c07e9ff637474d8c664f69b70fc"
NATIVE_CACHE = "28aa02a028c5e808815b175d050712ab1303c6a234fe8520581444ec7dfef30c"
REPLAY_CACHE = "98413d907b0c3a1fd6bc96a43d5a55d8fc77d39786a6bd57aac1d5d2d171729d"
ATOM_KEYS = ("node", "equivalent", "formal", "x", "q", "rhs")
EDGE_KEYS = ("pairs", "edge")
MOL_KEYS = ("n", "e", "const", "dipole", "net")
EXTRA = ("z", "mu", "theta", "volume", "shell_count", "pop", "width")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def offsets(lengths):
    return torch.cumsum(lengths, 0) - lengths


def class_sizes(equivalent):
    """Expand MolPy class populations onto rows, even with sparse batch offsets."""
    groups = mp.core.AtomPartition(equivalent.detach().cpu().numpy())
    return torch.as_tensor(groups.counts[groups.indices], device=equivalent.device)


def packed_graph(node, edge, pairs, formal, equivalent):
    """Common graph schema for training and standalone inference."""
    if equivalent.shape != (len(node),):
        raise ValueError("Expected one class label per atom")
    top = mp.Topology(len(node))
    top.add_bonds(pairs.detach().cpu().numpy())
    if top.n_bonds != len(pairs):
        raise ValueError("Duplicate bond in packed graph")
    degree = torch.as_tensor(top.neighbor_counts().astype(np.int64), device=node.device)
    return dict(
        node=node,
        edge=edge,
        pairs=pairs,
        formal=formal,
        equivalent=equivalent,
        degree=degree.clamp_min(1),
        count=class_sizes(equivalent),
    )


def stored_degrees(node):
    """Decode MolPy neighbor counts stored as degree / 4 in the R137 feature table."""
    raw = node[:, 13] * 4
    degree = raw.long()
    if (degree < 0).any() or not torch.equal(raw, degree):
        raise ValueError("Invalid stored neighbor count")
    return degree.clamp_min(1)


def single_graph(g, device="cpu", dtype=torch.float64):
    def tensor(k, dt=dtype):
        return torch.as_tensor(g[k], device=device, dtype=dt)

    return packed_graph(
        tensor("node"),
        tensor("edge").reshape(-1, 6),
        tensor("pairs", torch.long).reshape(-1, 2),
        tensor("formal"),
        tensor("equivalent", torch.long),
    )


def read_cache(path, extra=False):
    path = Path(path)
    fingerprint = sha(path / "manifest.json")
    if fingerprint not in (ORIGINAL_CACHE, NATIVE_CACHE):
        raise ValueError("Unregistered dataset or audit-only replay")
    book = json.loads((path / "manifest.json").read_text())
    expected = (49463, 12707) if fingerprint == NATIVE_CACHE else (55550, 14450)
    sizes = tuple(book["stats"][k]["molecules"] for k in ("train", "held"))
    if book["version"] != VERSION or sizes != expected:
        raise ValueError("Wrong label convention or dataset")
    names = ATOM_KEYS + EDGE_KEYS + MOL_KEYS + ("gram", "holdout", "baseline", "e0", "independent")
    if extra:
        names += EXTRA
    arrays = {k: [] for k in names}
    text = {"uid": [], "group": []}
    for file, digest in book["blocks"].items():
        if sha(path / file) != digest:
            raise ValueError(f"Stale block {file}")
        item = torch.load(path / file, map_location="cpu", weights_only=True)
        if item["version"] != VERSION:
            raise ValueError(file)
        for k in arrays:
            arrays[k].append(item[k])
        for k in text:
            text[k].extend(item[k])
    return book, {k: torch.cat(v) for k, v in arrays.items()}, text


class Dataset:
    """Graph rows are compact. The only dense per-system matrix is the ESP Gram matrix."""

    def __init__(self, path, device="cpu", extra=False, *, use_gram=True):
        self.path = Path(path)
        self.device = torch.device(device)
        book, t, text = read_cache(path, extra)
        self.book = book
        self.text = text
        self.train = np.flatnonzero(~t["holdout"].numpy())
        self.held = np.flatnonzero(t["holdout"].numpy())
        self.sizes = np.stack((t["n"].numpy(), t["e"].numpy()), axis=1)
        self.baseline = t.pop("baseline")
        self.e0 = t.pop("e0")
        self.independent = t.pop("independent")
        t.pop("holdout")
        self.keys = ATOM_KEYS + (EXTRA if extra else ())
        n = t["n"]
        self.sentinel = len(n)
        max_n = int(n.max())
        # Use ragged blocks to keep unused Gram entries out of the on-disk format.
        gram = t.pop("gram")
        self.gram = None
        if use_gram:
            dense = gram.new_zeros(len(n) + 1, max_n, max_n)
            for length in n.unique().tolist():
                rows = torch.where(n == length)[0]
                select = offsets(n * n)[rows, None] + torch.arange(length * length)
                dense[rows, :length, :length] = gram[select].view(-1, length, length)
            self.gram = dense.to(device)
            del dense
        del gram
        owner = torch.repeat_interleave(torch.arange(len(n)), n)
        index = t["equivalent"] + offsets(n)[owner]
        t["count"] = class_sizes(index)
        t["degree"] = stored_degrees(t["node"])
        self.keys += ("count", "degree")
        # One sentinel for padded molecule/atom/bond lookups. No live row references it.
        self.data = {}
        for k, a in t.items():
            fill = 1 if k in ("degree", "count", "width", "shell_count") else 0
            self.data[k] = torch.cat([a, a.new_full((1, *a.shape[1:]), fill)]).to(device)
        self.start = {k: offsets(self.data[k]) for k in ("n", "e")}

    def sample(self, i):
        """One unpadded record without any mixed-batch offsets."""
        if i < 0 or i >= self.sentinel:
            raise IndexError(i)
        a, b = (int(self.start[k][i]) for k in ("n", "e"))
        n, e = self.sizes[i]
        t = self.data
        g = {k: t[k][a : a + n] for k in self.keys}
        g.update({k: t[k][b : b + e] for k in EDGE_KEYS})
        return g

    def indices(self, ids, size):
        if len(ids) > size or len(ids) == 0:
            raise ValueError("Invalid batch length")
        live = np.asarray(ids)
        if live.min() < 0 or live.max() >= self.sentinel:
            raise IndexError("Invalid graph index")
        return torch.tensor(
            np.pad(live, (0, size - len(ids)), constant_values=self.sentinel),
            device=self.device,
        )

    def batch(self, ids, cap):
        """Pack whole graphs. The caller checks capacity on the CPU before transfer."""
        t = self.data
        sentinel = self.sentinel
        keys = {k: t[k].index_select(0, ids) for k in MOL_KEYS}

        def route(k, capacity):
            end = keys[k].cumsum(0)
            start = end - keys[k]
            loc = torch.arange(capacity, device=ids.device)
            at = torch.searchsorted(end, loc, right=True)
            take = at.clamp_max(len(ids) - 1)
            live = at < len(ids)
            local = loc - start[take]
            src = self.start[k][ids[take]] + local
            return live, take, local, torch.where(live, src, self.start[k][sentinel]), start

        mask, owner, local, atoms, base = route("n", cap[0])
        bonds, centres, _, edges, _ = route("e", cap[1])
        g = {k: t[k].index_select(0, atoms) for k in self.keys}
        # Spread ghost edges across isolated sink rows to avoid atomic contention.
        g["edge"] = t["edge"].index_select(0, edges)
        end = keys["n"].sum()
        sink = end + torch.arange(cap[1], device=ids.device) % (cap[0] - end)
        g["pairs"] = torch.where(
            bonds[:, None],
            t["pairs"].index_select(0, edges) + base[centres, None],
            sink[:, None],
        )
        g["equivalent"] = torch.where(
            mask, g["equivalent"] + base[owner], torch.arange(cap[0], device=ids.device)
        )
        g.update(keys, mask=mask, owner=owner)
        if self.gram is not None:
            g.update(
                slot=torch.where(mask, owner * self.gram.size(1) + local, 0),
                gram=self.gram.index_select(0, ids),
            )
        return g

    def plan(self, order, size):
        """Size from actual graph counts, including the last partial batch."""
        ids = np.asarray(order, dtype=np.int64)
        if len(ids) == 0 or ids.min() < 0 or ids.max() >= self.sentinel:
            raise ValueError("Invalid permutation")
        lengths = self.sizes[ids]
        padded = np.pad(ids, (0, (-len(ids)) % size), constant_values=self.sentinel).reshape(
            -1, size
        )
        sizes = np.add.reduceat(lengths, np.arange(0, len(ids), size), axis=0)
        return torch.as_tensor(padded, device=self.device), sizes


def caps(sizes):
    """Choose the minimal power-of-two capacity with an isolated atom sink."""
    return tuple(1 << int(k).bit_length() for k in np.max(np.atleast_2d(sizes), axis=0))
