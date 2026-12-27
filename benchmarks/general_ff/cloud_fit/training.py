"""Fixed-size contacts, one table per graph and two equal-mass electrostatic domains."""

from __future__ import annotations

import numpy as np
import torch

from cloud_fit import kernel, oracle
from fixed_fit.contract import load, require
from fixed_fit.packing import Batches, power, ranges, tensors


def metric(groups, raw, organic):
    n = np.bincount(groups)
    present = n > 0
    new = np.bincount(groups, organic.astype(float))
    require(
        np.count_nonzero(present) == 737
        and np.count_nonzero(new) == 512
        and np.all((new == 0) | (new == n)),
        "Validation pair collision",
    )
    part = new[present] > 0
    out = {}
    for k, name in enumerate(kernel.ARMS):
        e = raw[:, k]
        mae = np.bincount(groups, np.abs(e))[present] / n[present]
        rms = np.sqrt(np.bincount(groups, e**2)[present] / n[present])

        def mean(v):
            return float(0.5 * (v[~part].mean() + v[part].mean()))

        out[name] = dict(
            mae=mean(mae),
            rmse=mean(rms),
            score=mean(mae) + 0.5 * mean(rms),
            des=[float(mae[~part].mean()), float(rms[~part].mean())],
            organic=[float(mae[part].mean()), float(rms[part].mean())],
            pooled_mae=float(np.abs(e).mean()),
            p95=float(np.percentile(abs(e), 95)),
            maximum=float(np.abs(e).max()),
        )
    return out


class Samples(Batches):
    model = kernel

    def __init__(self, root, device):
        meta, a = load(root, device)
        require(
            len(set(meta["records"])) == len(meta["records"]) == 6852
            and meta["units"] == dict(r="angstrom", k="angstrom^-1", mu="D", y="kcal/mol", q="e"),
            "Wrong keys or units",
        )
        self.prepare(a, device)
        require(len(self.fit) == 199196 and len(self.dev) == 22286, "Incomplete domain")
        for rows in (self.fit, self.dev):
            for flag in (False, True):
                ix = rows[a["domain"][rows] == flag]
                mass = np.bincount(a["pair"][ix], a["mass"][ix])
                np.testing.assert_allclose(
                    mass[mass > 0], 0.5 / (mass > 0).sum(), rtol=0, atol=1.0e-13
                )
                require((a["mass"][ix] > 0).all(), "Missing sample")

    def prepare(self, a, device):
        self.arr = a
        self.device = device
        ok = a["valid"]
        self.splits(
            np.flatnonzero(ok & ~a["dev"]),
            np.flatnonzero(ok & a["dev"]),
            a["pair"],
            a["n"],
            a["atoms"],
            (12, 20),
        )
        self.ns = ns = int(a["count"].sum())
        self.ng = ng = len(a["count"])
        self.sitecap = acap = power(ns + 1)
        gcap = power(ng + 1)
        require(
            (ns, ng) == (6654, 624)
            and (a["r"] > 0).all()
            and a["n"].sum() == len(a["r"])
            and np.bincount(a["anchor"]).tolist() == [359, 242, 23],
            "Stale geometry",
        )
        require(
            all(
                0 <= a[k].min() and a[k].max() < ns and len(a[k]) == len(a["r"]) for k in ("l", "u")
            ),
            "Contact indices",
        )
        features = np.zeros((acap, 256))
        features[:ns] = a["features"]
        fields = np.tile([0.0, 0.0, 4.0, 1.0], (acap, 1))
        fields[:ns] = a["fields"]
        self.channels = torch.tensor(kernel.ACTIVE, device=device, dtype=torch.bool)
        self.active = self.channels.to(torch.float64).unsqueeze(0)
        base = fields[:, np.repeat([0, 1], 4)]
        graph = np.zeros((gcap, 1 + len(kernel.ARMS)))
        graph[:ng, 0] = a["count"]
        graph[ng:, 0] = 1
        owner = np.empty(acap, np.int64)
        owner[:ns] = np.repeat(np.arange(ng), a["count"])
        owner[ns:] = ng + np.arange(acap - ns) % (gcap - ng)
        graph[:ng, 1:] = (a["anchor"][:, None] == 1) * np.array([0.0, 0.0, 0.0, 1.0 / 242] * 2)
        mu = np.zeros((gcap, 3))
        mu[:ng] = a["mu"]
        xyz = np.zeros((acap, 3))
        xyz[:ns] = a["xyz"]
        self.fixed = tensors(device, features, fields, owner, graph, base) + (
            self.active,
            *tensors(device, xyz, mu),
        )
        for arm in (0, 4):
            total = np.bincount(owner[:ns], weights=base[:ns, arm])
            np.testing.assert_allclose(total, a["net"], rtol=0, atol=1.0e-10)
        self.offset = np.cumsum(a["n"], dtype=np.int64) - a["n"]

    def pack(self, ids, capacity, steps=None):
        cap, rows = capacity
        a = self.arr
        n = a["n"][ids]
        count = int(n.sum())
        require(
            len(ids) < rows and count <= cap and a["valid"][ids].all(),
            "Pack overflow or missing label",
        )
        g, select = ranges(a["n"], ids)
        ijg = np.empty((3, cap), np.int64)
        ijg[0, :count] = a["l"][select]
        ijg[1, :count] = a["u"][select]
        ijg[2, :count] = g
        pad = np.arange(cap - count, dtype=np.int64)
        ijg[:2, count:] = self.ns + pad % (self.sitecap - self.ns)
        ijg[2, count:] = len(ids) + pad % (rows - len(ids))
        dist = np.full(cap, 8.0)
        dist[:count] = a["r"][select]
        frame = np.zeros((rows, 3))
        frame[: len(ids), 0] = a["y"][ids]
        frame[: len(ids), 1] = 1.0 / len(ids) if steps is None else a["mass"][ids] * steps
        frame[: len(ids), 2] = 1.0
        return tensors(self.device, ijg, dist, frame)

    def live(self, p):
        return p[2][:, 2]

    def invariants(self, state):
        require(
            all(torch.equal(t, t * self.active) for t in state), "Inactive coefficients changed"
        )
        q, k = kernel.table(state[0], self.fixed, True)
        total = q.new_zeros((self.fixed[3].size(0), q.size(1))).index_add(0, self.fixed[2], q)
        net = torch.as_tensor(self.arr["net"], device=q.device)
        residual = float((total[: self.ng] - net[:, None]).abs().max())
        mu = kernel.moment(q, self.fixed)
        valence = self.fixed[1][:, 3, None] - q
        require(
            residual < 1.0e-9
            and float(valence.min()) > 0
            and float(k.min()) > 0
            and torch.isfinite(mu).all(),
            "Invalid table",
        )
        return dict(
            drift=residual,
            min_valence=float(valence[: self.ns].min()),
            q_limits=[float(q.min()), float(q.max())],
            k_limits=[float(k.min()), float(k.max())],
        )

    def validation(self, output, w):
        ids = self.dev
        tab = metric(self.arr["pair"][ids], output, self.arr["domain"][ids])
        q, _ = kernel.table(w, self.fixed, True)
        err = kernel.moment(q, self.fixed).norm(dim=2)[: self.ng].cpu().numpy()
        for j, k in enumerate(kernel.ARMS):
            tab[k]["mu_dev"] = float(err[self.arr["anchor"] == 2, j].mean())
        return tab

    def accuracy_cases(self):
        a = self.arr
        ids = self.fit
        picks = []
        for name in ("des", "organic"):
            s = ids[a["domain"][ids] == (name == "organic")]
            picks.extend(
                s[
                    [
                        np.argmax(a["y"][s]),
                        np.argmin(a["y"][s]),
                        np.argmax(a["atoms"][s]),
                        np.argmin(a["atoms"][s]),
                    ]
                ]
            )
            picks.extend(self.tiny_ids(name))
        return np.unique(np.r_[picks, self.rng_order[:12]])

    def tiny_ids(self, case):
        a = self.arr
        chosen = []
        pairs = set()
        for i in self.fit:
            if a["domain"][i] != (case == "organic") or a["pair"][i] in pairs or a["atoms"][i] < 12:
                continue
            diff = abs(a["y"][i] - a["cp"][i])
            if not (0.1 < diff < 1.0 and 1.0 < abs(a["y"][i]) < 8.0):
                continue
            pos = self.offset[i]
            if not 1.35 < a["r"][pos : pos + a["n"][i]].min() < 1.95:
                continue
            chosen.append(i)
            pairs.add(a["pair"][i])
            if len(chosen) == 4:
                break
        require(len(chosen) == 4, "Need four pairs")
        return np.array(chosen)

    def tiny_batch(self, case, ids, capacity):
        fixed = list(self.fixed)
        graph = fixed[3].clone()
        graph[:, 1:] = 0.0
        if case == "dipole":
            for g in (360, 363):
                require(self.arr["anchor"][g] == 1, "Dipole leakage")
                graph[g, 4] = graph[g, 8] = 0.5
        fixed[3] = graph
        return tuple(fixed), self.pack(ids, capacity)

    reference = oracle.reference
    independent = oracle.independent
