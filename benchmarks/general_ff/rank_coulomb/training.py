"""Static Coulomb training with per-domain mass, dipole checks and fixed R1 moments."""

from __future__ import annotations

import numpy as np
import torch

from fixed_fit.contract import load, require
from fixed_fit.packing import Batches, power, ranges, tensors
from rank_coulomb import kernel, oracle

N = len(kernel.ARMS)
RANK = np.array([r for r, _, _ in kernel.ORDERS])
MIX = np.array([0.25, 0.25, 0.5])
PENALTY = 1.0e6


def scores(pair, domain, err):
    require(err.shape[0] == len(pair) == len(domain) and np.isfinite(err).all(), "Invalid residual")
    counts = np.bincount(pair)
    out = []
    for d, n in enumerate((225, 512, 320)):
        ids = domain == d
        ix = pair[ids]
        keep = np.unique(ix)
        size = counts[keep]
        require(len(keep) == n and size.sum() == len(ix), "Mixed validation pair")

        def mean(z):
            return np.bincount(ix, z)[keep] / size

        out.append([(mean(abs(e)).mean(), np.sqrt(mean(e * e)).mean()) for e in err[ids].T])
    return np.array(out).transpose(1, 0, 2)


def measure(a, ids, err, moment):
    mu = []
    graphs = np.arange(len(a["count"]))
    for mask, n in ((graphs < 624, 23), (graphs >= 624, 64)):
        pick = mask & (a["anchor"] == 2)
        require(pick.sum() == n, "Incorrect moment partition")
        mu.append(moment[pick].mean(0))
    return scores(a["pair"][ids], a["domain"][ids], err), np.array(mu).T


def baseline(a, ids):
    pos = np.cumsum(a["count"]) - a["count"]
    point = np.add.reduceat(a["fields"][:, 0, None] * a["xyz"], pos, axis=0)
    m = (
        point[:, None, :]
        + a["local"][:, None, :] * np.array([0, 1, 1])[None, :, None]
        - a["mu"][:, None, :]
    )
    err = (a["mono"][ids] - a["y"][ids])[:, None] + np.column_stack(
        (np.zeros(len(ids)), a["delta"][ids])
    )
    return measure(a, ids, err, np.linalg.norm(m, axis=2))


def criterion(errors, dipole, control, original):
    raw, ref = np.array(errors), np.array(control)
    value = raw[:, 0] + 0.5 * raw[:, 1]
    base = ref[:, 0] + 0.5 * ref[:, 1]
    require(
        raw.shape == ref.shape == (3, 2)
        and np.isfinite([raw, ref]).all()
        and (base > 0).all()
        and np.asarray(dipole).shape == np.asarray(original).shape == (2,)
        and np.isfinite([dipole, original]).all(),
        "Invalid development metrics",
    )
    ratios = value / base
    score = float(ratios @ MIX)
    eligible = bool(np.all(np.array(dipole) <= np.array(original) + 0.03))
    require(0 <= score < PENALTY, "Invalid normalized score")
    return dict(
        errors=raw.tolist(),
        moment=list(map(float, dipole)),
        reference=ref.tolist(),
        baseline=list(map(float, original)),
        relative=ratios.tolist(),
        normalized=score,
        eligible=eligible,
        score=score if eligible else PENALTY,
        recommend=bool(eligible and score < 1.0 and max(ratios[:2]) <= 1.1),
    )


def dipole_mass(a):
    out = np.zeros((len(a["count"]), N))
    graphs = np.arange(len(out))
    for j, mask in enumerate((graphs < 624, graphs >= 624)):
        live = (a["anchor"] == 1) & mask
        require(live.sum() == (242, 320)[j], "Anchor leakage")
        out[live] = kernel.MOMENT_WEIGHT[j] / live.sum()
    return out


class Samples(Batches):
    model = kernel

    def __init__(self, root, device):
        meta, a = load(root, device)
        require(
            len(set(meta["records"])) == len(meta["records"]) == 9604
            and meta["units"] == dict(r="angstrom", k="angstrom^-1", mu="D", y="kcal/mol", q="e"),
            "Wrong keys or units",
        )
        self.prepare(a, device)
        require(len(self.fit) == 206492 and len(self.dev) == 23246, "Incomplete domain")
        for rows in (self.fit, self.dev):
            for d in range(3):
                ix = rows[a["domain"][rows] == d]
                mass = np.bincount(a["pair"][ix], a["mass"][ix])
                np.testing.assert_allclose(
                    mass[mass > 0], 1.0 / (mass > 0).sum(), rtol=0, atol=1.0e-13
                )
                require((a["mass"][ix] > 0).all(), "Missing or inactive label")
        self.reference_metric = baseline(a, self.dev)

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
            (ns, ng) == (12179, 1008)
            and (a["r"] > 0).all()
            and a["n"].sum() == len(a["r"])
            and np.bincount(a["anchor"]).tolist() == [359, 562, 87],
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
        base = fields[:, 0:1].copy()
        graph = np.zeros((gcap, 1 + len(kernel.ARMS)))
        graph[:ng, 0] = a["count"]
        graph[ng:, 0] = 1
        owner = np.empty(acap, np.int64)
        owner[:ns] = np.repeat(np.arange(ng), a["count"])
        owner[ns:] = ng + np.arange(acap - ns) % (gcap - ng)
        graph[:ng, 1:] = dipole_mass(a)
        # Target minus the intrinsic dipoles for the arms that carry them.
        mu = np.zeros((gcap, N, 3))
        mu[:ng] = a["mu"][:, None, :] - a["local"][:, None, :] * (RANK > 0)[None, :, None]
        xyz = np.zeros((acap, 3))
        xyz[:ns] = a["xyz"]
        self.fixed = tensors(device, features, fields, owner, graph, base) + (
            self.active,
            *tensors(device, xyz, mu),
        )
        total = np.bincount(owner[:ns], weights=base[:ns, 0])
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
        angles = np.zeros((cap, 4))
        angles[:count] = a["angular"][select]
        frame = np.zeros((rows, 2 + 2 * N))
        f = frame[: len(ids)]
        f[:, 0] = a["y"][ids]
        f[:, 1] = 1.0
        f[:, 6:10] = a["delta"][ids, 0, None]
        f[:, 10:14] = a["delta"][ids, 1, None]
        weights = kernel.PAIR_WEIGHT[a["domain"][ids]]
        f[:, 14:] = weights * (1.0 / len(ids) if steps is None else a["mass"][ids, None] * steps)
        return tensors(self.device, ijg, dist, frame, angles)

    def live(self, p):
        return p[2][:, 1]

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
        a = self.arr
        q, _ = kernel.table(w, self.fixed, True)
        mu = kernel.moment(q, self.fixed).norm(dim=2)[: self.ng].cpu().numpy()
        scores, dip = measure(a, self.dev, output, mu)
        ref, control = self.reference_metric
        return {
            name: criterion(scores[j], dip[j], ref[RANK[j]], control[RANK[j]])
            for j, name in enumerate(kernel.ARMS)
        }

    def accuracy_cases(self):
        a = self.arr
        picks = []
        for d, part in enumerate(kernel.PARTS):
            s = self.fit[a["domain"][self.fit] == d]
            for k in ("y", "atoms"):
                picks.extend(s[[np.argmax(a[k][s]), np.argmin(a[k][s])]])
            picks.extend(self.tiny_ids(part))
        return np.unique(np.r_[picks, self.rng_order[:12]])

    def probes(self, part):
        a = self.arr
        chosen = []
        pairs = set()
        d = kernel.PARTS.index(part)
        for i in self.fit[a["domain"][self.fit] == d]:
            if a["pair"][i] in pairs or a["atoms"][i] < 12:
                continue
            delta = np.r_[0.0, a["delta"][i]]
            err = abs(a["mono"][i] - a["y"][i] + delta)
            if not (err.min() > 0.10 and err.max() < 1.2 and 1.0 < abs(a["y"][i]) < 10.0):
                continue
            p = self.offset[i]
            if not 1.35 < a["r"][p : p + a["n"][i]].min() < 1.95:
                continue
            chosen.append(i)
            pairs.add(a["pair"][i])
            if len(chosen) == 4:
                break
        require(len(chosen) == 4, "Need four training pairs for " + part)
        return np.asarray(chosen)

    def tiny_ids(self, case):
        # Control arms always have zero weight on medium labels. Supply
        # separate organic examples for them so every optimizer is exercised.
        if case == "medium":
            return np.r_[self.probes("organic"), self.probes("medium")]
        return self.probes(case)

    def tiny_batch(self, case, ids, capacity):
        fixed = list(self.fixed)
        graph = fixed[3].clone()
        graph[:, 1:] = 0.0
        batch = self.pack(ids, capacity)
        weights = np.zeros((len(ids), N))
        for j, (_, kind, arm) in enumerate(kernel.ORDERS):
            use_medium = case == "medium" and arm == "joint"
            pick = (self.arr["domain"][ids] == 2) == use_medium
            require(pick.sum() == 4, "Tiny coverage")
            weights[pick, j] = 0.25
            if kind == "qk" and case != "des":
                g = np.arange(self.ng)
                legal = (self.arr["anchor"] == 1) & ((g >= 624) == use_medium)
                choice = np.flatnonzero(legal)[:2]
                require(len(choice) == 2, "Training moments missing")
                graph[choice, 1 + j] = 0.5
        batch[2][: len(ids), 14:] = torch.as_tensor(weights, device=self.device)
        fixed[3] = graph
        return tuple(fixed), batch

    reference = oracle.reference
    independent = oracle.independent
