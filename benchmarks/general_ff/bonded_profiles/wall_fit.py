"""Select continuation parameters only on the existing DES training and development sets."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from bonded_profiles import contact, graph, pair_fit, pairs, vdw
from bonded_profiles import repulsion as wall
from field_response.common import digest, read, require, save
from recorded_sources import sources_for

PLAN = "8279a384784a1f13136c01a220e0039a1cc444929d5963bc3552d35c2a39e5e8"


def systems(root, data, split):
    book = read(root / "records/domain.json", pair_fit.DOMAIN)
    atoms = book["tables"]
    group = "fig" if split == "fig" else "des"
    summary = read(data / (group + ".json"), pairs.PANEL[group])
    path = data / (group + ".npz")
    require(digest(path) == summary["arrays"], "Changed pair input")
    with np.load(path, allow_pickle=False) as arr:
        xyz, target = arr["coords"], arr["total"]
    grouped = {}
    for r in book["groups"][group]:
        if r["split"] == split and r["left"] in atoms and r["right"] in atoms:
            grouped.setdefault(r["pair"], []).append(r)
    for rows in grouped.values():
        for r in rows:
            a, b = atoms[r["left"]], atoms[r["right"]]
            size = len(a["q"]) + len(b["q"])
            lo, m = r["atom"], r["n"]
            x = xyz[lo : lo + m * size].reshape(m, size, 3)
            y = target[r["start"] : r["start"] + m]
            yield r, x, y, a, b


class Set:
    def __init__(self, root, data, split):
        table = read(root / "records/contact.json", graph.LJ_DIGEST)["tables"]
        lj = vdw.decode(table["arithmetic"])
        classes = [[] for _ in range(3)]
        ptr = []
        masks = []
        used = []
        gid = None
        start = 0
        for rec, x, y, a, b in systems(root, data, split):
            n = len(a["q"])
            if rec["pair"] != gid:
                ptr.append(start)
                gid = rec["pair"]
            r = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[:, :n], x[:, n:])
            i, j = np.array(a["types"])[:, None], np.array(b["types"])[None, :]
            sigma = (lj[i, 0] + lj[j, 0]) / 2
            eps = np.sqrt(lj[i, 1] * lj[j, 1])
            u = r / sigma
            kind = wall.HYDROGEN[i] + wall.HYDROGEN[j]
            qq = vdw.COULOMB * np.outer(a["q"], b["q"])
            base = (eps * wall.lj(u)[0] + qq / r).sum((1, 2))
            used.append(np.column_stack([base - y, y, r.min((1, 2))]))
            masks.extend([rec["novel"]] * len(r))
            for k, part in enumerate(classes):
                frame, left, right = np.where((kind == k) & (u < 1.06))
                if len(frame):
                    part.append(
                        np.column_stack(
                            (start + frame, u[frame, left, right], eps[left, right])
                        )
                    )
            start += len(r)
        self.v = np.concatenate(used)
        self.ptr = np.r_[ptr, len(self.v)]
        self.novel = np.array(masks, dtype=bool)
        self.y = self.v[:, 0]
        self.active = []
        for part in classes:
            frame, u, e = np.concatenate(part).T
            self.active.append((frame.astype(int), u, e, wall.lj(u)[0]))
        self.masks = dict(
            all=np.ones(len(self.v), bool),
            contact=self.v[:, 1] <= 5,
            repulsive=self.v[:, 1] > 20,
            novel=self.novel,
            novel_contact=self.novel & (self.v[:, 1] <= 5),
        )
        self.scalars = []
        for k in ("all", "repulsive", "contact"):
            mask = self.masks[k]
            count = np.add.reduceat(mask.astype(int), self.ptr[:-1])
            self.scalars.append((mask, count > 0, count[count > 0]))
        self.baseline = self.metrics(self.y)

    def metrics(self, r):
        values = []
        for mask, idx, n in self.scalars:
            residual = r * mask
            error = np.add.reduceat(abs(residual), self.ptr[:-1])[idx] / n
            mse = np.add.reduceat(residual**2, self.ptr[:-1])[idx] / n
            values.extend([error.mean(), np.sqrt(mse).mean()])
        return np.array(values)

    def energy(self, k, option):
        f, u, e, base = self.active[k]
        active = u < option[0]
        delta = wall.compressed(u[active], option)[0] - base[active]
        return np.bincount(f[active], e[active] * delta, minlength=len(self.y))

    def result(self, settings):
        return self.y + sum(self.energy(k, v) for k, v in enumerate(settings))

    def score(self, settings):
        return self.evaluate(self.result(settings))

    def evaluate(self, v):
        current = self.metrics(v)
        rel = current / self.baseline
        valid = bool(max(rel[-2:]) <= 1.03)
        return dict(valid=valid, score=float(rel[:4].mean()), values=current.tolist())

    def refine(self, seed):
        current = list(seed)
        for _ in range(2):
            last = list(current)
            for k in (0, 1, 2):
                offset = self.y + sum(
                    self.energy(j, v) for j, v in enumerate(current) if j != k
                )
                grid = [self.evaluate(offset + self.energy(k, c)) for c in wall.GRID]
                j = min(
                    range(len(grid)), key=lambda i: (not grid[i]["valid"], grid[i]["score"])
                )
                current[k] = wall.GRID[j]
            if last == current:
                break
        return tuple(current)


def fit(root, data, output):
    require(digest(output / "evidence/spec.md") == PLAN, "Unexpected protocol")
    tests = wall.check()
    print(tests, flush=True)
    fit = Set(root, data, "fit")
    dev = Set(root, data, "dev")
    print("training", fit.baseline, "dev", dev.baseline, flush=True)
    choices = [(v,) * 3 for v in wall.GRID]
    scored = [fit.score(c) for c in choices]
    ranking = sorted(
        range(len(choices)), key=lambda j: (not scored[j]["valid"], scored[j]["score"])
    )
    shortlist = [choices[j] for j in ranking[:12]]
    shortlist.append(fit.refine(shortlist[0]))
    shortlist = list(dict.fromkeys(shortlist))
    candidates = [dict(options=s, train=fit.score(s), dev=dev.score(s)) for s in shortlist]
    valid = [v for v in candidates if v["dev"]["valid"] and v["train"]["valid"]]
    require(valid, "No eligible continuation")
    best = min(valid, key=lambda v: v["dev"]["score"])
    require(best["dev"]["score"] < 1, "No dev gain")
    print("selected", best)
    record = dict(
        plan=PLAN,
        checks=tests,
        program=digest(__file__),
        curve=digest(wall.__file__),
        contact=graph.LJ_DIGEST,
        sources=pair_fit.DOMAIN,
        rules=best["options"],
        candidates=candidates,
        baseline=dict(fit=fit.baseline.tolist(), dev=dev.baseline.tolist()),
    )
    print(save(output / "records/lock.json", record))


def assess(root, data, output):
    lock = output / "records/lock.json"
    cfg = read(lock)
    require(
        cfg["program"] == sources_for(lock)(__file__)
        and cfg["curve"] == digest(wall.__file__)
        and cfg["plan"] == PLAN
        and cfg["contact"] == graph.LJ_DIGEST,
        "Changed protocol",
    )
    report = {}
    for split in ("test", "fig"):
        p = Set(root, data, split)
        ru = cfg["rules"]
        new = p.result(ru)
        table = {}
        for k, m in p.masks.items():
            if not m.any():
                continue
            (before, x), (after, y) = [contact.per_domain(p, q, m) for q in (p.y, new)]
            rng = np.random.default_rng(146)
            diff = y - x
            bootstrap = np.concatenate(
                [diff[rng.integers(len(x), size=(64, len(x)))].mean(1) for _ in range(64)]
            )
            table[k] = dict(
                prior=before,
                continued=after,
                delta=diff.mean(0).tolist(),
                ci=np.quantile(bootstrap, [0.025, 0.975], axis=0).T.tolist(),
            )
        i = np.argmax(abs(new))
        record = dict(
            table=table,
            score=p.score(ru),
            worst=dict(
                distance=float(p.v[i, 2]),
                reference=float(p.v[i, 1]),
                deviation=float(new[i]),
                old=float(p.y[i]),
            ),
        )
        report[split] = record
        print(split, p.baseline, record["score"], record["worst"])
    print(save(output / "records/assessment.json", dict(lock=digest(lock), results=report)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--score", action="store_true")
    a = parser.parse_args()
    (assess if a.score else fit)(a.root, a.data, a.output)
