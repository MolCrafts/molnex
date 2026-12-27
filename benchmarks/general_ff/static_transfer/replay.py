"""Static electrostatic transfer. Baseline and frozen extensions share the same records."""

from __future__ import annotations

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cloud_fit import sites
from cross_domain.freeze import B8M, PROJECTION
from fixed_fit.contract import require
from generalization import history
from medium import shards
from native_tables import inference
from nonbonded.identity import digest, read, save
from rank_coulomb import control, freeze, physics, selection
from rank_transfer import panel, replay, score
from reference import ELEMENTS
from static_cloud import lookup

SPEC = "4740ff25d16f113bd22992d1b2db6c94e449babb205f6eb05ab7ed2469276fd7"
PARENTS = {
    "des": "f444d831bdcfc108ca4db57c442cb7d320dde86f7f10a40ee8ee9fa4a3917e0a",
    "splinter": "3950eec54dbe9130dd816cbe5bd19a195976a75dbc7bfc7a86c64b27d78615bf",
}
BASE = ("cp", "dipole", "quad")
ADDED = tuple(selection.branch(r, group) for r in range(3) for group in ("old", "joint"))
ORIGINAL = (*BASE, "cloud")


def sources(frozen):
    modules = [sites, control, physics, lookup, panel, replay, score, history]
    if frozen:
        modules.extend([freeze, selection])
    return {
        "replay77": digest(Path(__file__)),
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
    }


def data(a):
    require(
        a.name in PARENTS and digest(a.target / "evidence/spec.md") == SPEC,
        "No electrostatic protocol for this panel",
    )
    old = read(a.dest / "records" / (a.name + "-60A.json"), PARENTS[a.name])
    labels = old["evidence"]["shards"]
    a.shards = len(labels)
    d, m, desc, _, live = panel.inputs(a)
    evidence = score.combine(a, d, live, labels)
    require(
        old["source"] == digest(Path(score.__file__))
        and evidence == old["evidence"]
        and old["spec"] == panel.SPEC
        and old["panel"] == a.name,
        "Unverified reference",
    )
    require(
        all(np.array_equal(np.isfinite(d[k]), live) for k in ORIGINAL), "Missing R1 or 31B values"
    )
    a.shards = 1
    a.index = 0
    return old, d, m, desc, live


SINGLE = {"[F-:1]": 9, "[Cl-:1]": 17, "[Br-:1]": 35}


@torch.inference_mode()
def isolated(smiles, base, loaded, rank, effective):
    """Three DES single ions are outside the public template API. Keep the historic diagnostic."""
    atom = SINGLE[smiles]
    view, w, transform = loaded[:3]
    info, _, _, r, h = inference.evaluate_graph(smiles, view((atom,)))
    require(info["net"] == -1 and info["z"] == [atom] and not info["bonds"], "Unexpected ion")
    table = inference.describe(smiles, info, None, r, h)[0]
    corrected = sites.parameters(table, h, transform, w, effective)
    require(
        corrected["q"] == [-1.0] and r["physical"]["coefficients"].shape == (1, (0, 2, 5)[rank]),
        "Ionic net or rank",
    )
    if rank:
        require(base["recipe"][0][0] == 0, "No multipole axis for a single site")
        corrected.update(
            recipe=base["recipe"], coeff=r["physical"]["coefficients"].numpy().tolist()
        )
    return corrected


class Reader:
    def __init__(self, a):
        self.audit = {}
        self.queue = {}
        self.frozen = bool(a.release)
        require(self.frozen == bool(a.run), "Sealed weights and original trial are both required")
        elements = panel.ELEMENTS[:-1] if a.name == "splinter" else panel.ELEMENTS
        self.net, _ = shards.load(a.weights / "b8m", ELEMENTS, "joint", expected_hash=B8M)
        self.cloud = lookup.load(a.weights, lookup.plan(a.weights, elements))
        require(
            PROJECTION == digest(a.weights / "31B/projection.npz") == selection.PROJECTION,
            "Projection mismatch",
        )
        self.train = {}
        if self.frozen:
            require(
                selection.SIGNED == a.release and len(a.release) == 64, "Unpublished rank tables"
            )
            for k in ADDED:
                rank = int(k[1])
                info = selection.plan(a.weights, elements, rank, k.split("_", 1)[1])
                loaded = selection.load(a.weights, info)
                direct = freeze.recover(a.run, k, a.release)
                np.testing.assert_array_equal(loaded[1], direct)
                self.train[k] = (rank, loaded, direct)
        self.ranks = {k: int(k[1]) for k in self.train}

    def get(self, site):
        s = site["smiles"]
        if s not in self.queue:
            base, (h, f) = physics.encode(s, self.net, self.cloud[2])
            models = {}
            for rank, name in enumerate(BASE):
                models[name] = control.trim(base, rank)
            models["cloud"] = (
                isolated(s, base, self.cloud, 0, True)
                if s in SINGLE
                else lookup.predict(s, self.cloud)[0]
            )
            for k in ("cloud", *self.train):
                if k == "cloud":
                    w = self.cloud[1]
                    rank = 0
                else:
                    rank, loaded, w = self.train[k]
                    models[k] = (
                        isolated(s, base, loaded, rank, False)
                        if s in SINGLE
                        else selection.predict(s, loaded)
                    )
                q, g = sites.correct(h, f, w, k == "cloud")
                direct = control.trim(base, rank, q, g)
                for field in ("core", "grid", "q", *(("recipe", "coeff") if rank else ())):
                    replay.verify(self.audit, "sliced", direct[field], models[k][field], 1e-10)
                require(
                    abs(sum(q) - base["net"]) < 1e-10 and np.all(q < f[:, 3]),
                    "Charge or population",
                )
            self.queue[s] = base, models
        base, models = self.queue[s]
        require(site["z"] == base["z"] and site["net"] == base["net"], "Mapped atoms")
        for key in ("q", "effective", "core", "grid"):
            replay.verify(self.audit, "R1", site[key], base[key], 1e-10)
        return base, models


def energy(a, b, u, v, dist, field, delta, rank):
    pred = history.electrostatic(u, v, dist)
    if rank:
        n, m = len(a["z"]), len(b["z"])
        l = np.subtract(u["q"], a["q"])
        r = np.subtract(v["q"], b["q"])
        coefficient = field[:, :, 2 * (rank - 1) : 2 * rank].reshape(len(field), n, m, 2)
        pred += (
            delta[:, rank - 1]
            + coefficient[:, :, :, 0].sum(2) @ l
            + coefficient[:, :, :, 1].sum(1) @ r
        )
    return pred


def compute(model, pair, x, d, pos, verify):
    (a, left), (b, right) = [model.get(t) for t in pair]
    x = np.asarray(x, dtype=np.float64)
    r, field, delta = physics.tensors(a, b, x)
    distance = r.reshape(len(x), len(a["z"]), len(b["z"]))
    audit = model.audit
    replay.verify(audit, "nearest", r.min(1), d["nearest"][pos], 1e-10)
    out = {
        "cp": history.electrostatic(a, b, distance),
        "cloud": history.electrostatic(left["cloud"], right["cloud"], distance),
    }
    out["dipole"] = out["cp"] + delta[:, 0]
    out["quad"] = out["cp"] + delta[:, 1]
    for k, y in out.items():
        replay.verify(audit, k, y, d[k][pos], 1e-7)
    for k, rank in model.ranks.items():
        out[k] = energy(a, b, left[k], right[k], distance, field, delta, rank)
    if verify:
        audit["perturbed"] = max(audit.get("perturbed", 0.0), physics.verify(a, b, x, field, delta))
        for k, y in out.items():
            direct = control.energy(left[k], right[k], x[:1])
            replay.verify(audit, "direct", y[:1], direct, 1e-7)
        audit["checked"] = audit.get("checked", 0) + 1
    return out


def run(a):
    torch.set_num_threads(1)
    started = perf_counter()
    prior, d, masks, desc, live = data(a)
    model = Reader(a)
    print("ready", a.name, round(perf_counter() - started, 2), flush=True)
    predictions = {k: np.full(len(live), np.nan) for k in (*ORIGINAL, *model.train)}
    seen = np.zeros_like(live, dtype=np.int32)
    single = np.zeros_like(live, dtype=bool)
    checkpoints = 0
    count = panel.SIZES[a.name][-1]
    for j, pos, pair, xyz in panel.chunks(a, d, desc, live):
        require(
            j == checkpoints and pos.ndim == 1 and pos.size > 0 and np.all(seen[pos] == 0),
            "Changed order",
        )
        seen[pos] += 1
        if any(t["smiles"] in SINGLE for t in pair):
            single[pos] = True
        for start in range(0, len(pos), 256):
            ids = pos[start : start + 256]
            out = compute(model, pair, xyz[start : start + 256], d, ids, start == 0)
            for k, values in out.items():
                predictions[k][ids] = values
        checkpoints += 1
        if checkpoints % 512 == 0:
            print(checkpoints, count, round(perf_counter() - started, 2), flush=True)
        if a.limit and checkpoints == a.limit:
            break
    graphs = sorted(hashlib.sha256(s.encode()).hexdigest() for s in model.queue)
    if a.limit:
        print("pilot", checkpoints, int(seen.sum()), len(graphs), model.audit)
        return
    require(
        single.sum() == (356 if a.name == "des" else 0)
        and not (masks["primary"] & single).any()
        and not (masks["common"] & single).any(),
        "Single-ion support",
    )
    model.audit["isolated_frames"] = int(single.sum())
    original = set()
    for j, s in enumerate(prior["evidence"]["shards"]):
        path = a.dest / "shards" / f"{a.name}-{len(prior['evidence']['shards'])}-{j}.json"
        original.update(read(path, s)["graphs"])
    require(
        len(graphs) == panel.GRAPHS[a.name]
        and graphs == sorted(original)
        and checkpoints == count == model.audit["checked"]
        and np.array_equal(seen, live)
        and all(np.array_equal(live, np.isfinite(y)) for y in predictions.values()),
        "Incomplete transfer",
    )
    suffix = "72A" if model.frozen else "proof"
    path = a.target / "records" / (a.name + "-" + suffix + ".npz")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    np.savez(path, **predictions)
    report = dict(
        name=a.name,
        protocol=SPEC,
        parent=PARENTS[a.name],
        release=a.release,
        sources=sources(model.frozen),
        rows=int(seen.sum()),
        graphs=len(graphs),
        arrays=digest(path),
        checks=model.audit,
    )
    print(report["checks"], round(perf_counter() - started, 2))
    print(save(path.with_suffix(".json"), report))


def parser():
    p = panel.parser()
    p.add_argument("target", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--release")
    return p


if __name__ == "__main__":
    q = parser()
    q.add_argument("--limit", type=int, default=0)
    run(q.parse_args())
