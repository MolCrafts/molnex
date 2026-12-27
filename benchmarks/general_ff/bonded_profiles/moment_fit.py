"""Fit a small symmetric graph predictor to coordinate statistics only."""

from __future__ import annotations

import argparse
import copy
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bonded_profiles import bond_moments as bm
from bonded_profiles import fit, models, moment_data, representability, targets
from field_response.common import digest, read, require, save

EPOCHS = 112
BATCH = 2048
SEED = 150


def identity(a):
    require(digest(a.root / "evidence/spec.md") == moment_data.SPEC, "Wrong plan")
    return dict(
        geometry=moment_data.SPEC,
        census=targets.CENSUS,
        arrays={
            k: read(a.spice / "records" / (k + "-target.json"))["arrays"]["x.npy"]
            for k in ("fit", "dev")
        },
        implementation=representability.code(),
        source=digest(__file__),
        features=digest(bm.__file__),
        data=digest(moment_data.__file__),
        contact=digest(a.spice / "models/contact.json"),
        epochs=EPOCHS,
        batch=BATCH,
        seed=SEED,
        torch=str(torch.__version__),
    )


def audit_geometry(g, x):
    rng = np.random.default_rng(SEED)
    r = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    u = bm.measure(g, x)
    v = bm.measure(g, x[::-1] @ r + [0.6, 0.29, -2.57])
    np.testing.assert_allclose(u, v, atol=1e-12, rtol=0)
    flip = copy.deepcopy(g)
    flip.bond.index = flip.bond.index[:, ::-1]
    flip.bond.inputs = flip.bond.inputs[:, ::-1]
    np.testing.assert_allclose(bm.measure(flip, x), u, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(bm.features(g), bm.features(flip))
    # A direct, per-class reduction catches incorrect pooling across symmetric sites.
    i, j = g.bond.index.T
    lengths = np.linalg.norm(x[:, i] - x[:, j], axis=-1)
    check = np.array(
        [
            (lengths[:, g.bond.owner == k].mean(), lengths[:, g.bond.owner == k].var())
            for k in range(g.bond.count)
        ]
    )
    np.testing.assert_allclose(check.T, u, atol=1e-12, rtol=0)


@dataclass
class Set:
    x: torch.Tensor
    y: torch.Tensor
    weight: torch.Tensor
    graphs: int

    def loss(self, pred, idx):
        loss = F.smooth_l1_loss(pred, self.y[idx], reduction="none", beta=0.4)
        return ((loss[:, 0] + 0.2 * loss[:, 1]) * self.weight[idx]).mean()

    def identity(self):
        return dict(graphs=self.graphs, classes=len(self.x))

    @torch.inference_mode()
    def check(self, net):
        pred = torch.cat([net(x) for x in self.x.split(BATCH)])
        rmse = torch.sqrt(((pred - self.y).square() * self.weight[:, None]).mean(0))
        value = self.loss(pred, slice(None))
        require(torch.isfinite(value), "Nonfinite validation loss")
        return dict(
            loss=float(value),
            length_A=float(rmse[0]) * bm.MEAN_SCALE,
            log_sd=float(rmse[1]) * bm.LOG_SCALE,
        )


def collect(a, split, limit=None):
    data = moment_data.Coordinates(a.spice, a.base, split).load()
    rows = data.rows[:limit]
    lj = models.pair_tables(a.spice / "models/contact.json")[0]
    graphs = models.graphs([r["smiles"] for r in rows], a.weights, lj)
    feats, labels, weights = [], [], []
    for j, (_, g) in enumerate(graphs):
        require(np.array_equal(rows[j]["z"], g.z), "Atom map changed")
        x = data[j]
        if limit is not None:
            audit_geometry(g, x)
        feats.append(bm.features(g).astype(np.float32))
        labels.append(bm.targets(g, *bm.measure(g, x)))
        weights.append(np.bincount(g.bond.owner) / len(g.bond.owner))
        if not j % 2000:
            print(split, j, flush=True)

    def stack(items):
        return torch.from_numpy(np.concatenate(items).astype(np.float32, copy=False))

    x, y, w = map(stack, (feats, labels, weights))
    require(
        len(feats) == len(rows)
        and abs(float(w.sum()) - len(rows)) < 0.005
        and all(torch.isfinite(t).all() for t in (x, y, w))
        and torch.all(w > 0),
        "Invalid calibration",
    )
    return Set(x, y, w / w.mean(), len(rows))


def initial(data):
    net = bm.Moments()
    std, mean = torch.std_mean(data.x, dim=0)
    net.center.copy_(mean)
    net.scale.copy_(std.clamp_min(0.025))
    return net


def step(net, opt, data, idx):
    opt.zero_grad(set_to_none=True)
    value = data.loss(net(data.x[idx]), idx)
    value.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
    opt.step()
    return float(value.detach())


def preflight(data):
    torch.manual_seed(SEED)
    net = initial(data).double()
    x = data.x.double()
    with torch.no_grad():
        torch.testing.assert_close(net(x), torch.stack([net(v) for v in x]), atol=1e-12, rtol=0)
    p = net.layers[0].weight
    direction = torch.randn_like(p)
    direction /= direction.norm()

    def objective():
        return data.loss(net(x), slice(None))

    grad = torch.autograd.grad(objective(), p)[0]
    with torch.no_grad():
        before = p.clone()
        eps = 1.0e-5
        p.copy_(before + direction * eps)
        plus = objective().item()
        p.copy_(before - direction * eps)
        minus = objective().item()
        p.copy_(before)
    error = abs((grad * direction).sum().item() - (plus - minus) / (2 * eps))
    require(error < 1.0e-8, "Failed moment gradient")
    net = net.float()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    first = data.check(net)
    step(net, opt, data, slice(None))
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "model.pt"
        token = fit.atomic(path, net.state_dict())
        restored = bm.restore(path, token)
        torch.testing.assert_close(net(data.x), restored(data.x), atol=0, rtol=0)
    for _ in range(100):
        step(net, opt, data, slice(None))
    final = data.check(net)
    require(final["loss"] < 0.25 * first["loss"], "Failed small fit")
    return dict(gradient=error, first=first, final=final, **data.identity())


def train(a):
    torch.set_num_threads(1)
    stamp = identity(a)
    target = a.root / "records"
    path = a.root / "models" / "moments.pt"
    path.parent.mkdir(exist_ok=True)
    require(not (target / "fit.json").exists(), "Already trained")
    pilot = preflight(collect(a, "fit", 12))
    print("verified", pilot, flush=True)
    train = collect(a, "fit")
    dev = collect(a, "dev")
    require((train.graphs, dev.graphs) == (8503, 1184), "Missing graphs")
    torch.manual_seed(SEED)
    net = initial(train)
    best = dev.check(net)
    original = best
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    start = 1
    epoch = 0
    history = []
    temporary = a.scratch / "resume.pt"
    if temporary.exists():
        state = fit.restore(temporary, net, opt, stamp)
        start = state["start"]
        best, epoch, history = state["best"], state["epoch"], state["history"]
        if epoch:
            fit.atomic(path, state["weights"])
    t = time.monotonic()
    for it in range(start, EPOCHS + 1):
        rate = 0.00006 + 0.00194 * 0.5 * (1 + math.cos(math.pi * (it - 1) / (EPOCHS - 1)))
        for group in opt.param_groups:
            group["lr"] = rate
        gen = torch.Generator().manual_seed(SEED + it)
        batch = torch.randperm(len(train.x), generator=gen).split(BATCH)
        values = [step(net, opt, train, idx) for idx in batch]
        score = dev.check(net)
        if score["loss"] < best["loss"]:
            best = score
            epoch = it
            fit.atomic(path, net.state_dict())
        history.append((float(np.mean(values)), score["loss"]))
        if it % 8 == 0 or it == 1:
            weights = torch.load(path, map_location="cpu", weights_only=True) if epoch else {}
            fit.checkpoint(
                temporary,
                net,
                opt,
                stamp,
                start=it + 1,
                best=best,
                epoch=epoch,
                history=history,
                weights=weights,
            )
            print(it, round(time.monotonic() - t, 1), score, epoch, flush=True)
    require(epoch > 0 and best["length_A"] < original["length_A"], "No supported candidate")
    token = digest(path)
    check = dev.check(bm.restore(path, token))
    require(check == best, "Changed predictions")
    print(
        save(
            target / "fit.json",
            dict(
                identity=stamp,
                fit=train.identity(),
                dev=dev.identity(),
                preflight=pilot,
                initial=original,
                selected=epoch,
                best=best,
                weights=token,
                parameters=sum(q.numel() for q in net.parameters()),
            ),
        )
    )
    temporary.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "spice", "base", "weights", "scratch"):
        p.add_argument(name, type=Path)
    train(p.parse_args())
