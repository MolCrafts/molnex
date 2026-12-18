"""Deterministic pack order and checkpoint protocol for bounded or signed readout fits."""

from __future__ import annotations

import math
import os
import time

import numpy as np
import torch

from fixed_fit.contract import SEED, digest, manifest, read, require, save, signature
from fixed_fit.solver import compiled, initial, schedule


def packed_order(size, steps):
    rng = np.random.default_rng(SEED + 1)
    return np.concatenate([rng.permutation(size) for _ in range(math.ceil(steps / size))])[
        :steps
    ].tolist()


def checkpoint(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".new")
    torch.save(payload, tmp)
    h = digest(tmp)
    os.replace(tmp, path)
    return h


def restore(path, stamp, key, env, model, device="cuda"):
    require(digest(path) == stamp, "Checkpoint mismatch")
    payload = torch.load(path, weights_only=True, map_location=device)
    require(
        payload["key"] == key
        and payload["machine"] == env
        and len(payload["state"]) == 3
        and 0 <= payload["step"] <= model.TOTAL,
        "Wrong checkpoint protocol",
    )
    require(
        all(
            t.shape == model.SHAPE and t.dtype == torch.float64 and torch.isfinite(t).all()
            for t in payload["state"]
        ),
        "Invalid Adam tensors",
    )
    return payload


def progress(path, run, history, selected):
    n = run["step"]
    target = path / f"state-{n}.pt"
    h = checkpoint(target, dict(run, history=history, selected=selected))
    save(path / "latest.json", dict(file=target.name, digest=h, step=n))


def inspect(model, state, history, data):
    arr = torch.stack(history).detach().cpu().numpy()
    require(
        arr.shape == (len(history), len(model.TASKS) + 3, len(model.ARMS))
        and np.isfinite(arr).all()
        and min(arr[:, -2:].ravel()) > 0,
        "Invalid loss or gradient",
    )
    require(all(torch.isfinite(t).all() for t in state), "Nonfinite Adam state")
    physical = data.invariants(state)
    return dict(
        updates=len(history),
        loss=arr[:, 0].mean(0).tolist(),
        terms={name: arr[:, k + 1].mean(0).tolist() for k, name in enumerate(model.TASKS)},
        max_grad=arr[:, -2].max(0).tolist(),
        mean_grad=arr[:, -2].mean(0).tolist(),
        clip=(arr[:, -1] < 1).mean(0).tolist(),
        physical=physical,
        max_update=float(state[0].abs().max()),
    )


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class Runner:
    def __init__(self, root, env, cap, data, ops=None):
        began = sync()
        self.env = env
        self.model = model = data.model
        self.data = data
        self.fn, self.evaluate = compiled(model) if ops is None else ops
        plans, limits = data.plan(cap)
        self.layout = data.layout(plans, limits)
        self.fit = data.batchset(plans, limits, "fit")
        self.dev = data.batchset(plans, limits, "dev")
        self.count = [int(data.counts[ix].sum()) for ix in plans["fit"]]
        self.cfg = dict(
            task=manifest(root, model), environment=env, capacity=cap, layout=self.layout
        )
        self.key = signature(self.cfg)
        self.lrs = schedule(model, model.TOTAL, "cuda")
        self.order = packed_order(len(self.fit), model.TOTAL)
        self.load_seconds = sync() - began

    def beginning(self):
        return dict(step=0, state=initial(self.model, "cuda"), key=self.key, machine=self.env)

    def scores(self, w):
        y = self.data.valid_output(self.dev, self.evaluate, w)
        scores = self.data.validation(y, w)
        require(
            set(scores) == set(self.model.ARMS)
            and all(math.isfinite(v["score"]) for v in scores.values()),
            "Invalid evaluation",
        )
        return scores

    def train(self, run, stop):
        n = run["step"]
        require(0 <= n < stop <= self.model.TOTAL, "Invalid step range")
        state = run["state"]
        history = []
        count = 0
        began = sync()
        for i in range(n, stop):
            j = self.order[i]
            state, out = self.fn(state, self.data.fixed, self.fit[j], self.lrs[i])
            history.append(out)
            count += self.count[j]
        elapsed = sync() - began
        report = inspect(self.model, state, history, self.data)
        scores = self.scores(state[0])
        report.update(
            step=stop,
            validation=scores,
            seconds=elapsed,
            units_s=count / elapsed,
            lr=float(self.lrs[stop - 1, 0]),
        )
        print(
            stop,
            round(elapsed, 3),
            np.round(report["loss"], 5),
            np.round([scores[k]["score"] for k in self.model.ARMS], 5),
            flush=True,
        )
        return dict(step=stop, state=state, key=self.key, machine=self.env), report


def fit(root, env, signoff, data):
    approved = signoff["config"]
    model = data.model
    runner = Runner(root, env, approved["capacity"], data)
    require(runner.key == signoff["key"] and runner.cfg == approved, "Unapproved run")
    path = root / "results"
    info = path / "latest.json"
    if info.is_file():
        f = read(info)
        require(
            0 < f["step"] < model.TOTAL
            and f["step"] % model.REPORT == 0
            and f["file"] == f"state-{f['step']}.pt",
            "Refusing ambiguous restart",
        )
        run = restore(path / f["file"], f["digest"], runner.key, env, model)
        history = run["history"]
        best = run["selected"]
        require(
            f["step"] == run["step"] == len(history) * model.REPORT == history[-1]["step"],
            "Corrupt history",
        )
        for k in model.ARMS:
            picked = min(history, key=lambda item: item["validation"][k]["score"])
            require(
                (best[k]["step"], best[k]["score"])
                == (picked["step"], picked["validation"][k]["score"]),
                "Invalid best step",
            )
    else:
        require(not any(path.glob("state-*.pt")), "Missing resume index")
        run = runner.beginning()
        history = []
        best = {}
    for k in range(run["step"] + model.REPORT, model.TOTAL + 1, model.REPORT):
        run, report = runner.train(run, k)
        history.append(report)
        for i, name in enumerate(model.ARMS):
            score = report["validation"][name]["score"]
            if name not in best or score < best[name]["score"]:
                best[name] = dict(
                    step=k, score=score, weights=run["state"][0][:, i, :].contiguous().cpu()
                )
        progress(path, run, history, best)
    params = {
        k: dict(step=v["step"], score=v["score"], weights=v["weights"].tolist())
        for k, v in best.items()
    }
    h = save(
        path / "history.json",
        dict(
            key=runner.key,
            load_seconds=runner.load_seconds,
            history=history,
            memory_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print(
        "selected",
        save(path / "selected.json", dict(key=runner.key, candidates=params, history=h)),
        flush=True,
    )
    print(
        "completed", run["step"], [(k, v["step"], v["score"]) for k, v in best.items()], flush=True
    )
