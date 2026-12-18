"""Static GPU batches, evaluation and atomic checkpoints for the short-range experiment."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from nonbonded.identity import digest, read, save
from nonbonded.kernel import (
    ARMS,
    CAPS,
    REPORT,
    SEED,
    TOTAL,
    coefficients,
    predict,
    schedule,
    start,
    step,
)
from nonbonded.packing import MANIFEST, PROTOCOL, Samples

SCRIPTS = ("kernel", "packing", "identity", "oracle", "fit", "preflight", "launch")
SMOKE = 192
RESUME = 128


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def manifest(root):
    code = {n: digest(Path(__file__).with_name(n + ".py")) for n in SCRIPTS}
    m = read(root / "cache/fitting.json", MANIFEST)
    if (
        digest(root / "evidence/training.md") != PROTOCOL
        or digest(root / "cache/fitting.npz") != m["arrays"]
    ):
        raise ValueError("Data or protocol changed")
    return dict(
        code=code,
        data=MANIFEST,
        protocol=PROTOCOL,
        arms=list(ARMS),
        levels=list(CAPS),
        steps=TOTAL,
        report=REPORT,
        seed=SEED,
    )


def machine():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expected a single visible CUDA device")
    props = torch.cuda.get_device_properties(0)
    if (
        "A100" not in props.name
        or props.total_memory < 76 * 2**30
        or (props.major, props.minor) != (8, 0)
    ):
        raise ValueError("Expected an 80 GiB A100")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    return dict(
        name=props.name,
        bytes=props.total_memory,
        capability=[props.major, props.minor],
        driver=driver,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        python=platform.python_version(),
        num_threads=torch.get_num_threads(),
        device_count=torch.cuda.device_count(),
        float="fp64",
    )


def setup():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch._dynamo.config.cache_size_limit = 32
    return machine()


def compiled():
    return (
        torch.compile(step, fullgraph=True, dynamic=False),
        torch.compile(predict, fullgraph=True, dynamic=False),
    )


def checkpoint(path, body):
    tmp = path.with_suffix(path.suffix + ".new")
    torch.save(body, tmp)
    h = digest(tmp)
    os.replace(tmp, path)
    return h


def restore(path, stamp, config, machine_info, *, device):
    if digest(path) != stamp:
        raise ValueError("Checkpoint mismatch")
    payload = torch.load(path, weights_only=True, map_location=device)
    if payload["key"] != config or payload["machine"] != machine_info:
        raise ValueError("Wrong checkpoint protocol")
    if len(payload["state"]) != 3 or not 0 <= payload["step"] <= TOTAL:
        raise ValueError("Wrong iteration")
    if any(
        t.shape != (64, 2, 4) or t.dtype != torch.float64 or not torch.isfinite(t).all()
        for t in payload["state"]
    ):
        raise ValueError("Invalid parameter or Adam moments")
    return payload


def plan_key(cache, cap):
    plans, limits = cache.plan(cap)
    return signature(cache.describe(plans, limits))


def packed_order(size, steps):
    rng = np.random.default_rng(SEED + 1)
    return np.concatenate([rng.permutation(size) for _ in range(math.ceil(steps / size))])[
        :steps
    ].tolist()


def validation(data, seq, fn, w):
    values = torch.cat([fn(w, data.fixed, v) for v in seq], 0)
    count = torch.cat([v[2][:, 5] for v in seq])
    raw = values.cpu().numpy()
    r = raw[count.cpu().numpy() > 0]
    if (
        len(r) != len(data.dev)
        or not np.isfinite(raw).all()
        or (r[:, :, 0] < 0).any()
        or (r[:, :, 1] > 0).any()
    ):
        raise ValueError("Incomplete validation")
    group = data.arr["pair"][data.dev]
    n = np.bincount(group)
    keep = n > 0
    results = {}
    for j, name in enumerate(ARMS):
        e = r[:, j, 2]
        mae = np.bincount(group, abs(e))[keep] / n[keep]
        rmse = np.sqrt(np.bincount(group, e**2)[keep] / n[keep])
        results[name] = dict(
            mae=float(mae.mean()),
            rmse=float(rmse.mean()),
            score=float(mae.mean() + 0.5 * rmse.mean()),
            pooled_mae=float(np.mean(abs(e))),
            pooled_max=float(abs(e).max()),
            p95=float(np.percentile(abs(e), 95)),
        )
    return results


def inspect(state, history, data):
    w = state[0]
    fields = coefficients(w, data.fixed)[: data.ns]
    arr = torch.stack(history).detach().cpu().numpy()
    if (
        not np.isfinite(arr).all()
        or any(not torch.isfinite(t).all() for t in state)
        or not (fields > 0).all()
        or not torch.isfinite(fields).all()
        or (arr[:, 6, :] <= 0).any()
        or (arr[:, 7, :] <= 0).any()
    ):
        raise ValueError("Nonfinite, zero gradients or nonpositive sites")
    return dict(
        loss=arr[:, 0, :].mean(0).tolist(),
        energy=arr[:, 1, :].mean(0).tolist(),
        dispersion=arr[:, 2, :].mean(0).tolist(),
        max_grad=arr[:, 6, :].max(0).tolist(),
        mean_grad=arr[:, 6, :].mean(0).tolist(),
        clip=(arr[:, 7, :] < 1.0).mean(0).tolist(),
        min_site=fields.amin(0).tolist(),
        max_site=fields.amax(0).tolist(),
        max_weight=float(w.abs().max()),
        updates=len(history),
    )


class Runner:
    def __init__(self, root, env, capacity, *, data=None, ops=None):
        start_time = time.perf_counter()
        self.env = env
        self.cap = capacity
        self.data = Samples(root, "cuda") if data is None else data
        self.fn, self.evaluate = compiled() if ops is None else ops
        plans, limits = self.data.plan(capacity)
        self.layout = self.data.describe(plans, limits)
        self.fit = self.data.batchset(plans, limits, "fit")
        self.dev = self.data.batchset(plans, limits, "dev")
        self.cfg = dict(task=manifest(root), environment=env, capacity=capacity, layout=self.layout)
        self.key = signature(self.cfg)
        self.lrs = schedule(TOTAL, "cuda")
        self.order = packed_order(len(self.fit), TOTAL)
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - start_time

    def beginning(self):
        return dict(step=0, state=start("cuda"), key=self.key, machine=self.env)

    def train(self, run, stop, *, verbose=True):
        n = run["step"]
        if not 0 <= n < stop <= TOTAL:
            raise ValueError((n, stop))
        state = run["state"]
        start_time = time.perf_counter()
        history = []
        count = 0
        for i in range(n, stop):
            j = self.order[i]
            state, out = self.fn(state, self.data.fixed, self.fit[j], self.lrs[i])
            history.append(out)
            count += self.fit[j][0].size(1)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        report = inspect(state, history, self.data)
        scores = validation(self.data, self.dev, self.evaluate, state[0])
        report.update(
            step=stop,
            validation=scores,
            seconds=elapsed,
            contacts_capacity_per_s=count / elapsed,
            lr=float(self.lrs[stop - 1, 0]),
        )
        if verbose:
            print(
                stop,
                round(elapsed, 3),
                np.round(report["loss"], 5),
                np.round([scores[k]["score"] for k in ARMS], 5),
                flush=True,
            )
        return dict(step=stop, state=state, key=self.key, machine=self.env), report


def progress(path, run, history, selected):
    bundle = dict(run)
    bundle.update(history=history, selected=selected)
    step_num = run["step"]
    tag = path / f"state-{step_num}.pt"
    stamp = checkpoint(tag, bundle)
    info = path / "latest.json"
    staging = info.with_suffix(".tmp")
    save(staging, dict(file=tag.name, digest=stamp, step=step_num))
    os.replace(staging, info)


def fit(root, env, signoff):
    approved = signoff["config"]
    runner = Runner(root, env, approved["capacity"])
    if runner.key != signoff["key"] or runner.cfg != approved:
        raise ValueError("Staged run differs from the calibrated path")
    path = root / "results"
    info = path / "latest.json"
    if info.is_file():
        f = read(info)
        if not 0 < f["step"] < TOTAL or f["step"] % REPORT or f["file"] != f"state-{f['step']}.pt":
            raise ValueError("Refusing ambiguous restart")
        run = restore(path / f["file"], f["digest"], runner.key, env, device="cuda")
        history = run["history"]
        best = run["selected"]
        if (
            f["step"] != run["step"]
            or len(history) * REPORT != run["step"]
            or history[-1]["step"] != run["step"]
        ):
            raise ValueError("Ambiguous history")
    else:
        if any(path.glob("state-*.pt")):
            raise ValueError("Missing resume index")
        run = runner.beginning()
        history = []
        best = {}
    for k in range(run["step"] + REPORT, TOTAL + 1, REPORT):
        run, report = runner.train(run, k)
        history.append(report)
        for i, name in enumerate(ARMS):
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
    save(
        path / "history.json",
        dict(
            key=runner.key,
            load_seconds=runner.load_seconds,
            history=history,
            memory_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    save(
        path / "selected.json",
        dict(key=runner.key, candidates=params, history=digest(path / "history.json")),
    )
    print(
        "completed", run["step"], [(k, v["step"], v["score"]) for k, v in best.items()], flush=True
    )
