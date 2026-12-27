"""Bounded single-GPU memory experiment. Does not publish or update any checkpoint."""

from __future__ import annotations

import argparse
import gc
import resource
import time
from pathlib import Path

import numpy as np
import torch

from density_batches import epoch
from medium.cache import Staged
from medium.calibrate import signed
from medium.fit import CLIP, LR, SMOKE, Run, fresh, frozen_signature, priors, update
from medium.grouped import GroupedBatches, GroupedMedium
from medium.host_stream import HostBatches
from medium.stream_check import verify_batches
from medium.train_medium import inputs, load_config
from medium.verify import parity
from packed import sha
from routed.diagnose import Sampling
from train import fingerprint, read_json, read_json_lines, save_json

LIMIT = 28 * 2**30
SAMPLED = 32 * 1024


def training_window(data, slots, caps, mode):
    if mode == "serial":
        loader = torch.as_tensor(slots[:SMOKE], device="cpu")
        for j, row in enumerate(loader):
            yield j, data.batch(row, caps)
    elif mode in ("prefetch", "grouped"):
        yield from data.stream(slots, caps, stop=SMOKE)
    else:
        raise ValueError("Unknown transfer schedule")


def measure(folder, d, parents, config, sampler, mode, baseline):
    torch.cuda.reset_peak_memory_stats()
    run = Run(d, parents, config, folder, sampler, smoke=True)
    if mode == "grouped":
        run.model = GroupedMedium(run.model)
        if any(
            a is not b
            for a, b in zip(run.model.trainable(), run.opt.param_groups[0]["params"], strict=True)
        ):
            raise ValueError("Optimizer lost parameter identity")
    slots, lengths, atom_counts, caps = epoch(d, 0, run.cap)
    if len(slots) != run.counts[1] or SMOKE != 256:
        raise ValueError("Different training plan")
    initial = run.measure()
    np.testing.assert_allclose(initial["val"], baseline[0]["val"], rtol=0, atol=1e-10)
    torch.cuda.synchronize()
    start = time.time()
    seen = 0
    for j, b in training_window(d, slots, caps, mode):
        if j != run.step:
            raise ValueError("Unexpected update number")
        loss, terms, norm = update(run.model, b, run.weights, run.opt)
        run.sched.step()
        n = int(lengths[j])
        run.grad[j] = norm
        run.partial += terms[:n].sum(0)
        run.step += 1
        seen += n
    torch.cuda.synchronize()
    obs = sampler.report(start, time.time())
    final = run.measure()
    reference = baseline[1]
    deviations = [abs(a - b) for a, b in zip(final["val"], reference["val"], strict=True)]
    if (
        run.step != reference["step"]
        or run.sched.last_epoch != SMOKE
        or seen != reference["seen"]
        or frozen_signature(run.model) != run.saved
        or final["score"] >= initial["score"]
        or final["probe_loss"] >= initial["probe_loss"]
        or obs["samples"] <= 0
        or not torch.isfinite(run.grad[:SMOKE]).all()
        or not torch.isfinite(loss)
    ):
        raise ValueError("Invalid diagnostic training window")
    weight_snapshot = {
        k: v.detach().cpu() for k, v in run.model.named_parameters() if v.requires_grad
    }
    rate = seen / obs["seconds"]
    result = dict(
        transfer=mode,
        steps=run.step,
        seen=seen,
        atoms=int(atom_counts[:SMOKE, 0].sum()),
        device=obs,
        molecules_per_s=rate,
        throughput_ratio=rate / reference["molecules_per_second"],
        peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(),
        ending_lr=run.sched.get_last_lr()[0],
        start=initial,
        end=final,
        mean_train=(run.partial / seen).tolist(),
        gradient_max=float(run.grad[:SMOKE].max()),
        maximum_deviation=max(deviations),
        held_errors=deviations,
    )
    print(
        mode,
        seen,
        round(rate, 3),
        round(result["throughput_ratio"], 5),
        result["peak_bytes"],
        max(deviations),
        flush=True,
    )
    return result, weight_snapshot


def run(root, trial, name):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(LIMIT / total, device=0)
    source = root / "calibration" / trial
    cfg = load_config(root, inputs(root, device), source)
    signed(cfg, source)
    host = read_json(root / "stream/host.json")
    for path, h in host["code"].items():
        if sha(Path(__file__).with_name(path)) != h:
            raise ValueError("Different host loader")
    if host["source"] != cfg["stage"] or cfg["batch"]["atom_cap"] != 16384:
        raise ValueError("Different training tensors")
    dest = root / "stream" / name
    dest.mkdir(exist_ok=False)
    baselines = read_json_lines(source / "smoke/metrics.jsonl")
    print("streaming", torch.cuda.get_device_name(0), LIMIT, fingerprint(cfg), flush=True)
    sampler = Sampling(dest)
    try:
        begin = time.perf_counter()
        d = HostBatches(Staged(root, "cpu", cfg["stage"]), device)
        host_load = time.perf_counter() - begin
        print("loaded host", round(host_load, 3), flush=True)
        transferred = verify_batches(d, cfg["batch"]["atom_cap"])
        if transferred != host["check"]:
            raise ValueError("Unmatched staging")
        parents = priors(root)
        net, w = fresh(parents, device)
        proof = parity(net, d, w, LR, CLIP)
        save_json(proof, dest / "parity.json")
        print("parity", len(proof["comparisons"]), flush=True)
        del net, w
        gc.collect()
        torch.cuda.empty_cache()
        previous = None
        records = {}
        for mode in ("serial", "prefetch"):
            stats, current = measure(dest, d, parents, cfg, sampler, mode, baselines)
            records[mode] = stats
            save_json(stats, dest / (mode + ".json"))
            if previous is not None:
                delta = max(float((previous[k] - v).abs().max()) for k, v in current.items())
            previous = current
            gc.collect()
            torch.cuda.empty_cache()
        alternate = read_json(root / "stream/grouped-host.json")
        if (
            alternate["source"] != cfg["stage"]
            or alternate["host"] != sha(root / "stream/host.json")
            or alternate["program"] != sha(Path(__file__).with_name("grouped.py"))
            or alternate["gap"] > 1e-9
            or alternate["total"] != records["prefetch"]["seen"]
        ):
            raise ValueError("Missing CPU grouping evidence")
        grouped = GroupedBatches(d.host, device)
        net, w = fresh(parents, device)
        grouped_parity = parity(GroupedMedium(net), grouped, w, LR, CLIP)
        save_json(grouped_parity, dest / "grouped-parity.json")
        del net, w
        gc.collect()
        torch.cuda.empty_cache()
        grouped_stats, updated = measure(dest, grouped, parents, cfg, sampler, "grouped", baselines)
        save_json(grouped_stats, dest / "grouped.json")
        grouped_weight_delta = max(float((previous[k] - v).abs().max()) for k, v in updated.items())
        grouped_score_delta = max(
            abs(a - b)
            for a, b in zip(
                grouped_stats["end"]["val"], records["prefetch"]["end"]["val"], strict=True
            )
        )
        ratio = grouped_stats["molecules_per_s"] / records["prefetch"]["molecules_per_s"]
    finally:
        sampler.close()
    peak = max(float(row["memory.used"]) for _, row in sampler.samples)
    speed = max(v["throughput_ratio"] for v in records.values())
    equivalent = max(v["maximum_deviation"] for v in records.values())
    memory = max(v["reserved_bytes"] for v in records.values())
    summary = dict(
        accelerator=cfg["accelerator"],
        physical_bytes=total,
        allocator_limit=LIMIT,
        gpu_peak_mib=peak,
        peak_reserved=memory,
        peak_allocated=max(v["peak_bytes"] for v in records.values()),
        cpu_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        host_load_seconds=host_load,
        transferred=transferred,
        trial_key=fingerprint(cfg),
        baseline_rate=baselines[1]["molecules_per_second"],
        host=sha(root / "stream/host.json"),
        samples=sha(dest / "samples.csv"),
        parity=sha(dest / "parity.json"),
        runs={k: sha(dest / (k + ".json")) for k in records},
        max_weight_delta=delta,
        max_validation_delta=equivalent,
        best_throughput_ratio=speed,
        passes_memory=peak < SAMPLED and memory <= LIMIT,
        passes_equivalence=equivalent < 1e-5 and delta < 1e-5,
        passes_speed=speed >= 0.9,
        grouped=dict(
            host=sha(root / "stream/grouped-host.json"),
            parity=sha(dest / "grouped-parity.json"),
            summary=sha(dest / "grouped.json"),
            speedup=ratio,
            weight_delta=grouped_weight_delta,
            validation_delta=grouped_score_delta,
            passes_equivalence=max(
                grouped_weight_delta, grouped_score_delta, grouped_stats["maximum_deviation"]
            )
            < 1e-5,
            passes_speed=ratio >= 1.05,
            passes_memory=peak < SAMPLED and grouped_stats["reserved_bytes"] <= LIMIT,
        ),
    )
    save_json(summary, dest / "summary.json")
    print("bounded comparison complete", peak, memory, delta, equivalent, speed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("trial")
    p.add_argument("name")
    a = p.parse_args()
    if not a.name.isidentifier():
        p.error("Invalid run label")
    run(a.root.resolve(), a.trial, a.name)
