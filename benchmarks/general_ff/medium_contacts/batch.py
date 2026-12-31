"""Checkpoint every isolated density and every rigid scan. Log solver status only."""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

from medium_contacts import approval, capacity, ledger
from medium_contacts import quantum as qm
from rigid_force.references import digest, read, write

STATE = {}


def setup(root, stamp, plan, files):
    capacity.setup(root, ledger.CAPACITY)
    if capacity.WORK["info"] != plan["hardware"]:
        raise ValueError("Mismatched hardware or software")
    STATE.update(folder=root / "qm", doc=capacity.WORK["doc"], stamp=stamp, files=files)
    density.cache_clear()


def isolated(uid):
    doc = STATE["doc"]
    folder = STATE["folder"] / "isolated"
    path = folder / (uid + ".json")
    saved = path.exists()
    if not saved:
        r, dm = qm.monomer(doc, uid, True)
        ledger.isolated(doc, uid, r)
        s = folder / (uid + ".npy")
        tmp = s.with_suffix(".npy.pending")
        with tmp.open("wb") as f:
            np.save(f, dm, allow_pickle=False)
        tmp.replace(s)
        write(
            path,
            dict(
                orientation=uid, plan=STATE["stamp"], data=ledger.DESIGN, report=r, array=digest(s)
            ),
        )
    row = ledger.verify_mono(doc, folder, uid, STATE["stamp"])
    v = row["report"]
    gc.collect()
    return dict(
        key=uid,
        file=digest(path),
        restored=saved,
        cycles=v["cycles"],
        net=0.0,
        retry=0,
        electron=v["electron_error"],
    )


@lru_cache(maxsize=768)
def density(uid):
    doc = STATE["doc"]
    f = STATE["folder"] / "isolated"
    row = ledger.verify_mono(doc, f, uid, STATE["stamp"], STATE["files"][uid])
    dm = np.load(f / (uid + ".npy"), allow_pickle=False)
    r = row["report"]
    if dm.shape != (r["nao"], r["nao"]) or not np.isfinite(dm).all():
        raise ValueError("Invalid density matrix")
    return r, dm


def compute(i):
    d = STATE["doc"]
    p = d["records"][i]
    path = STATE["folder"] / p["split"] / (str(i) + ".json")
    zero = {v: density(v)[0]["energy"] for v in (p["poses"][0]["a"], p["poses"][0]["b"])}
    saved = path.exists()
    if not saved:
        values = [qm.frame(d, p, j, density, True) for j in range(3)]
        item = dict(
            data=ledger.DESIGN,
            index=i,
            plan=STATE["stamp"],
            split=p["split"],
            pair=p["pair"],
            values=values,
        )
        ledger.verify_pair(d, i, zero, STATE["stamp"], item)
        write(path, item)
    h = digest(path)
    item = read(path, h)
    ledger.verify_pair(d, i, zero, STATE["stamp"], item)
    rows = item["values"]
    gc.collect()
    return dict(
        key=str(i),
        file=h,
        restored=saved,
        cycles=max(r["cycles"] for r in rows),
        net=max(r["translation"] for r in rows),
        retry=sum(bool(r["initial_failure"]) for r in rows),
        electron=max(r["electron_error"] for r in rows),
    )


def generate(pool, worker, keys, part):
    t = time.monotonic()
    pending = {pool.submit(worker, k): str(k) for k in keys}
    files = {}
    stats = dict(restored=0, retry=0, cycles=0, net=0, electron=0)
    try:
        for job in as_completed(pending):
            output = job.result()
            uid = output["key"]
            if pending[job] != uid or uid in files:
                raise ValueError("Changed index")
            files[uid] = output["file"]
            for key in ("restored", "retry"):
                stats[key] += int(output[key])
            for key in ("cycles", "net", "electron"):
                stats[key] = max(stats[key], output[key])
            if len(files) in (1, 2, 4, 8, len(keys)) or len(files) % 16 == 0:
                print(
                    "qc",
                    part,
                    len(files),
                    len(keys),
                    round(time.monotonic() - t, 1),
                    stats,
                    flush=True,
                )
    except BaseException:
        for job in pending:
            job.cancel()
        raise
    if set(files) != set(str(k) for k in keys):
        raise ValueError("Short panel")
    return dict(files=files, metrics=stats, seconds=time.monotonic() - t)


def receipt(folder, part, state, stamp):
    path = folder / (part + ".json")
    row = dict(plan=stamp, split=part, **state)
    if path.exists():
        h = digest(path)
        old = read(path, h)
        if any(old[k] != row[k] for k in row if k not in ("seconds", "metrics")):
            raise ValueError("Inconsistent recovery ledger")
    else:
        h = write(path, row)
    print("verified", part, h, flush=True)
    return h


def run(root, stamp):
    t = time.monotonic()
    plan = read(root / "evidence/plan.json", stamp)
    if plan != approval.approve(root, plan["cpu"], plan["timing"]):
        raise ValueError("Unsigned job")
    doc = qm.manifest(root)
    roster, refs = ledger.sources(doc, plan["counts"])
    d = root / "qm"
    for k in (*roster, "isolated"):
        (d / k).mkdir(parents=True, exist_ok=True)
    if (d / "manifest.json").exists():
        raise FileExistsError("Existing run")

    def pool(files):
        return ProcessPoolExecutor(
            max_workers=plan["workers"],
            initializer=setup,
            initargs=(root, stamp, plan, files),
            mp_context=mp.get_context("spawn"),
        )

    keys = sorted({k for row in refs.values() for k in row})
    with pool({}) as w:
        table = generate(w, isolated, keys, "isolated")
    mono = receipt(d, "isolated", table, stamp)
    parts = {}
    with pool(table["files"]) as w:
        for k in ledger.PARTITIONS:
            rows = generate(w, compute, roster[k], k)
            rows.update(indices=roster[k], isolated=mono)
            parts[k] = receipt(d, k, rows, stamp)
    probes = read(root / "evidence/gpu.json", plan["gpu"])["records"]
    index = {doc["records"][i]["key"]: i for i in roster["fit"]}
    fit = read(d / "fit.json", parts["fit"])
    errors = []
    for k, v in probes.items():
        uid, j = doc["probes"][int(k)]
        i = index[uid]
        raw = read(d / "fit" / (str(i) + ".json"), fit["files"][str(i)])
        errors.append(ledger.discrepancy(raw["values"][j], v["dimer"]))
    report = dict(
        plan=stamp,
        design=ledger.DESIGN,
        isolated=mono,
        receipts=parts,
        counts=plan["counts"],
        probes=errors,
        seconds=time.monotonic() - t,
    )
    print("complete", write(d / "manifest.json", report), report["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
