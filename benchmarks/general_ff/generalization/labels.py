"""Generate 27's locked RKS references, with bounded concurrency and per-pose recovery.

This is independent electronic-structure work outside the ML stack. No benchmark
energy or model output is consumed. Neither energies nor error ranks from the
reserved partition are printed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

from generalization.density import evaluate, isolated
from generalization.dft import KCAL, method, versions

POSES = "6f70472e006c7cf78fe26f100002ceeb428de383ffa6b9ffa5d7fd405bc341ba"
AUDIT = "8ba2c7dd2e29d243ba8fee9cf395053a50fe78dcd339b03187c2ff78d4e58ff6"
PILOT = "6f41a77d3430f3488bf5b35b322944fbbe9428c53ad470f25b311e1e97065fc5"
COULOMB = "66adec5d0fad8c7222cdc1ef7af62624fc6bc17a5ce42ad1f2cee23df9f2af71"
SOURCES = {
    "dft": "1b115dd243390cd0b226b4915152a3a126863b5468a9bb389f889a367af99d78",
    "density": "05d2f5df2e89a2ed042476d2810204c124b734a85a8c2d35b7d65301607d6445",
}
STATE = {}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError("Input hash changed " + str(path))
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)
    return digest(path)


def inputs(root):
    a = read(root / "evidence/audit.json", AUDIT)
    test = read(root / "evidence/dens1.json", PILOT)
    cp = read(root / "evidence/check_j.json", COULOMB)
    bundle = read(root / "data/poses.json", POSES)
    if any(digest(Path(__file__).with_name(k + ".py")) != v for k, v in SOURCES.items()):
        raise ValueError("RKS code changed")
    if (
        a["identity"] != POSES
        or a["spec"] != bundle["protocol"]
        or digest(root / "evidence/quantum.md") != a["spec"]
        or a["n_frames"] != 15360
        or max(abs(v["fit_error"]) for v in cp) > 1e-3
        or max(abs(v["diff"]) for v in test["validation"]) > 1e-5
        or test["config"] != method()
        or test["capacity"][1]["concurrency"] != 2
    ):
        raise ValueError("Incomplete scientific checks")
    return bundle, test["status"]


def initialize(root):
    bundle, status = inputs(root)
    live = versions(True)
    if live != status:
        raise ValueError(("Runtime changed", live, status))
    import cupy as cp

    cp.get_default_memory_pool().set_limit(size=14 * 1024**3)
    STATE.update(
        qm=root / "qm",
        poses=bundle["orientations"],
        graphs=bundle["monomers"],
        pairs=bundle["records"],
        config=method(),
    )


def valid(record):
    values = [record["energy"], record["electron_error"], record["seconds"]]
    if (
        not np.isfinite(values).all()
        or record["electron_error"] > 1e-7
        or not 1 <= record["cycles"] <= 80
        or min(record["grid"], record["nlc"]) < 1
    ):
        raise ValueError("Invalid solver diagnostics")


def monomer_file(name):
    return STATE["qm"] / "isolated" / (name + ".npz")


@lru_cache(maxsize=512)
def restore(name):
    dst = monomer_file(name)
    meta = read(dst.with_suffix(".json"))
    if (
        meta["input"] != POSES
        or meta["name"] != name
        or meta["array"] != digest(dst)
        or meta["pilot"] != PILOT
    ):
        raise ValueError("Damaged monomer cache")
    valid(meta["report"])
    direction = STATE["poses"][name]
    graph = STATE["graphs"][direction["id"]]
    with np.load(dst, allow_pickle=False) as f:
        a, b = f["dm"], f["v"]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid density")
    return dict(
        dm=a,
        v=b,
        nuc=meta["nuc"],
        report=meta["report"],
        z=graph["z"],
        x=np.array(direction["x"]),
        config=STATE["config"],
    )


def create_monomer(name):
    target = monomer_file(name)
    file = target.with_suffix(".json")
    existing = file.is_file()
    if not existing:
        direction = STATE["poses"][name]
        g = STATE["graphs"][direction["id"]]
        out = isolated(g["z"], direction["x"], STATE["config"], True)
        valid(out["report"])
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, dm=out["dm"], v=out["v"])
        tmp.replace(target)
        write(
            file,
            dict(
                input=POSES,
                pilot=PILOT,
                name=name,
                report=out["report"],
                nuc=out["nuc"],
                array=digest(target),
            ),
        )
        gc.collect()
    report = restore(name)["report"]
    return (
        name,
        dict(file=digest(file), cycles=report["cycles"], seconds=report["seconds"]),
        existing,
    )


def check_pair(item, p):
    if (
        item["input"] != POSES
        or item["pilot"] != PILOT
        or item["pair"] != p["pair"]
        or item["partition"] != p["split"]
    ):
        raise ValueError("Wrong dimer")
    for pose, row in zip(p["poses"], item["values"], strict=True):
        valid(row)
        a, b = [restore(pose[k]) for k in ("a", "b")]
        if row["nao"] != p["basis"] or row["reciprocity"] > 1e-6:
            raise ValueError("Dimer integrity")
        total = (row["energy"] - a["report"]["energy"] - b["report"]["energy"]) * KCAL
        if (
            abs(total - row["total"]) > 1e-10
            or len(row["response"]) != 3
            or not np.isfinite([row["total"], row["coulomb"], *row["response"]]).all()
        ):
            raise ValueError("Invalid subtraction")


def create_pair(i):
    p = STATE["pairs"][i]
    out = STATE["qm"] / p["split"] / (str(i) + ".json")
    old = out.exists()
    if not old:
        values = []
        for pose in p["poses"]:
            a, b = [restore(pose[k]) for k in ("a", "b")]
            x = np.concatenate((a["x"], b["x"] + pose["shift"]))
            try:
                result = evaluate(a, b, x, STATE["config"], True)
                result["initial"] = "fragment"
            except ValueError as exc:
                if "Non-converged" not in str(exc):
                    raise
                result = evaluate(a, b, x, STATE["config"], True, guess=False)
                result["initial"] = "default"
            values.append(result)
            gc.collect()
        item = dict(input=POSES, pilot=PILOT, pair=p["pair"], partition=p["split"], values=values)
        check_pair(item, p)
        write(out, item)
    item = read(out)
    check_pair(item, p)
    report = dict(
        file=digest(out),
        seconds=sum(r["wall"] for r in item["values"]),
        cycles=max(r["cycles"] for r in item["values"]),
        retries=sum(r["initial"] != "fragment" for r in item["values"]),
    )
    return str(i), report, old


def batch(pool, func, jobs, tag, step):
    t = time.monotonic()
    result = {}
    failed = []
    old = 0
    work = {pool.submit(func, k): k for k in jobs}
    for i, fut in enumerate(as_completed(work), 1):
        try:
            k, out, flag = fut.result()
            result[k] = out
            old += int(flag)
        except Exception as exc:
            failed.append(work[fut])
            print("failure", tag, work[fut], type(exc).__name__, str(exc)[:130], flush=True)
            if (
                len(failed) > 4
                or not isinstance(exc, ValueError)
                or "Non-converged" not in str(exc)
            ):
                for v in work:
                    v.cancel()
                raise
        if i % step == 0 or i == len(work):
            sec = round(time.monotonic() - t, 3)
            print(
                tag,
                i,
                len(work),
                "seconds",
                sec,
                "reloaded",
                old,
                "failures",
                len(failed),
                "longest_scf",
                max((z["cycles"] for z in result.values()), default=0),
                flush=True,
            )
    if failed:
        raise ValueError(("Pending SCF retries", tag, failed))
    return result


def generate(root):
    bundle, status = inputs(root)
    folder = root / "qm"
    for k in ("fit", "dev", "confirm", "isolated"):
        (folder / k).mkdir(exist_ok=True, parents=True)
        probe = folder / k / "io.test"
        write(probe, dict(status="ok"))
        if read(probe)["status"] != "ok":
            raise ValueError("Output")
        probe.unlink()
    candidates = bundle["records"]
    if Counter(p["split"] for p in candidates) != dict(fit=4096, dev=512, confirm=512):
        raise ValueError("Panels")
    first = sorted(
        (i for i, p in enumerate(candidates) if p["split"] == "fit"),
        key=lambda i: candidates[i]["basis"],
    )
    audit = [first[j] for j in [0, 500, 1200, 1900, 2400, 3100, 3750, -1]]
    initial = sorted({x[key] for i in audit for x in candidates[i]["poses"] for key in ("a", "b")})
    start = time.monotonic()
    print(status, "input", POSES, "start", time.time(), flush=True)
    with ProcessPoolExecutor(
        2, mp_context=mp.get_context("spawn"), initializer=initialize, initargs=(root,)
    ) as pool:
        pre = batch(pool, create_monomer, initial, "first_graphs", 12)
        examples = batch(pool, create_pair, audit, "first_pairs", 2)
        repeated = batch(pool, create_pair, audit, "reload", 8)
        if repeated != examples:
            raise ValueError("Changed output on reload")
        mono = batch(pool, create_monomer, sorted(bundle["orientations"]), "isolated", 64)
        if any(mono[k] != v for k, v in pre.items()):
            raise ValueError("Mismatched cache")
        write(folder / "isolated.json", dict(input=POSES, records=mono, pilot=PILOT))
        groups = {}
        for name in ("confirm", "dev", "fit"):
            ids = [i for i, p in enumerate(candidates) if p["split"] == name]
            records = batch(pool, create_pair, ids, name, 32)
            if len(records) != len(ids):
                raise ValueError("Coverage")
            if name == "fit" and any(records[k] != v for k, v in examples.items()):
                raise ValueError("Mismatched labels")
            groups[name] = write(
                folder / (name + ".json"), dict(input=POSES, records=records, pilot=PILOT)
            )
    item = dict(
        input=POSES,
        config=method(),
        status=status,
        pilot=PILOT,
        seconds=time.monotonic() - start,
        isolated=digest(folder / "isolated.json"),
        partitions=groups,
        script=digest(Path(__file__)),
    )
    print(write(folder / "manifest.json", item), item["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    generate(p.parse_args().root)
