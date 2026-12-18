"""Score fixed parameter tables on every registered frame using two field evaluators."""

from __future__ import annotations

import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import torch

import qm_provenance
from conditioned.compare import inspect_new, partition
from medium.assess import cloud, verified_scores, verify_frame
from medium.qm_metrics import direct_interval
from medium.validate_reference import checked, digest, frames, inspect_case, read
from predict import density_field, graph, laboratory
from production import quantum
from production.panel_tables import SOURCES, arguments, inventory, load_tables
from production.statistics_r1 import METHODS, REGISTERED, SIZES, partitions, summarize
from qm_report import tensor
from train import save_json

LEDGER19 = "221bca25a369756e5307b228eb62fbccf2377c1e1f97ae72f87c3f62b7710862"
SCORES19 = "caeefdf919f8774506b5e59cd25332ef92380ee5da0483ab160c692eaf3a50f6"
SCORES18 = "09c4265f0c051aea35cf98ea1c52aa83c482e669cc55342319e34028f8b2df5c"
# This read-only state is shared with Linux CPU workers. Each worker opens
# its own archives after forking, so workers never share a seek position.
_DATA = {}


def methods(row, x, control, new):
    g = graph(row["z"], row["graph"])
    parent, pilot = control["parent"], control["pilot"]
    result = {
        "b7s": (parent["b7s"], None),
        "b8m": (pilot["effective"], None),
        "r1": (new["effective"], None),
    }
    for prefix, tab in (("b5all", parent), ("b8m", pilot), ("r1", new)):
        raw = tab["physical"]
        q = raw["charge"]
        result[prefix + "_direct"] = (q, None)
        result[prefix + "_full"] = (q, laboratory(raw, g, x))
        result[prefix + "_cloud"] = (q, cloud(row["z"], raw))
    if set(result) != set(METHODS):
        raise ValueError("Incomplete charge or physical profiles")
    return result


def previous(conditioned):
    refs = read(checked(conditioned / "analysis/independent-references.json", LEDGER19))
    hist = read(checked(conditioned / "analysis/independent-records.json", SCORES19))
    base = read(checked(conditioned / "prior/analysis/molecular-records.json", SCORES18))
    expected = {r["key"]: r for r in hist}
    if len(refs) != 1808 or len(base) != 1280 or set(refs) != set(expected):
        raise ValueError("Historical labels changed")
    for r in base:
        p = expected[r["key"]]
        for k in ("b7s", "b8m"):
            np.testing.assert_allclose(r["scores"][k], p["scores"][k], atol=1e-9, rtol=0)
        p["scores"].update(r["scores"])
    return refs, expected


def cases(books, root, conditioned, test):
    ledger, history = previous(conditioned)
    path = root / "cpu/references.json"
    labels = None
    if not test:
        labels = read(path)
        if (
            labels["panels"] != quantum.PANELS
            or labels["calculator"] not in (quantum.CALC, qm_provenance.MOLPY)
            or any(
                set(labels["references"][k]) != {r["uid"] for r in books[k][1]}
                for k in quantum.PANELS
            )
        ):
            raise ValueError("Incomplete R1 QM reference ledger")
    jobs = []
    for name, (folder, records) in books.items():
        if name in quantum.PANELS and test:
            continue
        for group, row, key, x in frames(name, records):
            uid = row["uid"]
            if name in quantum.PANELS:
                sub = "second" if name == "alternate" else name
                meta = dict(labels["references"][name][uid], calculator=labels["calculator"])
                old = {}
            else:
                source = {"legacy": "10", "primary": "18", "challenge": "13", "fresh": "19"}[name]
                sub = source + "_" + (partition(name, group, row) if name == "fresh" else group)
                if (
                    history[key]["subset"] != partition(name, group, row)
                    or history[key]["group"] != row["group"]
                    or history[key]["net"] != row["net"]
                ):
                    raise ValueError("Different historical sample")
                meta = ledger[key]
                old = {k: v for k, v in history[key]["scores"].items() if k in METHODS}
            jobs.append((name, folder, sub, row, key, x, meta, old))
    wanted = {k: v for k, v in SIZES.items() if not test or k not in ("independent", "second")}
    if Counter(j[2] for j in jobs) != wanted:
        raise ValueError("Expected every historical and registered external case")
    return jobs


@lru_cache(maxsize=6)
def grids(folder):
    return np.load(folder / "points.npz")


@lru_cache(maxsize=1)
def field():
    return density_field()


@torch.inference_mode()
def evaluate_one(idx):
    name, folder, sub, row, key, x, meta, old = _DATA["cases"][idx]
    uid = row["uid"]
    points, ref = verify_frame(folder, grids(folder), meta, key)
    if name in quantum.PANELS:
        info = quantum.inspect(name, row, points, ref, calculator=meta["calculator"])
        if any(meta[k] != v for k, v in info.items()):
            raise ValueError("Changed electronic diagnostics")
    elif name == "fresh":
        info = inspect_new(row, ref, points)
    else:
        info = inspect_case(name, row, x, points, ref)
    if info["points"] != meta["points"] or info.get("positive_homo") != meta.get("positive_homo"):
        raise ValueError("Different grid or orbital diagnostic")
    params = methods(row, tensor(x), _DATA["controls"][uid], _DATA["new"][uid])
    values, error = verified_scores(x, params, points, ref, field())
    delta = 0.0
    for k, prior in old.items():
        np.testing.assert_allclose(values[k], prior, atol=1e-9, rtol=0)
        delta = max(delta, float(np.max(np.abs(np.asarray(values[k]) - prior))))
    if _DATA["test"]:
        for a, b in REGISTERED:
            np.testing.assert_allclose(values[a], values[b], atol=1e-9, rtol=0)
    return dict(
        key=name + "/" + key,
        uid=uid,
        group=row["group"],
        subset=sub,
        band=row["band"],
        net=row["net"],
        n=len(row["z"]),
        heavy=sum(i != 1 for i in row["z"]),
        elements=sorted(set(row["z"])),
        rmsd=row.get("rmsd"),
        positive_homo=meta.get("positive_homo"),
        homo=meta.get("homo"),
        points=meta["points"],
        scores=values,
        numpy_error=error,
        historical_error=delta,
        reference=meta["sha256"],
    )


def check_intervals(rows, stats):
    for name, batch in partitions(rows).items():
        if "/" in name:
            continue
        labels = [r["group"] for r in batch]
        for a, b in REGISTERED:
            delta = np.array([np.subtract(r["scores"][a], r["scores"][b])[:2] for r in batch])
            pair = stats["groups"][name]["paired"][f"{a}-minus-{b}"]
            np.testing.assert_allclose(
                [pair["lower"], pair["upper"]], direct_interval(delta, labels), atol=1e-12, rtol=0
            )


def run(opts):
    torch.set_num_threads(1)
    if not 1 <= opts.workers <= 12:
        raise ValueError("Invalid worker count")
    start = time.monotonic()
    books, records = inventory(opts.root, opts.conditioned, opts.route, opts.challenge)
    controls, new, sources = load_tables(opts.root, records, test=opts.pilot_test)
    jobs = cases(books, opts.root, opts.conditioned, opts.pilot_test)
    print("start", len(jobs), len(records), opts.workers, flush=True)
    _DATA.update(cases=jobs, controls=controls, new=new, test=opts.pilot_test)
    rows = []
    with ProcessPoolExecutor(opts.workers, mp_context=mp.get_context("fork")) as pool:
        for i, r in enumerate(pool.map(evaluate_one, range(len(jobs)), chunksize=6), 1):
            rows.append(r)
            if i % 120 == 0 or i == len(jobs):
                print("verified", i, round(time.monotonic() - start, 2), flush=True)
    report = dict(
        panels=SOURCES,
        tables=sources,
        frames=len(rows),
        points=sum(r["points"] for r in rows),
        numpy_error=max(r["numpy_error"] for r in rows),
        historical_error=max(r["historical_error"] for r in rows),
    )
    print(
        "metrics", report["points"], report["numpy_error"], report["historical_error"], flush=True
    )
    if opts.pilot_test:
        save_json(report, opts.local / "pilot-replay.json")
        return
    path = opts.root / "analysis/records.json"
    save_json(rows, path)
    stats = summarize(rows)
    check_intervals(rows, stats)
    merged = dict(
        **report,
        **stats,
        source=read(opts.root / "analysis/frozen.json")["source"],
        individual=digest(path),
        references=digest(opts.root / "cpu/references.json"),
    )
    save_json(merged, opts.root / "analysis/molecular.json")
    print(merged["decisions"], flush=True)


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--pilot-test", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    run(p.parse_args())
