"""Lock the largest admissible geometric prefix using calibration cost, never model errors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from medium_contacts import capacity, ledger
from medium_contacts import quantum as qm
from rigid_force.references import digest, read, write

TRIAL = "a47cb0f99504d6b9f9d8dd323ec3fe02670bc9a713b92e7fc70bdb85cb5794e7"
SECONDS = 14 * 3600


def check_series(doc, out, gpu, by_key):
    if (
        out["program"] != digest(Path(qm.__file__))
        or out["spec"] != qm.SPEC
        or out["design"] != ledger.DESIGN
        or out["gpu"] != gpu
        or out["config"] != qm.dft.method()
        or not 0 < out["seconds"] < 7200
        or any(out["status"][k] != v for k, v in qm.dft.versions(False).items() if k != "threads")
    ):
        raise ValueError("Changed electronic structure calculation")
    for ix, r in out["records"].items():
        key, j = doc["probes"][int(ix)]
        p = by_key[key]
        x = r["dimer"]
        if (
            p["split"] != "fit"
            or p["block"] >= 8
            or set(r["isolated"]) != {p["poses"][j][k] for k in ("a", "b")}
        ):
            raise ValueError("Unrecognized probe")
        zero = {}
        for uid, t in r["isolated"].items():
            ledger.isolated(doc, uid, t)
            zero[uid] = t["energy"]
        ledger.validate_frame(doc, p, j, x, zero)
        if gpu and int(ix) in (1, 3):
            fd = x["fd"]
            v = np.array(fd["axis"])
            err = abs(
                float(np.dot(v, x["force"]))
                + (fd["positive"] - fd["negative"]) * qm.dft.KCAL / (2 * fd["step"])
            )
            if (
                fd["step"] != 0.0004
                or not abs(np.linalg.norm(v) - 1) < 1e-10
                or not abs(fd["error"] - err) < 1e-9
                or not 0 <= err <= ledger.LIMITS["force"]
            ):
                raise ValueError("Finite difference check")


def timing(root, doc, token, gpu, by_key):
    trial = read(root / "evidence/capacity.json", token)
    if (
        trial["program"] != digest(Path(capacity.__file__))
        or trial["quantum"] != gpu["program"]
        or trial["budget"] != ledger.CAPACITY
        or trial["calibration"] != TRIAL
        or trial["design"] != ledger.DESIGN
    ):
        raise ValueError("Wrong timing exercise")
    measurements = []
    for t in trial["trials"]:
        s = t["stats"]
        if (
            s["count"] != 12
            or not 0 < s["peak"] <= ledger.CAPACITY
            or not 0 < s["seconds"] < 1500
            or [r["index"] for r in t["warm"]] != [0, 3]
            or [r["index"] for r in t["records"]] != list(range(6))
            or len({r["pid"] for r in t["records"]}) != s["workers"]
            or not 0 <= max(t["repeat"]) <= 0.0001
        ):
            raise ValueError("Invalid trial")
        d = m = 0.0
        for stage in ("warm", "records"):
            for r in t[stage]:
                if r["gpu"] != gpu["status"] or len(r["frames"]) != (1 if stage == "warm" else 2):
                    raise ValueError("Unmatched hardware or workload")
                key, j = doc["probes"][r["index"]]
                base = gpu["records"][str(r["index"])]["dimer"]
                if max(ledger.discrepancy(r["frames"][0], base).values()) > 1e-4:
                    raise ValueError("Inconsistent repeat")
                zero = {}
                for uid, f in r["isolated"].items():
                    ledger.isolated(doc, uid, f)
                    zero[uid] = f["energy"]
                    if stage == "records":
                        m += f["seconds"]
                for i, value in enumerate(r["frames"]):
                    ledger.validate_frame(doc, by_key[key], (j + i) % 3, value, zero)
                    if stage == "records":
                        d += value["wall"]
        if not np.allclose([s["dimer"], s["isolated"]], [d, m], atol=1e-9, rtol=0):
            raise ValueError("Incorrect runtime accounting")
        factor = s["seconds"] / (m + d)
        measurements.append(dict(**s, dimer_s=d * factor / 12, monomer_s=m * factor / 12))
    if [x["workers"] for x in measurements] != (
        [1] if measurements[0]["peak"] > 30 * 2**30 else [1, 2]
    ):
        raise ValueError("Incomplete process sweep")
    return measurements


def budget(doc, rates):
    def estimate(counts, run):
        _, refs = ledger.sources(doc, counts)
        return 120 + 1.075 * (
            sum(len(v) for v in refs.values()) * run["monomer_s"]
            + 3 * sum(counts.values()) * run["dimer_s"]
        )

    choice = rates[0]
    if len(rates) == 2 and estimate(ledger.PARTITIONS, rates[1]) < 0.95 * estimate(
        ledger.PARTITIONS, choice
    ):
        choice = rates[1]
    for n in range(2560, 511, -64):
        groups = dict(ledger.PARTITIONS, fit=n)
        cost = estimate(groups, choice)
        if 0 < cost <= SECONDS:
            return groups, choice["workers"], cost
    raise ValueError("Calibration exceeds budget")


def approve(root, cpu, token):
    if len(cpu) != 3 or len(set(cpu)) != 3:
        raise ValueError("Need all CPU shards")
    doc = qm.manifest(root)
    stats = read(root / "records/geometry.json", ledger.GEOMETRY)
    if stats["source"] != qm.DESIGN or stats["groups"] != 512 or not 0 <= stats["rot"] < 1e-9:
        raise ValueError("Incomplete geometry check")
    by_key = {r["key"]: r for r in doc["records"]}
    g = read(root / "evidence/gpu.json", TRIAL)
    if (
        g["status"]["cards"] != 1
        or "A100" not in g["status"]["model"]
        or g["status"]["memory"] < 77 * 2**30
    ):
        raise ValueError("Wrong calibration")
    check_series(doc, g, True, by_key)
    errors = {}
    for k, stamp in enumerate(cpu, 11):
        c = read(root / f"evidence/cpu{k}.json", stamp)
        check_series(doc, c, False, by_key)
        for ix, v in c["records"].items():
            if ix in errors:
                raise ValueError("Repeated CPU input")
            errors[ix] = ledger.discrepancy(g["records"][ix]["dimer"], v["dimer"])
    if set(errors) != set(g["records"]) or set(errors) != {str(i) for i in range(6)}:
        raise ValueError("Missing matched CPU/GPU data")
    times = timing(root, doc, token, g, by_key)
    counts, workers, estimate = budget(doc, times)
    return dict(
        protocol=qm.SPEC,
        design=ledger.DESIGN,
        geometry=ledger.GEOMETRY,
        cpu=cpu,
        gpu=TRIAL,
        timing=token,
        trials=times,
        agreement=errors,
        limits=ledger.LIMITS,
        capacity=ledger.CAPACITY,
        hardware=g["status"],
        workers=workers,
        counts=counts,
        budget_s=SECONDS,
        estimate_s=estimate,
        program={
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("quantum", "capacity", "ledger", "approval", "batch")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cpu", nargs=3)
    p.add_argument("token")
    a = p.parse_args()
    dest = a.root / "evidence/plan.json"
    if dest.exists():
        raise FileExistsError(dest)
    report = approve(**vars(a))
    print({k: report[k] for k in ("counts", "workers", "agreement", "estimate_s")})
    print(write(dest, report))
