"""Independent velocity repetitions with prespecified pressure and structure checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response.common import digest, read, require, save

GAS = "2ebb2d4275f70ac7690c6ef22c280f49faafe627df89777cd53e5d9ec18122fe"
FIT = "c6a9e25f8bb9b52e7cf14c21d0d43a35c29cfb6c7244b0c09fc5f08034a949e3"
PROGRAM = "53cf8c521a494541ef51d8488f58a8c5b0a2e4cb75e25afad827f0b0eeeb86e5"
PLAN = "3c15d0ca9131fef85babce9d9d600c352b4f8f47442ebec26d43c253764e7b4b"
ARMS = ("ref", "trial")
LABELS = (
    "pressure_atm",
    "temperature_K",
    "potential_kcal_mol",
    "hvap_kcal_mol",
    "peak_A",
    "height",
    "neighbors_3_3",
    "oxygen_msd_4ps_A2",
    "Smin",
    "Tmax_K",
    "minimum_A",
    "far_rms",
)


def arm(root, mode, origin, seed, steps, role):
    branch = read(root / "records/projection.json", FIT)["models"][mode]
    stage = "dev1" if steps == 16384 else "check"
    path = root / "runs" / f"{stage}-{mode}-{origin}-{seed}-{role}" / "receipt.json"
    row = read(path)
    m = row["summary"]
    pre = read(root / "runs" / ("pre2-" + mode) / "passed.json")
    require(
        row["program"] == pre["program"]
        and row["program"].startswith(PROGRAM)
        and row["case"] == dict(steps=steps, seed=seed, mode=mode, grid=36, ranks=4)
        and row["calibration"] == FIT
        and row["scale"] == 1
        and row["strength"] == (0 if role == "ref" else branch["strength"])
        and row["files"]["system.table"] == branch["table" if role == "trial" else "parent"]
        and m["samples"] == steps // 128
        and len(m["blocks_atm"]) == steps // 8192
        and abs(np.mean(m["blocks_atm"]) - m["pressure_atm"]) < 1e-8,
        "Unexpected protocol",
    )
    return dict(sha=digest(path), files=row["files"], measurements=m, engine=row["engine"])


def paired(root, mode, origin, seed, n):
    a, b = [arm(root, mode, origin, seed, n, k) for k in ARMS]
    require(
        a["engine"] == b["engine"]
        and all(
            a["files"][k] == b["files"][k]
            for k in ("system.data", "system.prm", "system.key", "system.in")
        ),
        "Unpaired starts",
    )
    return dict(
        seed=seed,
        origin=origin,
        receipts=[a["sha"], b["sha"]],
        **{k: [v["measurements"][k] for v in (a, b)] for k in (*LABELS, "blocks_atm")},
    )


def lock(root, mode):
    plan = root / "evidence/confirm.md"
    require(digest(plan) == PLAN, "Changed trial plan")
    gas = read(root / "records/gas.json", GAS)["modes"][mode]
    pair = paired(root, mode, 137, 137, 16384)
    a, b = pair["pressure_atm"]
    require(abs(b - 1) < abs(a - 1), "Development pressure")
    require(
        all(
            item[k][1] < item[k][0]
            for k in ("mae", "rmse")
            for item in (gas["des"]["all"], gas["triples"]["all"]["total"])
        ),
        "Gas regression",
    )
    proof = dict(
        program=digest(__file__),
        fit=FIT,
        gas=GAS,
        plan=PLAN,
        mode=mode,
        development=pair,
        runs=[(137 + i * 1000, 7301 + i) for i in range(3)],
        runners={k: digest(root / "evidence" / k) for k in ("confirm.sh", "arms.sh", "run.sh")},
    )
    print(a, b, save(root / f"records/lock-{mode}.json", proof))


def score(root, mode):
    seed = root / f"records/lock-{mode}.json"
    proof = read(seed)
    require(
        proof["program"] == digest(__file__)
        and proof["plan"] == PLAN
        and all(digest(root / "evidence" / k) == h for k, h in proof["runners"].items())
        and proof["development"] == paired(root, mode, 137, 137, 16384),
        "Unverified lock",
    )
    runs = [paired(root, mode, i, s, 65536) for i, s in proof["runs"]]
    means = {k: np.mean([r[k] for r in runs], axis=0).tolist() for k in LABELS}
    a, b = means["pressure_atm"]
    wins = sum(abs(r["pressure_atm"][1] - 1) < abs(r["pressure_atm"][0] - 1) for r in runs)

    def shift(k):
        x, y = means[k]
        return abs(y / x - 1)

    good = dict(
        direction=wins >= 2,
        pressure=abs(b - 1) <= 0.5 * abs(a - 1),
        temperature=all(abs(c - 298.15) < 3 for r in runs for c in r["temperature_K"]),
        neighbors=shift("neighbors_3_3") < 0.10,
        height=shift("height") < 0.15,
        peak=abs(means["peak_A"][0] - means["peak_A"][1]) < 0.1,
    )
    data = dict(
        lock=digest(seed),
        mode=mode,
        arms=ARMS,
        runs=runs,
        mean=means,
        checks=good,
        passed=all(good.values()),
        improved=wins,
        pressure_change=b - a,
        pressure_seed_sd=np.std([r["pressure_atm"] for r in runs], axis=0, ddof=1).tolist(),
    )
    print(means, good, save(root / f"records/confirmation-{mode}.json", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("S", "P"))
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    (score if a.score else lock)(a.root, a.mode)
