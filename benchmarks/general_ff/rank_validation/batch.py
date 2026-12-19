"""Run a sealed supplement, emitting only QC diagnostics until the release is frozen."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from rank_validation import quantum as qm
from rigid_force.references import digest, read, write


def pilot(root, token, cpu, gpu):
    a = read(root / "evidence/cpu.json", cpu)
    b = read(root / "evidence/gpu.json", gpu)
    design = read(root / "records/design.json", token)
    if (
        digest(root / "evidence/spec.md") != qm.SPEC
        or a["gpu"]
        or not b["gpu"]
        or b["cpu"] != cpu
        or a["program"] != b["program"]
        or b["program"] != digest(Path(qm.__file__))
        or design["spec"] != qm.SPEC
        or a["input"] != token
        or b["input"] != token
        or not 0 < b["seconds"] < 600
    ):
        raise ValueError("Pilot source or software discrepancy")
    probes = design["probes"]
    by = {p["key"]: p for p in design["records"]}
    if (
        len(probes) != 6
        or len(by) != 512
        or b["reference"] != a["reference"]
        or b["reference"] != qm.BASE
    ):
        raise ValueError("Different design")
    comparisons = []
    for (key, j), u, v in zip(probes, a["records"], b["records"], strict=True):
        if (key, j) != (u["key"], u["pose"]):
            raise ValueError("Wrong diagnostic frame")
        for r in (u, v):
            qm.assess(r, by[key]["basis"])
        comparisons.append(qm.agreement(u, v))
    if comparisons != b["diagnostics"]:
        raise ValueError("Calibration discrepancy")
    report = dict(
        spec=qm.SPEC,
        input=token,
        program=digest(Path(__file__)),
        solver=a["program"],
        cpu=cpu,
        gpu=gpu,
        hardware=b["status"],
        seconds=b["seconds"],
        limits=qm.LIMITS,
        discrepancy={k: max(r[k] for r in comparisons) for k in ("energy", "force")},
    )
    return report, b


def check(p, index, solver, record):
    if (
        record["input"] != solver.token
        or record["program"] != solver.code
        or record["position"] != index
        or record["pair"] != p["pair"]
        or record["key"] != p["key"]
        or len(record["values"]) != 3
    ):
        raise ValueError("Inconsistent pair file")
    for j, r in enumerate(record["values"]):
        pose = p["poses"][j]
        if (
            r["orientation"] != [pose["a"], pose["b"]]
            or r["pose"] != j
            or p["key"] != r["key"]
            or p["pair"] != r["pair"]
            or abs(qm.assess(r, p["basis"]) - r["translation"]) > 1e-12
        ):
            raise ValueError("Unsupported frame identity")


def run(root, stamp):
    t = time.monotonic()
    plan = read(root / "evidence/plan.json", stamp)
    verified, trial = pilot(root, plan["input"], plan["cpu"], plan["gpu"])
    if verified != plan:
        raise ValueError("Changed pilot")
    manifest = root / "qm/manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    worker = qm.Solver(root, plan["input"], True)
    if worker.info != plan["hardware"]:
        raise ValueError("Inconsistent environment")
    probes = {(r["key"], r["pose"]): r for r in trial["records"]}
    repeats = []
    records = {}
    used = 0
    for i, p in enumerate(worker.design["records"]):
        path = root / "qm" / (p["key"] + ".json")
        if path.exists():
            sha = digest(path)
            used += 1
        else:
            raw = dict(
                input=worker.token,
                program=worker.code,
                position=i,
                pair=p["pair"],
                key=p["key"],
                values=[worker.frame(p["key"], j) for j in range(3)],
            )
            check(p, i, worker, raw)
            sha = write(path, raw)
        data = read(path, sha)
        check(p, i, worker, data)
        values = data["values"]
        for row in values:
            key = (row["key"], row["pose"])
            if key in probes:
                repeats.append(qm.agreement(row, probes[key]))
        records[p["key"]] = dict(
            file=sha,
            peak=max(r["pool"] for r in values),
            cycles=max(r["cycles"] for r in values),
            net=max(r["translation"] for r in values),
            charge=max(r["electron_error"] for r in values),
            restarts=sum(r["initial"] == "default" for r in values),
        )
        if (i + 1) % 8 == 0 or i == 3:
            if i == 3:
                for j, v in enumerate(worker.design["records"][:4]):
                    x = read(root / "qm" / (v["key"] + ".json"), records[v["key"]]["file"])
                    check(v, j, worker, x)
            print(
                i + 1,
                round(time.monotonic() - t, 3),
                used,
                max(r["cycles"] for r in records.values()),
                flush=True,
            )
            gc.collect()
    if len(records) != 512 or len(repeats) != 6:
        raise ValueError("Incomplete panel")
    print(
        write(
            manifest,
            dict(
                design=worker.token,
                plan=stamp,
                source=plan["program"],
                total=1536,
                records=records,
                seconds=time.monotonic() - t,
                reused=used,
                pilot=max(r["force"] for r in repeats),
                repeats=repeats,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--approve", nargs=3)
    op.add_argument("--batch")
    a = p.parse_args()
    if a.batch:
        run(a.root, a.batch)
    else:
        path = a.root / "evidence/plan.json"
        if path.exists():
            raise FileExistsError(path)
        state, _ = pilot(a.root, *a.approve)
        print(state["discrepancy"], state["seconds"], write(path, state))
