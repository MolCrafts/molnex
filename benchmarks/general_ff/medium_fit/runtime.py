"""Report measured startup, training, restart and accelerator use without opening any labels."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from fixed_fit.contract import digest, read, require, save


def usage(folder, name, first=None, last=None):
    log = folder / "jobs" / (name + ".log")
    trace = folder / "jobs" / (name + ".csv")
    status = folder / "jobs" / (name + ".final.json")
    info = read(status)
    require(
        info["success"]
        and info["state"] == "FINISHED"
        and info["pod_phases"] == ["Deleted"]
        and info["release_reported"]
        and info["ttl_success_minutes"] == info["ttl_failure_minutes"] == 1
        and info["retained_seconds"] >= 0,
        "Unverified resource release",
    )
    lines = log.read_text().splitlines()
    start, end = [
        datetime.strptime(s, "%a %b %d %H:%M:%S UTC %Y").replace(tzinfo=timezone.utc).timestamp()
        for s in (lines[0], lines[-1])
    ]
    stamps = []
    values = []
    with trace.open() as fp:
        rows = csv.reader(fp)
        next(rows)
        for row in rows:
            require(len(row) == 7, "Invalid GPU sample")
            t = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=timezone(timedelta(hours=8))
            )
            stamps.append(t.timestamp())
            values.append([float(v) for v in row[1:]])
    t = np.array(stamps)
    data = np.array(values)
    require(
        len(t) > 5
        and np.isfinite(data).all()
        and (np.diff(t) > 0).all()
        and start - 2 <= t[0] <= t[-1] <= end + 2
        and (data[:, 3] == 81920).all()
        and np.all((data[:, :2] >= 0) & (data[:, :2] <= 100)),
        "Different board or inconsistent times",
    )

    def sample(rows):
        util, mem, used, total, power, temp = rows.T
        return dict(
            count=len(util),
            load=float(util.mean()),
            median=float(np.median(util)),
            memory_load=float(mem.mean()),
            low_pct=float(100 * np.mean(util < 50)),
            peak_MiB=int(used.max()),
            mean_W=float(power.mean()),
            peak_C=float(temp.max()),
        )

    result = dict(
        id=info["id"],
        ttl_minutes=info["ttl_success_minutes"],
        retained=info["retained_seconds"],
        job_s=end - start,
        measured=sample(data),
        receipts={k.name: digest(k) for k in [log, trace, status]},
    )
    if first is not None and last is not None:
        a = first.stat().st_mtime
        b = last.stat().st_mtime
        require(start <= a < b <= end + 2, "Snapshot timestamps changed")
        mask = (t >= a) & (t <= b)
        require(mask.sum() >= 5, "Not enough samples between snapshots")
        result.update(
            active=sample(data[mask]),
            pre_first_s=a - start,
            checkpoint_span_s=b - a,
            first_epoch_s=a,
            last_epoch_s=b,
        )
    return result


def summarize(folder, trial, production):
    ev = folder / "evidence"
    out = folder / "results"
    auth = read(ev / "approval.json")
    h = read(ev / "calibration.json")
    resume = read(ev / "recovery.json")
    hist = read(out / "history.json")
    task = h["config"]["task"]
    logs = hist["history"]
    cap = h["config"]["capacity"]
    require(
        auth["decision"] == "GO"
        and auth["config"] == h["config"]
        and resume["calibration"] == digest(ev / "calibration.json")
        and resume["start"] == 128
        and resume["stop"] == 192
        and task["steps"] == 8192
        and task["report"] == 256
        and [x["step"] for x in logs] == list(range(256, 8193, 256))
        and h["rejected_partial"]
        and all(z["graphs"] == 1 and z["breaks"] == 0 for z in h["explain"].values()),
        "Incomplete calendar",
    )
    tests = {}
    for row in h["trials"]:
        v = row["buckets"]["fit"]
        tests[str(row["cap"])] = dict(
            units_s=v["units_s"],
            peak=row["peak"],
            reserved=row["reserved"],
            parity={k: r for k, r in row["parity"].items() if isinstance(r, float)},
        )
    require(
        cap
        == min(
            int(k)
            for k, v in tests.items()
            if v["units_s"] >= 0.93 * max(a["units_s"] for a in tests.values())
        ),
        "Unmatched capacity",
    )
    ready = usage(folder, trial)
    performance = usage(folder, production, out / "state-256.pt", out / "state-8192.pt")
    intervals = [r["seconds"] / r["updates"] for r in logs[1:]]
    return dict(
        profile=task["profile"],
        name=task["name"],
        inputs=task["inputs"],
        calibration=ready,
        formal=performance,
        tests=tests,
        batch=cap,
        arms=task["arms"],
        steps=task["steps"],
        models=len(task["arms"]),
        tiny=task["tiny"],
        full_graph=h["explain"],
        seed=task["seed"],
        peak_bytes=hist["memory_bytes"],
        median_step_ms=float(np.median(intervals) * 1000),
        median_units_s=float(np.median([r["units_s"] for r in logs[1:]])),
        run_history=digest(out / "history.json"),
        readiness=digest(ev / "readiness.json"),
        restart={k: resume[k] for k in ("start", "stop", "optimizer_state_error", "score_error")},
        program=digest(Path(__file__)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--trial", default="cal1")
    p.add_argument("--formal", default="fit1")
    a = p.parse_args()
    report = summarize(a.root, a.trial, a.formal)
    print(report["formal"], report["median_step_ms"])
    print(save(a.root / "records/runtime.json", report))
