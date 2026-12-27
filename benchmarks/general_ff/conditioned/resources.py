"""Verify the submitted calibration, adaptation and CPU reference jobs by ID."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

from lavas_job import lifecycle
from lavas_job import read as job_request
from medium.ledger import checksum as digest


def read(path):
    return json.loads(path.read_bytes())


KINDS = {
    "gcal": ("jobs", "a100-base", 12, 80, 1),
    "gfit": ("jobs", "a100-base", 12, 80, 1),
    "gqm": ("cpu", "c9965-1t-base", 96, 192, 0),
}


def ready(tag, root, log):
    if tag == "gcal":
        review = read(root / "calibration/b8mg/review.json")
        return review["decision"] == "GO" and "calibrated " + review["key"] in log
    if tag == "gfit":
        path = root / "runs/b8mg/complete.json"
        return path.exists() and ("complete 18460 " + read(path)["weights_sha256"]) in log
    if tag == "gqm":
        return bool(re.search(r"^complete 528 ", log, re.MULTILINE))
    return False


def check(client, user, root, tag):
    folder, pool, cores, memory, cards = KINDS[tag]
    path = root / folder / tag
    ref = re.fullmatch(
        r"Successfully create Job #(job-[a-z0-9]+)\s*", path.with_suffix(".job").read_text()
    )
    if not ref:
        raise ValueError("Unknown job id")
    j = client.job.get(ref[1])
    cfg = job_request(path.with_suffix(".yaml"))
    resources = cfg["HeadSpec"]["Resources"]
    used = j.head_spec.resources
    expected = (cores, memory, cards)
    if not (
        j.id == ref[1]
        and j.creator == user
        and j.name == cfg["Name"] == "mnx19-" + tag
        and j.user_group == cfg["UserGroup"] == "reproduction"
        and j.resource_group == cfg["ResourceGroup"] == pool
        and not j.worker_spec
        and j.head_spec.command == cfg["HeadSpec"]["Command"]
        and j.ttl_after_succeeded == j.ttl_after_failed == 1
        and (used.cpu, used.memory, used.gpu or 0)
        == expected
        == (resources["Cpu"], resources["Memory"], resources.get("Gpu", 0))
    ):
        raise ValueError("Stale resource allocation for " + tag)
    row = lifecycle(j)
    logfile = path.with_suffix(".log")
    log = logfile.read_text() if logfile.exists() else ""
    completed = ready(tag, root, log)
    end = j.end_time
    timing = "server"
    if completed and not end and j.finish_time:
        end = dt.datetime.strptime(
            log.strip().splitlines()[-1], "%a %b %d %H:%M:%S UTC %Y"
        ).replace(tzinfo=dt.timezone.utc)
        timing = "process"
    done = bool(
        completed
        and row["state"] == "FINISHED"
        and row["pod_phases"] == ["Deleted"]
        and row["release_reported"]
        and end
        and j.finish_time
    )
    if done and not j.start_time <= end <= j.finish_time:
        raise ValueError("Invalid chronology")
    return dict(
        tag=tag,
        id=j.id,
        state=row["state"],
        pool=pool,
        cpu=cores,
        ram_gib=memory,
        gpu=cards,
        ttl_minutes=[1, 1],
        start=j.start_time.isoformat() if j.start_time else None,
        end=end.isoformat() if end else None,
        finish=row["finish_utc"],
        end_source=timing,
        retained_seconds=(j.finish_time - end).total_seconds() if end and j.finish_time else None,
        execution_seconds=(end - j.start_time).total_seconds() if end else None,
        phase=row["pod_phases"],
        verified=done,
        log=digest(logfile) if logfile.exists() else None,
    )


def verify(client, root, partial):
    user = client.whoami().username
    files = {p.stem for d in ("jobs", "cpu") for p in (root / d).glob("*.job")}
    if files != set(KINDS):
        raise ValueError("Extra or missing resource request")
    rows = {tag: check(client, user, root, tag) for tag in KINDS}
    if len({r["id"] for r in rows.values()}) != len(rows):
        raise ValueError("Duplicated job")
    done = all(r["verified"] for r in rows.values())
    if (
        not rows["gcal"]["verified"]
        or not rows["gfit"]["start"]
        or dt.datetime.fromisoformat(rows["gcal"]["finish"])
        > dt.datetime.fromisoformat(rows["gfit"]["start"])
    ):
        raise ValueError("Unverified calibration or simultaneous use of two GPUs")
    if not partial and not done:
        raise ValueError("At least one job is still outstanding")
    devices = [r for r in rows.values() if r["gpu"]]

    def hours(group):
        return (
            sum(r["execution_seconds"] + r["retained_seconds"] for r in group) / 3600
            if all(r["verified"] for r in group)
            else None
        )

    prior = read(root / "prior/analysis/resources.json")
    if not prior["released"]:
        raise ValueError("Earlier jobs remain active")
    h = hours(devices)
    return dict(
        utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        jobs=rows,
        all_deleted=done,
        peak_gpu=1,
        gpu_hours=h,
        cpu_job_core_hours=hours([rows["gqm"]]) * rows["gqm"]["cpu"]
        if rows["gqm"]["verified"]
        else None,
        base_gpu_hours=prior["gpu_hours"],
        cumulative_gpu_hours=prior["gpu_hours"] + h if h else None,
    )


if __name__ == "__main__":
    from lavas import LavasClient

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    with LavasClient() as client:
        report = verify(client, a.root, a.partial)
    out = a.root / "analysis" / ("usage-progress.json" if a.partial else "usage.json")
    out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    for k, v in report["jobs"].items():
        print(k, v["state"], v["phase"], v["retained_seconds"])
    print(report["gpu_hours"], report["cumulative_gpu_hours"])
