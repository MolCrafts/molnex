"""Account for this experiment's reservations using server timestamps and pod deletion."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

JOBS = (
    ("jobs", "r1cal", "job-4wrnwfg8", "FINISHED"),
    ("jobs", "r1fit", "job-2fcqzlns", "FINISHED"),
    ("cpu", "r1qm", "job-dsb4vsx2", "CANCELLED"),
    ("cpu", "r1qm2", "job-5qfwjlc8", "FINISHED"),
)


def stamp(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe(client, root, group, name, identifier, wanted, live):
    from lavas_job import lifecycle, read

    path = root / group / name
    spec = read(path.with_suffix(".yaml"))
    created = path.with_suffix(".job").read_text().strip().split("#")[-1]
    job = client.job.get(identifier)
    gpu = int(group == "jobs")
    use = job.head_spec.resources
    if not (
        job.id == created == identifier
        and job.name == spec["Name"] == "mnx22-" + name
        and job.resource_group == spec["ResourceGroup"] == ("a100-base" if gpu else "c9965-1t-base")
        and job.user_group == spec["UserGroup"] == "reproduction"
        and job.head_spec.command == spec["HeadSpec"]["Command"]
        and job.ttl_after_failed == job.ttl_after_succeeded == 1
        and (use.gpu or 0) == gpu
        and use.cpu == (12 if gpu else 96)
        and use.memory == (80 if gpu else 192)
        and job.start_time is not None
        and job.create_time <= job.start_time
    ):
        raise ValueError("Unverified Lavas request " + name)
    row = lifecycle(job)
    now = dt.datetime.now(dt.timezone.utc)
    stop = job.finish_time or now
    if not live and not (
        row["state"] == wanted
        and row["release_reported"]
        and row["pod_phases"] == ["Deleted"]
        and (wanted == "CANCELLED" or (row["success"] and job.start_time <= job.end_time <= stop))
    ):
        raise ValueError("Unconfirmed computation or reclamation for " + name)
    seconds = (stop - job.start_time).total_seconds()
    if seconds < 0:
        raise ValueError("Invalid clock")
    charged = (job.end_time - job.start_time).total_seconds() if job.end_time else None
    return dict(
        **row,
        created=job.create_time.isoformat(),
        started=job.start_time.isoformat(),
        requested_gpu=gpu,
        requested_cpu=use.cpu,
        memory_gib=use.memory,
        submission_sha256=stamp(path.with_suffix(".yaml")),
        launch_hash=stamp(path.with_suffix(".sh")),
        process_interval_s=charged,
        reservation_s=seconds,
        gpu_hours=gpu * seconds / 3600,
        cpu_hours=use.cpu * seconds / 3600,
    )


def check_order(records):
    for first, second in (("r1cal", "r1fit"), ("r1qm", "r1qm2")):
        a, b = records[first], records[second]
        if not a["release_reported"] or dt.datetime.fromisoformat(
            a["finish_utc"]
        ) > dt.datetime.fromisoformat(b["created"]):
            raise ValueError("Overlapping reservations in a single pool")


def summarize(records):
    check_order(records)
    rows = list(records.values())
    return dict(
        records=records,
        gpu_hours=sum(r["gpu_hours"] for r in rows),
        cpu_hours=sum(r["cpu_hours"] for r in rows),
        verification_cpu_hours=sum(r["cpu_hours"] for r in rows if not r["requested_gpu"]),
        gpu_reservations=sum(r["requested_gpu"] for r in rows if not r["release_reported"]),
        released=sum(r["release_reported"] for r in rows),
        success=sum(r["success"] for r in rows),
        cancelled=sum(r["state"] == "CANCELLED" for r in rows),
    )


def query(root, live):
    from lavas import LavasClient

    with LavasClient() as client:
        records = {n: observe(client, root, k, n, i, w, live) for k, n, i, w in JOBS}
    summary = summarize(records)
    file = root / "analysis" / ("resources-progress.json" if live else "resources.json")
    file.parent.mkdir(exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--live", action="store_true")
    a = cli.parse_args()
    report = query(a.root, a.live)
    for name, r in report["records"].items():
        print(
            name,
            r["id"],
            r["state"],
            r["pod_phases"],
            round(r["reservation_s"], 2),
            r["retained_seconds"],
        )
    print({k: v for k, v in report.items() if k != "records"})
