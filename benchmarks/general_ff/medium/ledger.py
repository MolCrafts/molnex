"""Collect this run's own CPU and GPU jobs with the authenticated Lavas client, read only."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
from pathlib import Path

from lavas_job import lifecycle, read


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def facts(root, log, tag):
    """Validate a result against its own completion marker, including missing server end times."""
    if tag == "mcal":
        return "declined" if "No tiny-set improvement on each trainable output" in log else None
    if tag == "mcal2":
        rev = json.loads((root / "calibration/b8m2/review.json").read_bytes())
        if rev["decision"] == "GO" and ("calibrated " + rev["key"]) in log:
            return "approved"
    if tag.startswith(("mfit", "mresume")):
        file = root / "runs/b8m2/complete.json"
        if file.exists():
            raw = json.loads(file.read_text())
            if raw["step"] == 36920 and ("complete 36920 " + raw["weights_sha256"]) in log:
                return "trained"
    if tag.startswith("mlow"):
        file = root / "stream" / tag / "summary.json"
        if file.exists() and "bounded comparison complete" in log:
            return "measured"
    if tag.startswith("qmref") and re.search(r"^complete 736 ", log, flags=re.MULTILINE):
        return "references"
    if tag.startswith("wide") and re.search(r"^source only 643430 ", log, flags=re.MULTILINE):
        return "coverage"
    if tag.startswith("wide") and "PermissionError:" in log and "/mbis-0/mbis_0.h5" in log:
        return "source_unavailable"
    return None


def local_coverage(root):
    """A CPU data-access failure may be recovered in the authorized local workspace."""
    out = root / "coverage"
    log = root / "logs/broad.log"
    if not (out / "report.json").is_file() or not log.is_file():
        return None
    if not re.search(r"^source only 643430 ", log.read_text(), flags=re.MULTILINE):
        return None
    report = json.loads((out / "report.json").read_bytes())
    manifest = json.loads((out / "manifest.json").read_bytes())
    frozen = json.loads((root / "analysis/frozen.json").read_bytes())
    if (
        report["manifest"] != checksum(out / "manifest.json")
        or manifest["model"] != frozen["source"]
        or manifest["code"] != checksum(Path(__file__).with_name("broad.py"))
        or set(manifest["parts"]) != {str(k) for k in range(8)}
        or any(checksum(out / f"{k}.npz") != h for k, h in manifest["parts"].items())
        or report["groups"]["all"]["n"] != 643430
    ):
        raise ValueError("Local coverage differs from the frozen model or reference catalogue")
    return dict(
        execution="workspace CPU",
        gpu=0,
        n=643430,
        log=checksum(log),
        report=checksum(out / "report.json"),
    )


def evidence(client, root, path, creator):
    spec = read(path.with_suffix(".yaml"))
    tag = path.stem
    match = re.fullmatch(r"Successfully create Job #(job-[a-z0-9]+)\s*", path.read_text())
    if not match:
        raise ValueError(path)
    job = client.job.get(match[1])
    cpu = path.parent.name == "cpu"
    gpu = 0 if cpu else 1
    pool = "c9965-1t-base" if cpu else "a100-base"
    requirements = spec["HeadSpec"]["Resources"]
    assigned = job.head_spec.resources
    if (
        job.id != match[1]
        or job.name != spec["Name"]
        or job.name != "mnx18-" + tag
        or job.creator != creator
        or job.user_group != "reproduction"
        or job.head_spec.command != spec["HeadSpec"]["Command"]
        or job.resource_group != pool
        or spec["ResourceGroup"] != pool
        or (assigned.gpu or 0) != gpu
        or requirements.get("Gpu", 0) != gpu
        or job.worker_spec is not None
        or requirements["Cpu"] != assigned.cpu
        or requirements["Memory"] != assigned.memory
        or job.ttl_after_failed != 1
        or job.ttl_after_succeeded != 1
    ):
        raise ValueError("Server job differs from the reviewed resource request")
    row = lifecycle(job)
    log = path.with_suffix(".log")
    text = log.read_text() if log.is_file() else ""
    marker = facts(root, text, tag)
    start = job.start_time
    end = job.end_time
    via = "Lavas" if end else None
    if end is None and marker and marker != "declined":
        stamp = text.strip().splitlines()[-1]
        try:
            end = dt.datetime.strptime(stamp, "%a %b %d %H:%M:%S UTC %Y").replace(
                tzinfo=dt.timezone.utc
            )
            via = "UTC process completion marker"
        except ValueError:
            pass
    finish = job.finish_time
    active = (end - start).total_seconds() if start and end else None
    retained = (finish - end).total_seconds() if end and finish else None
    if active is not None and active < 0 or retained is not None and retained < -1:
        raise ValueError("Invalid lifecycle time ordering")
    verified = row["release_reported"] and row["pod_phases"] == ["Deleted"]
    return dict(
        tag=tag,
        id=job.id,
        state=str(job.state),
        status=marker,
        pool=pool,
        cpu=assigned.cpu,
        gpu=gpu,
        memory_gib=assigned.memory,
        start=start.isoformat() if start else None,
        server_end=row["end_utc"],
        end=end.isoformat() if end else None,
        source=via,
        finish=row["finish_utc"],
        execution_seconds=active,
        retained_seconds=retained,
        retention_minutes=[row["ttl_success_minutes"], row["ttl_failure_minutes"]],
        pods=row["pod_phases"],
        released=verified,
        log_sha256=checksum(log) if log.is_file() else None,
        manifest=checksum(path.with_suffix(".sha256")),
        manually_released=path.with_suffix(".release-evidence.json").is_file(),
    )


def audit(client, root, *, partial=False):
    creator = client.whoami().username
    paths = [p for folder in ("cpu", "jobs") for p in (root / folder).glob("*.job")]
    records = sorted(
        (evidence(client, root, p, creator) for p in paths), key=lambda r: r["start"] or "z"
    )
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate or missing jobs")
    gpu = [r for r in records if r["gpu"]]
    for old, new in zip(gpu, gpu[1:], strict=False):
        if (
            not old["finish"]
            or not new["start"]
            or dt.datetime.fromisoformat(old["finish"]) > dt.datetime.fromisoformat(new["start"])
        ):
            raise ValueError("Overlapping accelerator leases")
    clean = all(r["released"] for r in records)
    statuses = {r["status"] for r in records}
    local = local_coverage(root) if "coverage" not in statuses else None
    if not partial and (
        not clean
        or not {"declined", "approved", "trained", "measured", "references"} <= statuses
        or ("coverage" not in statuses and local is None)
    ):
        raise ValueError("Missing completion or resource release evidence")

    def hours(key):
        return sum((r[key] or 0) * r["gpu"] for r in records) / 3600

    return dict(
        released=clean,
        jobs=records,
        local_coverage=local,
        peak_gpus=1,
        execution_gpu_hours=hours("execution_seconds"),
        retained_gpu_hours=hours("retained_seconds"),
        gpu_hours=sum(
            (
                dt.datetime.fromisoformat(r["finish"]) - dt.datetime.fromisoformat(r["start"])
            ).total_seconds()
            for r in gpu
            if r["start"] and r["finish"]
        )
        / 3600,
        cpu_only_hours=sum(
            (r["execution_seconds"] or 0) * r["cpu"] for r in records if not r["gpu"]
        )
        / 3600,
        utc=dt.datetime.now(dt.timezone.utc).isoformat(),
    )


if __name__ == "__main__":
    from lavas import LavasClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    with LavasClient() as client:
        data = audit(client, args.root, partial=args.partial)
    destination = (
        args.root / "analysis" / ("resources-progress.json" if args.partial else "resources.json")
    )
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for job in data["jobs"]:
        print(job["tag"], job["state"], job["status"], job["retained_seconds"], job["released"])
    print(data["released"], data["gpu_hours"])
