"""Validate the JSON-form Lavas manifests used here and inspect one job, read-only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Lavas Job, not the agent sandbox API. Command timeout is separately in seconds.
RETENTION_MINUTES = 1
FIELDS = ("TtlAfterSucceeded", "TtlAfterFailed")


def check(spec):
    if not isinstance(spec, dict) or {k for k in spec if k.lower().startswith("ttl")} != set(
        FIELDS
    ):
        raise ValueError(f"Specify exactly {FIELDS} in minutes")
    for k in FIELDS:
        if type(spec[k]) is not int or spec[k] != RETENTION_MINUTES:
            raise ValueError(f"{k} must be {RETENTION_MINUTES} minute for this experiment")
    return spec


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"Repeated key {k}")
        result[k] = v
    return result


def read(path):
    return check(json.loads(path.read_bytes(), object_pairs_hook=unique))


def lifecycle(job):
    """Do not classify successful computations as released on end_time alone."""
    pods = [p.phase for p in (job.pods or [])]
    end = job.end_time
    finish = job.finish_time
    state = str(job.state)
    released = bool(finish) and all(p == "Deleted" for p in pods)
    success = state in {"SUCCEEDED", "FINISHED"} and bool(end)
    return {
        "id": job.id,
        "name": job.name,
        "state": state,
        "pod_phases": pods,
        "end_utc": end.isoformat() if end else None,
        "finish_utc": finish.isoformat() if finish else None,
        "retained_seconds": (finish - end).total_seconds() if end and finish else None,
        "success": success,
        "release_reported": released,
        "ttl_success_minutes": job.ttl_after_succeeded,
        "ttl_failure_minutes": job.ttl_after_failed,
    }


def inspect(spec, job_id):
    from lavas import LavasClient

    with LavasClient() as client:
        job = client.job.get(job_id)
        if (job.id, job.name, job.resource_group, job.user_group, job.head_spec.command) != (
            job_id,
            spec["Name"],
            spec["ResourceGroup"],
            spec["UserGroup"],
            spec["HeadSpec"]["Command"],
        ):
            raise ValueError("Different job or command")
        item = lifecycle(job)
        current = client.resource_group.allocation(
            user_group=job.user_group, resource_group=job.resource_group
        )
        # User quota includes other jobs. It is a separate cross-check.
        if current.user_quota_used is not None:
            item["user_gpu_count"] = current.user_quota_used.resources.gpu
            item["quota_observed_epoch"] = current.observed_at
        print(json.dumps(item, indent=2))
        if (job.ttl_after_succeeded, job.ttl_after_failed) != tuple(spec[k] for k in FIELDS):
            raise ValueError("Different retention on the server")
        return item["release_reported"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--inspect", help="Optional Lavas job ID. Exit 2 until release is reported.")
    a = p.parse_args()
    spec = read(a.manifest)
    if a.inspect:
        if not inspect(spec, a.inspect):
            raise SystemExit(2)
    else:
        print(f"{spec['Name']} retention after success and failure = {RETENTION_MINUTES} min")


if __name__ == "__main__":
    main()
