"""Regression tests for the lifetime of general-ff allocations."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from lavas_job import FIELDS, check, lifecycle, read


def test_retention_units(tmp_path):
    good = dict.fromkeys(FIELDS, 1)
    spec = {"HeadSpec": {"Command": "timeout 18000 bash train.sh"}, **good}
    path = tmp_path / "train.yaml"
    path.write_text(json.dumps(spec))
    assert read(path) == spec
    for k in FIELDS:
        for value in (86400, 60, 0, None, "1", 1.0, True, -1):
            with pytest.raises(ValueError, match=k):
                check({**spec, k: value})
        with pytest.raises(ValueError):
            check({f: v for f, v in spec.items() if f != k})
    with pytest.raises(ValueError):
        check({**spec, "TTLSecondsAfterFinished": 1})
    path.write_text('{"TtlAfterFailed":86400,"TtlAfterFailed":1,"TtlAfterSucceeded":1}')
    with pytest.raises(ValueError, match="Repeated"):
        read(path)


def test_end_is_not_release():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    job = SimpleNamespace(
        id="id",
        name="test",
        state="SUCCEEDED",
        end_time=now,
        finish_time=None,
        pods=[SimpleNamespace(phase="Running")],
        ttl_after_succeeded=1,
        ttl_after_failed=1,
    )
    assert lifecycle(job)["success"]
    assert not lifecycle(job)["release_reported"]
    job.finish_time = now + timedelta(seconds=62)
    assert not lifecycle(job)["release_reported"]
    job.pods[0].phase = "Deleted"
    job.state = "FINISHED"
    assert lifecycle(job)["release_reported"] and lifecycle(job)["success"]
    assert lifecycle(job)["retained_seconds"] == 62
    job.state = "CANCELLED"
    assert lifecycle(job)["release_reported"] and not lifecycle(job)["success"]
