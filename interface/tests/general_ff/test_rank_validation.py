"""Invariants of the locked fresh contact comparison, using synthetic arrays only."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):

    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for name in (
        "scaling",
        "routed",
        "interactions",
        "amoeba",
        "transfer",
        "response",
        "penetration",
        "periodic",
        "matched",
        "medium",
        "",
    ):
        monkeypatch.syspath_prepend(str(src / name))
    return importlib.import_module


def test_vector_norm_precedes_pair_averaging(api):
    module = api("rank_validation.metrics")
    f = np.asarray([[[3.0, 4.0, 0.0], [-3.0, -4.0, 0.0], [0.0, 0.0, 0.0]]])
    e = np.asarray([[-1.0, 1.0, 0.0]])
    data = dict(energy=e, force=f, k=0.0 * e, f_k=0.0 * f)
    err = module.errors(data, ("k",))["k"]
    np.testing.assert_allclose(err.mean(1), [[2.0 / 3.0, 10.0 / 3.0]])
    for change in (
        dict(k=e[:, :2]),
        dict(f_k=np.full_like(f, np.nan)),
        dict(f_k=f[0]),
        dict(energy=e[:, :1]),
    ):
        with pytest.raises(ValueError):
            module.errors(dict(data, **change), ("k",))


def test_matched_intervals_and_shared_endpoints(api):
    metrics = api("rank_validation.metrics")
    names = [(k, j) for k in range(4) for j in range(k, 4)]
    ref = np.arange(len(names) * 2, dtype=float).reshape(-1, 2)
    arm = ref + np.array([-1.0, 2.0])
    item = metrics.compare({"a": arm, "b": ref}, names, sensitivity=True, contrasts=(("a", "b"),))[
        "a-b"
    ]
    assert item["mean"] == [-1.0, 2.0] and item["better"] == [1.0, 0.0]
    for k in ("pairs", "endpoints"):
        assert not item[k]["both"]
        np.testing.assert_allclose(item[k]["lower"], [-1.0, 2.0])
        np.testing.assert_allclose(item[k]["upper"], [-1.0, 2.0])
    assert metrics.PRIMARY == ("p60r2", "p30r0")


def test_disjoint_splits_and_shards(api):
    module = api("rank_validation.native")
    rows = []
    for j, (tag, count) in enumerate(
        zip(("P", "S", "halogen", "light"), (128, 96, 96, 192), strict=True)
    ):
        for _ in range(count):
            i = len(rows)
            rows.append(
                dict(
                    number=i,
                    pair=str(i),
                    probe=i < 6,
                    category=tag,
                    seen=int(i >= 128) + int(i >= 320),
                    diameter=i % 6,
                    farthest=10 + j,
                )
            )
    subsets = list(api("rank_validation.metrics").subsets(rows))
    assert len(subsets) == 32
    cover = sum([module.layout(rows, k, 8) for k in range(8)], [])
    assert sorted(cover) == list(range(512))
    with pytest.raises(ValueError):
        list(api("rank_validation.metrics").subsets(rows[:-1]))
    with pytest.raises(ValueError):
        module.layout(rows, 8, 8)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("net", 0.002001),
        ("cycles", 81),
        ("charge", 1.01e-7),
        ("cycles", 0),
        ("net", float("nan")),
        ("file", "x"),
    ],
)
def test_no_invalid_certificates(api, field, value):
    guard = api("rank_validation.audit")
    keys = [f"{j:064x}" for j in range(512)]
    plan = dict(input=guard.panel.DESIGN, program="example", limits=guard.LIMITS, discrepancy={})
    item = dict(cycles=8, charge=1.0e-10, net=1.0e-6, restarts=0, peak=120, file="f" * 64)
    details = {k: item for k in keys}
    manifest = dict(
        design=guard.panel.DESIGN,
        plan=guard.PLAN,
        source="example",
        total=1536,
        records=details,
        repeats=[dict(force=0.0, energy=0.0) for _ in range(6)],
        reused=0,
        seconds=10.0,
        pilot=0.0,
    )
    assert guard.validate(manifest, plan, keys)["pairs"] == 512
    details[keys[-1]] = dict(item, **{field: value})
    with pytest.raises(ValueError):
        guard.validate(manifest, plan, keys)


def test_protect_targets_and_warm_start(api):
    check = api("rank_fit.preflight").changed
    a = {k: np.zeros((3, 3)) for k in ("cp", "pol", "cp_force", "pol_force", "y", "force", "start")}
    a["domain"] = np.asarray([True, False, True])
    b = {k: v.copy() for k, v in a.items()}
    for k in ("cp", "pol", "cp_force", "pol_force"):
        b[k][0] = 1
    assert len(check(a, b)) == 4
    for k in ("y", "force", "start", "pol_force"):
        damaged = b[k].copy()
        damaged[1] = 1
        with pytest.raises(ValueError):
            check(a, dict(b, **{k: damaged}))
