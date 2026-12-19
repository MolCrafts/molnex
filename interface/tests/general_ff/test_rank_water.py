"""Protocol checks for rigid volume derivatives, native scheduling and water plans."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def water(monkeypatch):

    pytest.importorskip("molpy")
    here = Path(__file__).resolve()
    src = here.parents[3] / "benchmarks/general_ff"
    for k in (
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
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(here.parent))
    return importlib.import_module("rank_water.series")


def test_fixed_volume_and_templates(water):
    x = np.random.default_rng(137).normal(size=(729, 3, 3))
    x += np.arange(729)[:, None, None] / 40
    reference = water.water.center(x)
    for label, scale in (("lo", 0.9999), ("base", 1.0), ("hi", 1.0001)):
        y, box = water.adjustment(x, label)
        np.testing.assert_allclose(water.water.center(y), scale * reference, rtol=0, atol=1e-12)
        np.testing.assert_allclose(x - reference, y - water.water.center(y), rtol=0, atol=1e-12)
        assert box == water.water.BOX * scale
    rot, _ = water.adjustment(x, "turnhi")

    def diff(v):
        return np.linalg.norm(v - np.roll(v, 1, axis=1), axis=2)

    np.testing.assert_allclose(diff(x), diff(rot), atol=1e-12, rtol=0)
    assert np.array_equal(x[1:], rot[1:])
    with pytest.raises(ValueError):
        water.adjustment(x[:2], "base")


def test_only_registered_schedules(water):
    main = (
        "fix bodies all rigid/nvt molecule temp 298.15 298.15 100\n"
        "dump audit all custom 4096 frames.dump\ndump oxy oxygen custom 256 oxygen.dump\n"
        "restart 8192 restart.a restart.b\nrun 65536\n"
    )
    assert water.schedule(main, 65536) == main
    assert water.schedule(main, 0).endswith("run 0\n")
    assert water.schedule(main, 64).count("custom 64") == 2
    with pytest.raises(ValueError):
        water.schedule(main, 320)
    with pytest.raises(ValueError):
        water.schedule(main.replace("298.15", "310"), 64)
    assert [len(list(water.plan(m, "pressure", 36, 4))) for m in water.MODES] == [14, 14]
    assert water.key("P", 36) == "P36-6" and water.key("S", 36) == "S36"
    for name, rank, seed in (
        ("production", 4, 1000),
        ("pressure", 4, 137),
        ("smoke", 8, 2137),
        ("production", 3, 137),
        ("pressure", 8, None),
    ):
        with pytest.raises(ValueError):
            list(water.plan("P", name, 36, rank, seed))


def test_history_alias_does_not_leak_into_high_rank(water):
    results = importlib.import_module("rank_water.results")
    checks = importlib.import_module("liquid_check.structure")
    raw = np.zeros((512, 17))
    raw[:, 1] = 298.0
    raw[:, 8:11] = np.array([-7000, -2000, 1000])
    raw[:, 3] = raw[:, 8:11].sum(1)
    data = dict(
        thermo=raw,
        counts=np.ones((128, len(checks.MID))),
        wave=np.ones((128, 3)),
        minimum=np.ones(128),
        msd=np.ones(8),
    )
    values = results.summarize([data], "P")
    assert "monopole_kcal_mol" not in values["all"]
    assert values["all"]["permanent_kcal_mol"] == pytest.approx(-7000.0 / 729)
    assert values["all"]["samples"] == 512 and values["first"]["frames"] == 64
    with pytest.raises(ValueError):
        results.summarize([data], "S")
    with pytest.raises(ValueError):
        results.summarize([data, data], "P")


def test_clean_replay_after_failed_mpi_teardown(water):
    overlap = importlib.import_module("rank_water.overlap")
    raw = [str(i * 64).encode() + b" 0" * 16 for i in range(1025)]
    finished = b"\n".join(raw)
    short = b"\n".join(raw[:905])
    assert overlap.same_rows(short, finished, True)["through"] == 904 * 64
    assert overlap.same_rows(finished, finished, True, failed_exit=True)["through"] == 65536
    with pytest.raises(ValueError):
        overlap.same_rows(finished, finished, True)
    with pytest.raises(ValueError):
        overlap.same_rows(short, finished, True, failed_exit=True)
    with pytest.raises(ValueError):
        overlap.same_rows(finished, short, True, failed_exit=True)
    with pytest.raises(ValueError):
        overlap.same_rows(finished, finished[:-1] + b"1", True, failed_exit=True)
    with pytest.raises(ValueError):
        overlap.same_rows(finished, finished + b"\nWARNING: bad", True, failed_exit=True)
