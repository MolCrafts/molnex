"""Check ranking, version isolation and paired uncertainty before any new score."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def transfer(monkeypatch):
    pytest.importorskip("torch")

    pytest.importorskip("molpy")
    path = Path(__file__).resolve()
    src = path.parents[3] / "benchmarks/general_ff"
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
    monkeypatch.syspath_prepend(str(path.parent))
    return [importlib.import_module("medium_fit." + k) for k in ("replay", "preflight", "confirm")]


def test_ties_and_control_exclusion(transfer):
    m, _, _ = transfer
    rows = {k: dict(step=512, score=0.95, relative=[1.0] * 5) for k in m.kernel.ARMS}
    rows["control_static"].update(step=256, score=0.1)
    rows["half_mutual"].update(step=256)
    rows["high_mutual"].update(step=256)
    wins = m.winners(rows)
    assert wins["mutual"] == "half_mutual"
    assert wins["static"] == "low_static"
    assert wins["control_static"] == "control_static"
    assert m.gates(wins, rows) == dict(static=True, mutual=True)
    rows["half_mutual"]["relative"][2] = 1.121
    rows["low_static"]["score"] = 1.0
    assert not any(m.gates(wins, rows).values())
    with pytest.raises(ValueError):
        m.winners(dict(rows, extra=rows["low_static"]))


def test_independent_group_and_score(transfer):
    m, p, _ = transfer
    n = 23720
    ids = np.arange(n)
    group = np.repeat(np.arange(1072), [89] * 104 + [88] * 136 + [3] * 832)
    assert len(group) == n
    a = dict(
        group=group,
        pair=group,
        dev=ids >= 0,
        medium=group >= 752,
        domain=group >= 240,
        pred=np.cos(ids),
        y=np.sin(ids),
        force=np.zeros((n, 3)),
        f_pred=np.arange(n * 3).reshape(n, 3) / n,
    )
    result = m.summarize(a, "pred")
    values = m.training.scores(
        a, ids, np.column_stack((a["pred"] - a["y"], np.zeros(n), a["f_pred"]))
    )
    np.testing.assert_allclose(result, values, rtol=0, atol=1e-13)
    report = m.training.report(result, values * 2)
    m.check_score(report, values * 2)
    assert report["score"] == pytest.approx(0.5)
    with pytest.raises(AssertionError):
        m.check_score(report, values)
    with pytest.raises(ValueError):
        p.same("wrong_dtype", a["y"], a["y"].astype(np.float32))


def test_gate_requires_all_upper_bounds_and_development(transfer):
    _, _, c = transfer
    primary = {"pairs": {"upper": [-0.1, -0.2]}, "endpoints": {"upper": [-0.2, -0.3]}}
    assert c.decision({"mutual": True}, primary)
    assert not c.decision({"mutual": False}, primary)
    primary["endpoints"]["upper"][1] = 0.0
    assert not c.decision({"mutual": True}, primary)


def test_confirmation_units_and_regimes(transfer):
    _, _, c = transfer
    rows = [
        dict(
            left=f"a{i % 12}",
            right=f"b{i // 12}",
            face=bool(i % 2),
            category=("P", "S", "halogen", "halogen", "light", "light", "light", "light")[i % 8],
        )
        for i in range(384)
    ]
    truth = np.tile([-1.0, 10.0, 100.0], (384, 1))
    truth[-1, 2] = 101.0
    a = dict(energy=truth, force=np.zeros((384, 3, 3)))
    for k in c.MODELS:
        a[k] = truth + (1 if k == "p65r2" else 2.0)
        a["f_" + k] = np.ones_like(a["force"]) * (0.5 if k == "p65r2" else 1.0)
    tables, bands = c.evaluate(a, rows)
    all_rows = tables["all"]
    assert all_rows["pairs"] == 384 and all_rows["frames"] == 1152
    assert [
        bands[k]["frames"] for k in ("bound", "weak", "compressed", "extreme", "up_to_100")
    ] == [384, 384, 383, 1, 1151]
    delta = all_rows["contrasts"]["p65r2-p60r2"]
    np.testing.assert_allclose(delta["mean"], [-1.0, -np.sqrt(3) / 2])
    assert c.decision(dict(mutual=True), delta)
    rows[-1] = rows[0]
    with pytest.raises(ValueError):
        list(c.subsets(rows))
    a["ff"][0, 1] = np.nan
    with pytest.raises(ValueError):
        c.metrics.errors(a, c.MODELS)
