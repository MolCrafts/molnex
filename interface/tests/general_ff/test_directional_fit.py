"""Verify the grid, packed gradients and fixed-table projection on synthetic examples."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def get(monkeypatch):

    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for k in (
        "scaling",
        "routed",
        "interactions",
        "amoeba",
        "transfer",
        "response",
        "penetration",
        "periodic",
        "medium",
    ):
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(src))
    return importlib.import_module


def curves():
    deg = np.deg2rad(
        np.array([180] * 5 + [130] * 5 + [100] * 4 + [115] * 4 + [145] * 4 + [160] * 4 + [170] * 4)
    )
    radii = np.array([2.5, 2.9, 3.3, 3.9, 5.0] * 2 + [2.7, 3.1, 3.6, 4.4] * 5)
    a = np.zeros((48, 30, 3, 3))
    m = np.tile([0, 1], 24)
    a[:, :, 0, 0] = (1.94 + 0.21 * m[:, None]) * np.cos(deg)[None, :]
    a[:, :, 0, 1] = (1.94 + 0.21 * m[:, None]) * np.sin(deg)[None, :]
    a[:, :, 2, 0] = radii
    rng = np.random.default_rng(401)
    pilot = np.zeros(48, dtype=bool)
    pilot[[0, 1, 46, 47]] = True
    return dict(
        xyz=a,
        n=np.tile([12, 14, 16], 16),
        pilot=pilot,
        element=m,
        family=np.repeat([1, 3, 5, 7, 2, 6], 8)[
            np.r_[np.arange(24), np.arange(32, 48), np.arange(24, 32)]
        ],
        fit=np.r_[np.ones(24, dtype=bool), np.zeros(16, dtype=bool), np.ones(8, dtype=bool)],
        q=rng.normal([-0.1, 0.02], [0.02, 0.02], (48, 2)),
        qm=rng.normal(size=(48, 30)),
        p2=rng.normal(size=(48, 30)),
    )


def sample(get):
    cls = get("directional_fit.training").Samples
    d = cls.__new__(cls)
    d.prepare(curves(), "cpu")
    return d


def test_cartesian_scalar_and_adam_parity(get):
    module = get("directional_fit.kernel")
    data = sample(get)
    solver = get("fixed_fit.solver")
    check = get("fixed_fit.parity")
    plan, cap = data.plan(256)
    graphs = check.explain(data, data.pack(plan["fit"][0], cap))
    assert all(v["graphs"] == 1 and v["breaks"] == 0 for v in graphs.values())
    ops = solver.compiled(module, backend="eager")
    r = check.parity(data, cap, ops)
    assert r["dead"] == 0 and r["independent"] < 1e-11 and min(r["per_head"]) > 0
    assert max(get("directional_fit.cache").whole(data.arr).values()) < 1e-10


@pytest.mark.parametrize("bad", ["split", "element", "grid", "pilot", "labels"])
def test_reject_changed_inputs(get, bad):
    d = sample(get)
    a = curves()
    if bad == "split":
        a["family"][0] = 6
    elif bad == "element":
        a["element"][0] = 2
    elif bad == "grid":
        a["xyz"][:, [11, 15]] = a["xyz"][:, [15, 11]]
    elif bad == "pilot":
        a["pilot"][31] = True
    else:
        a["qm"][1, 2] = np.nan
    with pytest.raises(ValueError):
        d.prepare(a, "cpu")


def test_grid_metrics_use_only_matched_distances(get):
    scoring = get("directional_fit.training").scores
    x = curves()["xyz"][:, :, 2, 0]
    assert np.all(scoring(x)[:, 2:] == 0)
    x[:, 26:] += 1
    np.testing.assert_allclose(scoring(x)[:, 3], 1)
    np.testing.assert_allclose(scoring(x)[:, 2], 0)


def test_charge_gate_cut_and_native_lines(get):
    n = get("directional_fit.native")
    script = """boundary f f f
pair_style hybrid/overlay amoeba table spline 32769
pair_coeff * * amoeba
fix evaluate all nve
rerun poses.dump dump x y z box no
"""
    row = dict(triplet=[0, 1, 2], n=2, poses=[dict(x=x.tolist()) for x in curves()["xyz"][0]])
    assert n.attach(script, row, None) == script
    for arm in n.NAMES:
        w = n.probe(arm)[0]
        a = n.coefficients("Br", (-0.14, 0.02), arm, w)
        b = n.coefficients("Br", (-0.17, 0.05), arm, w)
        assert (a == b) == arm.startswith("element")
        rendered = n.attach(script, row, a)
        assert (
            "pair_coeff 2 3 born " in rendered
            and "pair_coeff 1 3 hbond/dreiding/morse 2 i " in rendered
        )
        with pytest.raises(ValueError):
            n.attach(script + "run 1\n", row, a)
    with pytest.raises(ValueError):
        n.coefficients("Br", (0.02, 0.02), "element_4", np.ones(8))


def test_no_labeled_confirm_joins(get):
    join = get("directional_fit.cache").combined
    rows = [dict(role="fit", key=str(i), identity=i) for i in range(48)]

    def table(n):
        return {r["key"]: dict(**r, values=[0.0] * n) for r in rows}

    a, b = table(10), table(20)
    assert join(rows, a, b).shape == (48, 30)
    b["12"]["role"] = "confirm"
    with pytest.raises(ValueError):
        join(rows, a, b)


def test_generalized_forces_from_stencil(get):
    a = get("directional_fit.assessment")
    r0 = 3.3
    theta = np.deg2rad(150.0)
    x = np.zeros((39, 4, 3))
    x[30, 0] = [1.1, -0.7, 0.0]
    x[30, 2] = [r0, 0.0, 0.0]
    f = np.zeros_like(x)
    f[30, 2, 0] = 0.34
    f[30, 0, :2] = [0.1, 0.7]
    expected = np.array([0.34, -0.84])
    np.testing.assert_allclose(a.project(x, f, 2), expected, rtol=0, atol=1e-12)
    e = np.zeros((1, 39))
    for j, (da, dr) in enumerate(
        (
            (0.0, 0.0),
            (0.0, -0.01),
            (0.0, 0.01),
            (0.0, -0.02),
            (0.0, 0.02),
            (-0.5, 0.0),
            (0.5, 0.0),
            (-1.0, 0.0),
            (1.0, 0.0),
        ),
        30,
    ):
        e[0, j] = -0.34 * (r0 + dr) + 0.84 * (theta + np.deg2rad(da))
    np.testing.assert_allclose(a.derivative(e)[0], np.tile(expected, (3, 1)), atol=1e-11, rtol=0)


def test_predeclared_acceptance_depends_on_both_families(get):
    a = get("directional_fit.assessment")
    rows = [
        dict(
            key=str(j), role="confirm", family=(4 if j < 8 else 8), element=("Br" if j % 2 else "I")
        )
        for j in range(16)
    ]
    qm = np.random.default_rng(257).normal(size=(16, 39))
    baseline = np.zeros_like(qm)
    forces = {k: np.zeros((16, 2)) for k in ("p2", "test")}
    data = dict(p2=baseline, test=qm * 0.9, s0=baseline[:, :10])
    report = a.by_group(rows, qm, data, forces)
    assert a.decision(report, "test")["joint_passed"]
    assert report["all"]["test"]["new"]["direction"]["n"] == 256
    assert report["all"]["test"]["old"]["direction"]["n"] == 80
    data["test"][8:] = 0.0
    report = a.by_group(rows, qm, data, forces)
    assert not a.decision(report, "test")["energy_passed"]


def test_score_consistent_with_grid_metrics_and_early_ties(get):
    a = get("directional_fit.assessment")
    replay = get("directional_fit.replay")
    training = get("directional_fit.training")
    m = get("directional_fit.native")
    v = np.random.default_rng(992).normal(size=(16, 30))
    y = training.metrics(np.repeat(v[:, None], 8, axis=1))
    choice, passed = replay.decide(y, [2.0, 2.0, 3.0, 3.0])
    assert passed and choice["element"] == choice["best"] == m.NAMES[0]
    score = a.compare(np.zeros_like(v), v)["score"]
    assert max(abs(score - r["score"]) for r in y.values()) < 1e-12
    assert not replay.decide(y, [0.01, 4.0, 3.0, 3.0])[1]


def test_comparison_files_present(get):
    auth = get("directional_fit.authorization")
    sources = auth.programs()
    assert {"panel", "reader", "assessment", "native", "external"} <= set(sources)
    assert all(len(v) == 64 for v in sources.values())
