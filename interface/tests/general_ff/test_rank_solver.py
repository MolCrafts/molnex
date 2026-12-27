"""The solver benchmark may only change the numerical settings and needs both controls."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def api(monkeypatch):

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
    return SimpleNamespace(
        b=importlib.import_module("rank_solver.basis"),
        s=importlib.import_module("rank_solver.results"),
    )


def key(polar):
    common = "cutoff 12.0\newald\newald-alpha 0.36\n"
    if polar:
        return common + (
            "pewald-alpha 0.37\npme-order 8\nppme-order 8\npme-grid 64\n"
            "polarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
        )
    return common + "pme-order 8\npme-grid 64\n"


def test_no_physics_change(api):
    for case, (mesh, order, eps) in api.b.SETTINGS.items():
        raw = key(eps is not None)
        updated = api.b.solver(raw, case)
        expected = raw.replace("grid 64", "grid " + str(mesh)).replace(
            "order 8", "order " + str(order)
        )
        if eps:
            expected = expected.replace("1e-10", "1e-" + str(eps))
        assert updated == expected
        with pytest.raises(ValueError):
            api.b.solver(raw.replace("0.36", "0.34"), case)
        with pytest.raises(ValueError):
            api.b.solver(key(eps is None), case)
    with pytest.raises(ValueError):
        api.b.solver(key(True), "P36-4")


def test_three_rounds(api):
    b = api.b
    plan = b.plan(b.SETTINGS)
    assert plan == b.plan(list(reversed(b.SETTINGS)))
    assert len({tuple(x) for x in plan}) == 3
    for row in plan:
        assert sorted(row) == sorted(b.SETTINGS)
    for invalid in (["P36-6", "S64"], ["P64-10", "S64", "S64"], ["P64-10", "S64", "P36-4"]):
        with pytest.raises(ValueError):
            b.plan(invalid)


def test_time_is_engine_loop(api):
    raw = (
        "Loop time of 1.28 on 1 procs for 128 steps\n100.0% CPU use with 1 MPI tasks\n"
        "Mpole time: 0.12\nInduce time: 0.70\nPolar time: 0.3\n"
    )
    r = api.b.timing(raw, 128, 1.28)
    assert r["step_ms"] == 10.0 and r["Induce"] == 0.7
    assert api.b.timing("", 0, 0) == {}
    for wrong in (
        raw + raw,
        raw.replace("0.70", "-2"),
        raw.replace("1 MPI", "2 MPI"),
        raw.replace("1.28", "nan"),
    ):
        with pytest.raises(ValueError):
            api.b.timing(wrong, 128, 1.28)


def series(api, steps):
    return [
        dict(
            timing=dict(step_ms=x, Mpole=0, Induce=0, Polar=0, seconds=x * 0.128),
            report=dict(passed=True, frames=17, errors=dict.fromkeys(api.s.audit.LIMITS, 0.0)),
        )
        for x in steps
    ]


def test_same_round_ratio_and_strict_limits(api):
    base = series(api, [12, 60, 48])
    small = series(api, [4, 10, 12])
    out = api.s.compare(small, base)
    assert (out["step_ms"], out["ratio"], out["low"], out["high"]) == (10, 4, 3, 6)
    assert out["passed"] and out["faster"]
    small[1]["report"]["errors"]["site"] = api.s.audit.LIMITS["site"]
    with pytest.raises(ValueError):
        api.s.compare(small, base)
    small[1]["report"]["passed"] = False
    assert not api.s.compare(small, base)["passed"]
    with pytest.raises(ValueError):
        api.s.compare(small[:2], base)
    small[1]["report"]["frames"] = 16
    with pytest.raises(ValueError):
        api.s.compare(small, base)


def test_must_accelerate_in_both_boxes(api):
    def score(ratio, ok=True):
        return dict(ratio=ratio, faster=ratio > 1, passed=ok)

    stats = dict(
        water={
            "P64-10": score(1),
            "S64": score(1),
            "P36-6": score(10),
            "P48-6": score(4),
            "S36": score(4),
        },
        mix={
            "P64-10": score(1),
            "S64": score(1),
            "P36-6": score(2),
            "P48-6": score(3),
            "S36": score(0.99),
        },
    )
    assert api.s.recommend(stats) == dict(P="P48-6", S=None)
    stats["mix"]["P48-6"] = score(3, False)
    assert api.s.recommend(stats) == dict(P="P36-6", S=None)
    stats["mix"]["S64"] = score(1, False)
    with pytest.raises(ValueError):
        api.s.recommend(stats)


def test_repacked_inference_points_to_current_deck(api, tmp_path):
    packaging = importlib.import_module("rank_solver.package")
    src, dst = tmp_path / "prior", tmp_path / "fast"
    initial = dict(
        files={"system.in": "same", "system.key": "strict"},
        network_calls_per_step=0,
        mesh=[64, 8],
        parameters="physical",
    )
    previous = packaging.save(src / "deck.json", initial)
    packaging.save(src / "inference.json", dict(deck=previous, graph_calls_per_step=0))
    current = dict(initial, mesh=[36, 7], files={**initial["files"], "system.key": "quick"})
    h = packaging.save(dst / "deck.json", current)
    assert packaging.update_provenance(src, dst, current, h) == previous
    assert packaging.read(dst / "inference.json")["deck"] == h != previous
    assert packaging.read(src / "inference.json")["deck"] == previous
    changed = dict(current, parameters="different")
    other = packaging.save(dst / "deck.json", changed)
    with pytest.raises(ValueError):
        packaging.update_provenance(src, dst, changed, other)
