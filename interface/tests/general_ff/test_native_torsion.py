"""Independent tests of host torsions and separate 1–4 scale factors."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for d in (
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
        monkeypatch.syspath_prepend(str(src / d))
    pytest.importorskip("torch")

    pytest.importorskip("molpy")
    return importlib.import_module


@pytest.mark.parametrize(
    ("name", "paths", "n15"),
    [("methanol", 3, 0), ("ethane", 9, 0), ("dme", 6, 9), ("ethanol", 12, 3)],
)
def test_complete_host_paths(api, name, paths, n15):
    f = api("native_torsion.fixtures")
    top = api("native_torsion.topology")
    s = api("native_tables.inference")
    req = copy.deepcopy(f.sample(name, "P2", steps=256))
    cfg, items, elements, terms, v = top.decode(req)
    sm, x = items[name]
    n = x.shape[1]
    assert len(v) == 2 * n + 6 and tuple(elements) == (1, 6, 8)
    assert cfg["permanent_rank"] == 2 and cfg["polarization"]
    t = terms[name]
    assert len(t["bonds"]) == n - 1 and len(t["dihedrals"]) == paths
    mol = s.mapped_mol(sm)
    assert sum(map(len, t.values())) + n15 == n * (n - 1) // 2
    for field, dist in (("bonds", 1), ("angles", 2), ("dihedrals", 3)):
        for row in t[field]:
            expected = tuple(
                i + 1 for i in mol.topology().shortest_path(row[0] - 1, row[dist] - 1)
            )
            assert row[: dist + 1] == list(expected)
    rev = req["harmonic"][name]["dihedrals"][0]
    rev[:4] = reversed(rev[:4])
    assert top.decode(req)[3] == terms


@pytest.mark.parametrize(
    "fault",
    [
        "absent",
        "duplicate",
        "unknown",
        "index",
        "sign",
        "order",
        "nan",
        "coupling",
        "incomplete",
        "off",
        "boolean",
        "flat",
    ],
)
def test_reject_partial_or_invalid_valence(api, fault):
    f = api("native_torsion.fixtures")
    top = api("native_torsion.topology")

    req = copy.deepcopy(f.sample("ethanol", "S2", steps=256))
    row = req["harmonic"]["ethanol"]
    fields = row["dihedrals"]
    if fault == "absent":
        fields.pop()
    elif fault == "duplicate":
        fields[0] = list(reversed(fields[1][:4])) + fields[1][4:]
    elif fault == "unknown":
        row["impropers"] = []
    elif fault == "index":
        fields[0][0] = True
    elif fault == "sign":
        fields[0][5] = 0
    elif fault == "order":
        fields[0][6] = 7
    elif fault == "nan":
        fields[0][4] = float("nan")
    elif fault == "coupling":
        req["scale14"]["permanent_and_penetration"] = 0.5
    elif fault == "incomplete":
        row["angles"].pop()
    elif fault == "off":
        req["scale14"] = dict(top.OMITTED)
    elif fault == "boolean":
        req["steps"] = 0
        req["scale14"] = dict.fromkeys(top.OMITTED, False)
    elif fault == "flat":
        i, j, k = row["angles"][0][:3]
        points = req["templates"][0]["copies"][0]
        points[k - 1] = (2 * np.asarray(points[j - 1]) - np.asarray(points[i - 1])).tolist()
    with pytest.raises(ValueError):
        top.decode(req)


def test_excluded_14_single_point(api):
    f = api("native_torsion.fixtures")
    top = api("native_torsion.topology")
    h = f.sample("ethanol", "P2", omit=True)
    assert top.decode(h)[0]["penetration"]


@pytest.mark.parametrize(("d", "n"), [(1, 3), (-1, 2), (1, 1), (-1, 6)])
def test_analytic_harmonic_proper(api, d, n):
    ref = api("native_torsion.reference")
    torch = api("torch")
    params = {
        "instances": [dict(name="a", start_id=1)],
        "harmonic": {"a": {"dihedrals": [[1, 2, 3, 4, 1.3, d, n]]}},
    }
    for angle in (0.0, 0.37, -1.52, np.pi):
        x = torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, np.cos(angle), np.sin(angle)],
            ],
            dtype=torch.double,
            requires_grad=True,
        )
        energy, phi = ref.angles(params, x)
        grad = torch.autograd.grad(energy, x)[0].detach().numpy()
        tangent = [0.0, -np.sin(angle), np.cos(angle)]
        assert energy.item() == pytest.approx(1.3 * (1 + d * np.cos(n * angle)), abs=1e-12)
        assert grad[3] @ tangent == pytest.approx(-1.3 * d * n * np.sin(n * angle), abs=1e-12)
        assert np.abs(grad.sum(axis=0)).max() < 1.0e-12
        assert np.cos(phi.item()) == pytest.approx(np.cos(angle))


def test_native_curves_have_independent_scales(api):
    export = api("native_torsion.export")
    a = np.array([0.12, 1.0, 2.82, 4.2, 2.6, 1.6, 0.7])
    b = np.array([-0.31, 4.0, 2.24, 3.4, 1.3, 2.2, 1.5])
    rows = export.parts(a, b)
    assert export.validate(a, b, rows) < 1e-10
    with pytest.raises(ValueError):
        export.validate(a, b, rows[::-1])
    with pytest.raises(ValueError):
        export.validate(a, b, [rows[0], rows[0]])


def test_static_before_dynamics(api):
    c = api("native_torsion.contract")
    assert len(c.plan()) == 88
    proof = {
        k: dict(site=0.0, energy=0.0, reference=0.0, contrast=0.0, passed=True)
        for k in ("-".join([s, m, v]) for s, m in c.TAGS for v in c.VARIANTS)
    }
    cases = {k: dict(errors=dict.fromkeys(c.LIMITS, 0.0), passed=True) for k in c.POINTS}
    assert len(c.plan(c.select(cases, proof))) == 22
    cases["dme-P2-omit-quick"]["errors"]["site"] = c.LIMITS["site"]
    assert c.select(cases, proof)["dme-P2"] == "strict"
    cases["ethanol-S2-shift-strict"]["passed"] = False
    assert "ethanol-S2" not in c.select(cases, proof)
