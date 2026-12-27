"""Pure input, release-seal, and structural checks for the offline compiler."""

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
        "matched",
        "medium",
    ):
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(src))
    return lambda suffix: importlib.import_module("native_release." + suffix)


def test_domain_and_modes(get):
    x = get("export")
    req = get("examples").casebook()
    for name, r in req.items():
        elements, items = x.decode(r)
        assert len(items) >= 2
        if name.startswith("water3"):
            assert elements == [1, 8] and len(items) == 3
        if "ionic" in name:
            assert elements == [1, 6, 7, 8]
    for bad in [
        dict(req["mix"], mode="mutual"),
        dict(req["mesh"], method="overlay"),
        dict(req["water3-static"], steps=2.1),
        dict(req["pair-static"], units="metal"),
        dict(req["pair-mutual"], steps=True),
    ]:
        with pytest.raises(ValueError):
            x.decode(bad)


def test_initial_overlap_and_span(get):
    x = get("export")
    r = get("examples").casebook()["water3-mutual"]
    r["molecules"][1] = r["molecules"][0]
    with pytest.raises(ValueError, match="distance"):
        x.decode(r)
    r = get("examples").casebook()["water3-static"]
    r["molecules"][2]["xyz"][0][1] += 20.0
    with pytest.raises(ValueError):
        x.decode(r)
    with pytest.raises(ValueError):
        x.finite.check_distances(np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]]))


def test_select_all_possible_partners_and_share_graph(get, monkeypatch):
    mod = get("export")
    w = mod.weights
    monkeypatch.setattr(w, "classify", lambda state, n: np.array(state))
    calls = []

    def fake(state, active, *_, dinitrogen):
        calls.append((state, dinitrogen))
        return dict(blocks=active.tolist())

    monkeypatch.setattr(w, "materialize", fake)
    mol = {"a": [0, 1], "b": [4, 14], "c": [15]}
    items = {j: (k, None) for j, k in enumerate(["a", "b", "c", "a"])}
    out = mod.specialize(items, mol, "static", np.ones((1024, 4)), None, False)
    assert len(calls) == 3 and out[0] == out[3] and out[0] is not out[3]
    assert out[0]["blocks"] == [0, 1, 4, 14, 15]
    assert out[1]["blocks"] == [0, 1, 15]
    other = mod.specialize(items, mol, "static", np.ones((1024, 4)), None, True)
    assert all(v["blocks"] == [0, 1, 4, 14, 15] for v in other.values())
    assert [flag for _, flag in calls] == [False] * 6
    for periodic in (False, True):
        calls.clear()
        mod.specialize(items, mol, "static", np.ones((1024, 4)), None, periodic, dinitrogen=True)
        assert [flag for _, flag in calls] == [not periodic] * 3


def test_refuse_bad_release(get, tmp_path):
    w = get("weights")
    for version, mode, elements in (
        ("unknown", "static", [1]),
        ("26A", "mutual", [8, 5]),
        ("26A", "dynamic", [8, 1]),
        ("26A", "static", []),
    ):
        with pytest.raises(ValueError):
            w.plan(tmp_path, version, mode, elements)
    folder = tmp_path / "b8m"
    folder.mkdir()
    (folder / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="mismatch"):
        w.plan(tmp_path, "26A", "static", [1, 8])
    with pytest.raises(ValueError):
        w.classify(None, 2048)


def test_refuse_changed_tensor_or_extra_key(get, tmp_path):
    x = get("export")
    path = tmp_path / "x.pt"
    path.write_text("abcdef")
    ok = dict(files={"x.pt": x.digest(path)})
    path.write_text("abcdeG")
    with pytest.raises(ValueError, match="selected file"):
        list(x.inference.checked_files(tmp_path, ok))
    doc = tmp_path / "request.json"
    doc.write_text('{"mode":"static","mode":"mutual"}')
    with pytest.raises(ValueError, match="Repeated"):
        x.request(doc)


@pytest.mark.parametrize("mode", ["static", "mutual"])
@pytest.mark.parametrize("offset", [0.0, 0.0007])
def test_single_point_needs_no_principal_axes(get, mode, offset):
    x = get("export")
    chain = dict(
        smiles="[Cl:1][C:2]#[C:3][Cl:4]",
        xyz=[[-2.2, 0.0, 0.0], [-0.6, offset, 0.0], [0.6, offset, 0.0], [2.2, 0.0, 0.0]],
    )
    wet = get("examples").casebook()["pair-" + mode]
    water = wet["molecules"][0]
    water = dict(water, xyz=(np.asarray(water["xyz"]) + [0, 4, 0]).tolist())
    req = dict(mode=mode, molecules=[chain, water], steps=0)
    elements, items = x.decode(req)
    assert elements == [1, 6, 8, 17]
    np.testing.assert_array_equal(items["left"][1][0], chain["xyz"])
    reason = "inertia" if offset else "Linear rigid"
    with pytest.raises(ValueError, match=reason):
        x.decode(dict(req, steps=1))
    with pytest.raises(ValueError, match=reason):
        x.schema.check_molecule(chain["smiles"], [chain["xyz"]], 30.0, single_point=True)
    on = mode == "mutual"
    script = x.finite.program([], on, 0)
    assert "rigid" not in script
    assert "fix evaluate all nve\n" in script
    assert script.endswith("run 0\nunfix evaluate\n")
    assert len(x.decode(wet)[1]) == 2
    dynamic = x.finite.program([], on, 1)
    assert "fix bodies all rigid/nve molecule\n" in dynamic
    assert "evaluate" not in dynamic
    assert dynamic.endswith("run 1\n")


def test_clamped_inertia_is_mass_weighted_and_pose_independent(get):
    x = get("export")
    point = np.array([[-2.2, 0.0, 0.0], [-0.6, 0.0007, 0.0], [0.6, 0.0007, 0.0], [2.2, 0.0, 0.0]])
    rng = np.random.default_rng(137)
    poses = np.array(
        [point @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + rng.normal(size=3) for _ in range(8)]
    )
    for p in poses:
        with pytest.raises(ValueError, match="inertia"):
            x.schema.check_inertia(p[None], [17, 6, 6, 17])
    x.schema.check_inertia(poses, [1, 6, 6, 1])
    point[1:3, 1] = 0.002
    x.schema.check_inertia(point[None], [17, 6, 6, 17])


@pytest.mark.parametrize("mode", ["mutual", "static"])
def test_gas_single_point_range_and_no_dynamic_bypass(get, mode):
    x = get("export")
    base = get("examples").casebook()["pair-" + mode]
    req = dict(base, profile="gas14", steps=0)
    move = req["molecules"][1]["xyz"]
    # Shift one water while preserving its geometry. Farthest distance is 13.1 Å.
    others = np.array(req["molecules"][0]["xyz"])
    xyz = np.array(move)
    hi = max(a[0] - b[0] for a in xyz for b in others)
    xyz[:, 0] += 13.1 - hi
    req["molecules"][1]["xyz"] = xyz.tolist()
    assert x.decode(req)[0] == [1, 8]
    with pytest.raises(ValueError, match="cutoff"):
        x.decode(dict(base, steps=0))
    for bad in [
        dict(req, steps=1),
        dict(req, steps=False),
        dict(req, profile="gas"),
        dict(req, profile=None),
        dict(req, max_A=16),
    ]:
        with pytest.raises(ValueError):
            x.decode(bad)
    xyz[:, 0] += 0.901
    req["molecules"][1]["xyz"] = xyz.tolist()
    with pytest.raises(ValueError, match="cutoff"):
        x.decode(req)
    with pytest.raises(ValueError):
        x.finite.check_distances(np.array([[0.0, 0.0, 0.0], [14.0, 0.0, 0.0]]), 14.0)
    with pytest.raises(ValueError):
        x.finite.check_distances(np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]), 14.0)


def test_gas_switch_keeps_inner_range_and_zero_at_end(get):
    get("export")
    pair = importlib.import_module("nonbonded.pair_export")
    z = np.array([1.0, 9.0, 12.0, 14.0, 15.5, 17.0, 19.0])
    np.testing.assert_array_equal(pair.smooth(z, 14.0, 17.0), [1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0])
    np.testing.assert_array_equal(pair.smooth(z), [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_curve_with_multiple_extrema(get):
    """Real 27A mutual curve from SHEF #298, with several near inflections."""
    import io

    get("export")
    pair = importlib.import_module("nonbonded.pair_export")
    a = [
        -0.17301479919334656,
        7.40378195074504,
        5.550000000000001,
        89.78999894421483,
        4.952811224503246,
        15.274651167882741,
        1.0076734182872311,
    ]
    b = [
        0.3654601001752804,
        1,
        5.45,
        8.748953179960289,
        4.4717023104885865,
        4.736481095592719,
        0.7811416249872128,
    ]
    k = 332.063713
    text = io.StringIO()
    size = pair.emit_curve(text, "C59", a, b, k, taper=14.0, cut=17.0)
    # The first 256 candidate grids were inadequate on the reference host.
    # Require the full accuracy contract even when rounding differs across platforms.
    assert size >= 1 + int(np.ceil(2400 * (17.0 - pair.INNER) / (pair.CUT - pair.INNER)))
    text.seek(0)
    indices, r, e, f = np.loadtxt(text, skiprows=4, unpack=True)
    assert size == len(e) and r[0] == pair.INNER and r[-1] == 17.0
    assert f[-1] == e[-1] == 0.0
    np.testing.assert_array_equal(indices, np.arange(1, size + 1))
    actual = pair.pair_value(r, a, b, k, taper=14.0, cut=17.0)
    np.testing.assert_allclose([e, f], actual, rtol=5.0e-13, atol=1.0e-14)
    secant = -np.diff(e) / np.diff(r)
    assert np.all(
        (f[1:-1] >= np.minimum(secant[:-1], secant[1:]))
        & (f[1:-1] <= np.maximum(secant[:-1], secant[1:]))
    )
    with pytest.raises(ValueError, match="interval"):
        pair.emit_curve(io.StringIO(), "bad", a, b, k, taper=17.0, cut=14.0)
