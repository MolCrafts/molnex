"""Validate the learned-response exporter and direct-field exclusions."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

import packed


@pytest.fixture
def response(monkeypatch):

    directory = Path(packed.__file__).parent
    for location in ("response", "amoeba"):
        monkeypatch.syspath_prepend(str(directory / location))
    return importlib.import_module("response_native")


def fixture(on=False):
    return dict(
        profile="molnex-neutral-response-1",
        electrostatics=dict(permanent_rank=0, polarization=on, penetration=False),
        components=[
            dict(
                species="water", smiles="[O:1]([H:2])[H:3]", xyz_A=[[0, 0, d], [0, 1, d], [1, 0, d]]
            )
            for d in (0, 3)
        ],
    )


def sites():
    return dict(z=[8, 1, 1], bonds=[[0, 1], [0, 2]], diameter=2, q_e=[-0.8, 0.4, 0.4])


def test_optional_weight_is_never_opened_and_one_call_per_template(response, monkeypatch, tmp_path):
    path = tmp_path / "parent.pt"
    path.write_bytes(b"test")
    monkeypatch.setattr(response, "PARENT", response.sha(path))
    monkeypatch.setattr(response, "load_model", lambda p: (None, "b5"))
    monkeypatch.setattr(response, "reader", lambda path: pytest.fail("Disabled branch loaded"))
    calls = []

    def trace(_, head, smiles):
        assert head is None
        calls.append(smiles)
        return sites()

    monkeypatch.setattr(response, "rows", trace)
    request = fixture()
    dest = tmp_path / "out"
    result = response.export(request, path, dest, tmp_path / "missing")
    assert len(calls) == result["templates"] == 1 and result["molecules"] == 2
    assert result["engine_files"] == ["system.data", "system.in"] and result["response"] is None
    assert "amoeba" not in (dest / "system.in").read_text().lower()
    assert json.loads((dest / "sites.json").read_text()) == {"water": sites()}
    with pytest.raises(FileExistsError):
        response.export(request, path, dest)
    assert len(calls) == 1
    for r in request["components"]:
        r.pop("xyz_A")
    result = response.export(request, path, tmp_path / "tables", tables_only=True)
    assert result["engine_files"] == [] and len(calls) == 2
    with pytest.raises(ValueError, match="coordinates"):
        response.export(request, path, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_response_scope_and_model_checks(response, tmp_path):
    for change in [
        dict(permanent_rank=1),
        dict(permanent_rank=False),
        dict(penetration=True),
        dict(polarization=1),
        dict(dispersion=False),
    ]:
        request = fixture(True)
        request["electrostatics"].update(change)
        with pytest.raises(ValueError, match="Only rank zero"):
            response.check_request(request)
    for column in ("species", "smiles"):
        request = fixture()
        request["components"][0][column] = "other"
        with pytest.raises(ValueError):
            response.check_request(request)
    with pytest.raises(ValueError):
        response.check_request(dict(fixture(), profile="unknown"))
    with pytest.raises(ValueError):
        response.reader(None)
    fake = tmp_path / "wrong.pt"
    fake.write_bytes(b"")
    with pytest.raises(ValueError, match="selected"):
        response.reader(fake)
    with pytest.raises(ValueError, match="B5-all"):
        response.make_tables(fixture(True), fake)
    for smiles in [
        "[N+:1]([H:2])([H:3])([H:4])[H:5]",
        "[2H:1][O:2][H:3]",
        "[O:1]([H:2])[H:2]",
        "[F:1][O:2][H:3]",
    ]:
        with pytest.raises(ValueError):
            response.parse(smiles)
    _, z, _, _ = response.parse("[H:3][O:1][H:2]")
    assert z == [8, 1, 1]


def test_reject_internal_pairs_and_bad_geometry(response):
    entries = fixture()["components"]
    s = sites()
    assert response.geometry(entries, {"water": s}).shape == (6, 3)
    with pytest.raises(ValueError, match="internal"):
        response.geometry(entries, {"water": dict(s, diameter=4)})
    with pytest.raises(ValueError, match="overlap"):
        response.geometry([entries[0], entries[0]], {"water": s})
    for d in [np.nan, 16]:
        entries[1]["xyz_A"] = [[0, 0, d], [0, 1, d], [1, 0, d]]
        with pytest.raises(ValueError):
            response.geometry(entries, {"water": s})


def test_independent_thole_force_closed_form_monopole_and_leak_detection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(packed.__file__).parent / "response"))
    field = importlib.import_module("verify_field")
    req = fixture()
    t = sites()
    x = np.concatenate([r["xyz_A"] for r in req["components"]])
    direct = field.evaluate(x, req, {"water": t}, difference=True)
    v = np.array(t["q_e"])
    d = np.linalg.norm(x[:3, None] - x[None, 3:], axis=-1)
    assert direct["total"] == pytest.approx(332.06371 * np.sum(np.outer(v, v) / d), abs=1e-12)
    assert direct["polar"] == 0
    t.update(alpha_A3=[0.82, 0.37, 0.37], thole=0.39)
    with pytest.raises(ValueError, match="Unrequested"):
        field.evaluate(x, req, {"water": t})
    result = field.evaluate(x, fixture(True), {"water": t}, difference=True)
    assert result["polar"] < 0 and result["minimum_eigenvalue"] > 0
    assert result["finite_difference"] < 1e-7 and result["residual"] < 1e-12
    np.testing.assert_allclose(np.sum(result["force"], axis=0), 0, atol=1e-10)
    t["alpha_A3"][-1] = -1.0
    with pytest.raises(ValueError, match="polarizability"):
        field.evaluate(x, fixture(True), {"water": t})
