"""CPU checks for component selection, moving frames and mutual response."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch

import packed


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.syspath_prepend(str(Path(packed.__file__).parent / "amoeba"))
    verify = importlib.import_module("verify_moments")
    runner = importlib.import_module("native_switches")
    return verify, runner


def water_request(entries, polar):
    return dict(
        components=entries,
        electrostatics=dict(permanent_rank=2, polarization=polar),
        response=dict(alpha_A3=dict(O=0.837, H=0.496), thole=0.39) if polar else None,
    )


@pytest.mark.parametrize("on", [False, True])
def test_frames_and_response(api, on):
    verify, runner = api
    coords = runner.BASE
    req = water_request([dict(species="H2O")] * 2, on)
    table = dict(
        H2O=dict(
            q_e=[-0.8, 0.4, 0.4],
            coefficients=[[0, 0.01, 0.02, -0.007, 0]] + [[0.013, -0.021, 0.007, -0.002, 0.003]] * 2,
        )
    )
    info = verify.evaluate(coords, req, table, difference=True)
    assert info["finite_difference"] < 1e-7
    if on:
        assert info["polar"] < 0 and info["residual"] < 1e-12
        assert info["minimum_eigenvalue"] > 0
    else:
        assert info["polar"] == 0
    f = np.array(info["force"])
    np.testing.assert_allclose(f.sum(0), 0.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.cross(coords, f).sum(0), 0.0, rtol=0, atol=1e-10)
    transformed = verify.evaluate(coords @ runner.TURN + [1.0, 3.0, 5.0], req, table)
    assert abs(transformed["total"] - info["total"]) < 1e-11
    np.testing.assert_allclose(transformed["force"], f @ runner.TURN, rtol=0, atol=1e-10)
    order = [0, 2, 1, 3, 5, 4]
    permuted = verify.evaluate(coords[order], req, table)
    np.testing.assert_allclose(permuted["force"], f[order], rtol=0, atol=1e-10)


def test_buckingham_and_dipole_operators(api):
    verify, _ = api
    x = torch.zeros(6, 3, dtype=torch.double)
    x[3:, 2] = 4
    mu = torch.zeros_like(x)
    mu[0, 2] = 0.2
    q = x.new_tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    tensor = x.new_zeros((6, 3, 3))
    tensor[0] = torch.diag(x.new_tensor([-0.3, -0.3, 0.6])) / 3
    observed = verify.vacuum(x, q, mu, tensor)
    assert abs(float(observed) - (0.2 / 16 + 0.6 / 64)) < 1e-13


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "extra",
        "bool",
        "rank",
        "penetration",
        "other",
        "linear",
        "coincident",
        "far",
        "nan",
    ],
)
def test_reject_unsupported_switches(api, bad):

    _, runner = api
    module = importlib.import_module("native_moments")
    entries = next(runner.structures())[2]
    req = dict(profile=module.PROFILE, **water_request(entries, True))
    req["response"]["source"] = "lammps/22Jul2025-update4/amoeba_water.prm"
    e = req["electrostatics"]
    e["penetration"] = False
    assert module.validate(req) == (2, True, ["H2O"])
    if bad == "missing":
        req["response"] = None
    elif bad == "extra":
        e["polarization"] = False
    elif bad == "bool":
        e["permanent_rank"] = True
    elif bad == "rank":
        e["permanent_rank"] = 3
    elif bad == "penetration":
        e["penetration"] = True
    elif bad == "other":
        req["components"] = next(v for k, _, v in runner.structures() if k == "mixed")
    elif bad == "linear":
        entries[0]["xyz_A"][2] = [-1.0, 0.0, 0.0]
    elif bad == "coincident":
        entries[0]["xyz_A"] = entries[1]["xyz_A"]
    elif bad == "far":
        entries[0]["xyz_A"] = (np.array(entries[0]["xyz_A"]) + [0, 50, 0]).tolist()
    else:
        entries[0]["xyz_A"][1][2] = float("nan")
    with pytest.raises(ValueError):
        module.validate(req)


def test_off_is_real_graph_pruning(api):

    _, runner = api
    module = importlib.import_module("native_moments")
    from permanent import Permanent
    from reference import ELEMENTS

    prior = {str(z): {"slots": 1, "pop": [float(z)], "width": [1.0]} for z in ELEMENTS}
    model = Permanent(prior).double()
    seen = []
    hook = model.sites[0].register_forward_hook(lambda *_: seen.append("sites"))
    for rank in (0, 1, 2):
        out = module.moment_rows(model, "H2O", rank)
        assert abs(sum(out["q_e"])) < 1e-10
        if rank < 2:
            assert not np.any(np.array(out["coefficients"])[:, 2:])
        assert len(seen) == rank
    hook.remove()
    assert len(list(runner.structures())) == 15
