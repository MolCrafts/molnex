"""Periodic monopoles, reciprocal induction and native deck guards on synthetic cells."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def modules(monkeypatch):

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
        "",
    ):
        monkeypatch.syspath_prepend(str(src / k))
    return lambda s: importlib.import_module("polar_box." + s)


def request():
    x = np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.24, 0.927, 0.0]])
    water = dict(
        name="one", smiles="[O:1]([H:2])[H:3]", copies=[x.tolist(), (x + [3.0, 0.4, -0.5]).tolist()]
    )
    return dict(
        templates=[water], mode="mutual", solver="amoeba-pme", box_A=28.0, steps=16, save_every=2
    )


def test_domain_and_exclusions(modules):
    export = modules("export")
    r = request()
    assert export.decode(r)[0] == [1, 8]
    for different in (
        dict(steps=-1),
        dict(steps=1),
        dict(solver="pppm"),
        dict(mode="static"),
        dict(method="molecular"),
        dict(extra=True),
        dict(box_A=34.0),
        dict(templates=[*r["templates"], dict(r["templates"][0], name="two")]),
    ):
        with pytest.raises(ValueError):
            export.decode(dict(r, **different))
    with pytest.raises(ValueError, match="diameter"):
        export.schema.check_molecule(
            "[C:1]([C:2]([O:3][H:4])([H:5])[H:6])([H:7])([H:8])[H:9]", [], 28.0
        )
    keys = export.keys(64, 8)
    assert "ewald-alpha 0.36\n" in keys and "pewald-alpha 0.37\n" in keys
    assert export.program([], 0, 1).count("table spline") == 2
    assert "lj 0.0 0.0 0.0 coul 0.5 0.5 0.5" in export.program([], 0, 1)
    with pytest.raises(ValueError):
        export.keys(63, 7)


def system():
    x = np.concatenate(request()["templates"][0]["copies"])
    q = np.tile([-0.8, 0.4, 0.4], 2)
    alpha = np.tile([0.8, 0.2, 0.2], 2)
    inside = np.equal.outer(np.repeat([0, 1], 3), np.repeat([0, 1], 3)).astype(np.float64)
    return tuple(torch.from_numpy(v) for v in (x, q, alpha, inside))


def test_induction_matches_gas_limit(modules):
    code = modules("reference")
    from nonbonded.induction import ELECTRIC, mutual_reference

    x, q, a, m = system()
    u, v, h, b, mu = code.electrostatic(x, 28.0, q, a, m, 0.0, x[:1].clone(), q[:1] * 0.0)
    ext = 1 - m.numpy()
    point = ELECTRIC * (q[:3, None] * q[3:] / torch.cdist(x[:3], x[3:])).sum()
    pol = mutual_reference(x.numpy(), q.numpy(), a.numpy(), ext, ext)[0]
    assert abs(u - point) < 1e-10
    assert abs(v - pol) < 1e-10
    assert torch.max(abs(h @ mu - b)) < 1e-10


def test_periodic_split_and_derivative(modules):
    code = modules("reference")
    x, q, a, m = system()

    def run(z, split):
        w = z.detach().requires_grad_(True)
        u, v, h, b, mu = code.electrostatic(w, 28.0, q, a, m, split, *code.modes(28.0, split))
        assert torch.linalg.eigvalsh(h).min() > 0
        assert torch.max(abs(h @ mu - b)) < 1e-10
        f = -torch.autograd.grad(u + v, w)[0]
        assert torch.max(abs(f.sum(0))) < 1e-10
        return torch.stack([u, v]).detach(), f

    y, f = run(x, 0.34)
    shift = x + torch.tensor([3.0, 2.0, -4.0])
    shift[:3, 0] += 28.0
    z, g = run(shift, 0.41)
    torch.testing.assert_close(z, y, atol=1e-9, rtol=0)
    torch.testing.assert_close(g, f, atol=1e-9, rtol=0)
    step = torch.zeros_like(x)
    step[1, 0] = 1e-5
    left = run(x - step, 0.34)[0].sum()
    right = run(x + step, 0.34)[0].sum()
    assert abs((left - right) / 2e-5 - f[1, 0]) < 1e-6


def test_unsafe_shared_list_and_equal_splits_are_rejected(modules):
    a = modules("audit")
    sample = """LAMMPS (22 Jul 2025 - Update 4)
AMOEBA group count: 2
AMOEBA force field settings
special bond factors lj: 0 0 0 special bond factors coul: 0.5 0.5 0.5
(2) pair table, perpetual, skip from (1)
(3) pair table, perpetual, skip from (1)
multipole: cut 12 aewald 0.36 bsorder 8 FFT 64 64 64
polar: cut 12 aewald 0.37 bsorder 8 FFT 64 64 64
pscale 0 0 0 1 piscale 0 0 0 0 wscale 1 1 1 1 d/u scale 0 1
Loop time of 0.5 on 1 procs"""
    d = dict(molecules=2, ewald_alpha=0.36, pewald_alpha=0.37)
    assert a.statuses(sample, d) == 0.5
    for t in (
        sample.replace("0.37", "0.36"),
        sample.replace("skip from", "copy from"),
        sample.replace("8 FFT", "7 FFT"),
        sample + "\nWARNING: issue",
    ):
        with pytest.raises(ValueError):
            a.statuses(t, d)
