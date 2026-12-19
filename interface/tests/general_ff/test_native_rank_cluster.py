"""Domain checks and energy derivatives of a finite rigid LAMMPS export."""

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
    return lambda suffix: importlib.import_module(suffix)


def test_long_graph_keeps_legacy_and_rigid_boundaries(get):
    panel = get("rank_cluster.panel")
    export = get("rank_cluster.export")
    selection = get("native_rank.selection")
    switches = list(panel.requests({}, "example"))
    assert len(switches) == 18
    for _, _, _, req, _ in switches:
        with pytest.raises(ValueError, match="diameter"):
            selection.decode(req)
        settings, items, elements = export.decode(req)
        assert elements == [1, 6, 8] and list(items) == ["left", "right"]
        assert settings == selection.flags(req)
        if req["steps"]:
            with pytest.raises(ValueError):
                export.decode(dict(req, profile="gas14"))
        else:
            with pytest.raises(ValueError):
                export.decode(dict(req, steps=1))


def test_exclusion_masks_and_input_zero(get):
    import torch

    panel = get("rank_cluster.panel")
    export = get("rank_cluster.export")
    checks = get("rank_cluster.validation")
    _, _, _, req, _ = next(panel.requests({}, "example"))
    _, items, _ = export.decode(req)
    table = {}
    for name, (smiles, _) in items.items():
        row = export.parse(smiles)
        table[name] = dict(smiles=smiles, z=row["z"], q=[0.1] * len(row["z"]))
    x = np.vstack([v[1][0] for v in items.values()])
    params = dict(initial=x, molecules=table, settings=dict(permanent_rank=0, polarization=False))
    assert export.reference_zero(params)["reference_pe"] == 0.0
    params["settings"]["polarization"] = True
    offset = export.reference_zero(params)
    groups = torch.arange(len(x)) >= 14
    cross = groups[:, None] != groups[None, :]
    mask = checks.energy_mask(table, cross)
    assert mask.dtype == torch.bool and torch.equal(mask, mask.T)
    assert mask[cross].all() and not torch.diagonal(mask).any()
    assert torch.triu(mask & ~cross).sum() == offset["bodies"]["left"]["distant_pairs"] == 9
    distance = np.linalg.norm(x[4:7, None] - x[None, 11:14], axis=2)
    expected = export.ELECTRIC * 0.01 * (1.0 / distance).sum()
    assert offset["reference_pe"] == pytest.approx(expected, abs=1e-12, rel=0)
    assert offset["bodies"]["right"]["pe"] == 0.0


def test_bilinear_response_and_derivative_independent(get):
    import torch

    val = get("rank_cluster.validation")
    induction = get("nonbonded.induction")
    x = torch.tensor(
        [[[0.5, 0.3, 0.0], [3.1, 0.2, 0.1], [0.3, 3.4, 0.4]]],
        dtype=torch.double,
        requires_grad=True,
    )
    alpha = x.new_tensor([0.9, 0.82, 1.1])
    q = x.new_tensor([0.4, -0.3, -0.1])
    dip = x.new_tensor([[[0.1, 0.2, 0.15], [-0.1, 0.0, 0.03], [0.1, 0.2, -0.1]]])
    t = (
        torch.diag_embed(x.new_tensor([[[0.3, -0.2, -0.1], [0.4, -0.1, -0.3], [0.1, 0.0, -0.1]]]))
        / 3.0
    )
    cross = torch.tensor([[False, False, True], [False, False, True], [True, True, False]])
    mask = ~torch.eye(3, dtype=torch.bool)
    u, info = val.response(x, q, dip, t, alpha, cross, mask)
    assert info["minimum_eigenvalue"] > 0.0 and info["residual"] < 1e-12
    _, matrix, _ = val.reference.mutual(x, q, dip, t, alpha, cross)

    def rhs(condition):
        values = []
        for i in range(3):
            field = torch.zeros(3, dtype=x.dtype)
            for j in range(3):
                if not condition[i, j]:
                    continue
                r = x[0, i] - x[0, j]
                length = r.norm()
                power = induction.THOLE * length**3 / torch.sqrt(alpha[i] * alpha[j])
                exp = torch.exp(-power)
                a = (1 - exp) / length**3
                b = (1 - (1 + power) * exp) / length**5
                c = (1 - (1 + power + 0.6 * power**2) * exp) / length**7
                d = dip[0, j]
                v = t[0, j] @ r
                field = (
                    field
                    + a * (q[j] * r - d)
                    + b * (3 * (d @ r) * r - 6 * v)
                    + c * 15 * (v @ r) * r
                )
            values.append(field)
        return torch.cat(values)

    given = rhs(cross)
    work = rhs(mask)
    actual = torch.linalg.solve(matrix[0], given)
    expected = -0.5 * (actual @ work)
    assert abs(float((expected + 0.5 * actual @ given).detach())) > 1e-6
    torch.testing.assert_close(u[0], expected, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(
        torch.autograd.grad(u.sum(), x)[0],
        torch.autograd.grad(expected, x)[0],
        rtol=1e-11,
        atol=1e-14,
    )
