"""Test the paired estimator, including sign and charge-stratified uncertainty."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def module(monkeypatch):
    folder = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for child in (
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
        monkeypatch.syspath_prepend(str(folder / child))
    return importlib.import_module


def test_rotated_second_pose_and_opposite_sign(module):
    s = module("deformation_check.score")
    pos = np.eye(3)
    op = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    x = np.stack((pos, pos @ op + 2))
    target = np.array([[1.0, 0, 0], [0.0, 2.0, 0]])
    pred = np.stack((target, np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])), axis=1)
    esp = [{"1.6": np.zeros(2), "2.0": np.zeros(2)}] * 2
    out = s.errors(x, np.array([6, 7, 8]), target, pred, esp)
    np.testing.assert_allclose(out[0], 0, atol=1.0e-13)
    np.testing.assert_allclose(out[1, :5], [0, 2, 2, 2, 1], atol=1.0e-13)


def test_paired_bootstrap_preserves_each_charge_stratum(module):
    s = module("deformation_check.score")
    net = np.array([1, -1, 0, 1, 0, 0, 1])
    weight = s.draws(net, 64)
    for k in (-1, 0, 1):
        np.testing.assert_allclose(weight[:, net == k].sum(1), np.mean(net == k), atol=1.0e-14)
    values = np.ones((len(net), 2, len(s.METRICS)))
    values[:, 1, s.METRICS.index("first_D")] -= 0.75
    v = s.summary(values, net, ("r1", "test"))
    np.testing.assert_allclose(v["methods"]["test"]["first_D"]["ci95"], [-0.75, -0.75])
    assert v["methods"]["test"]["first_D"]["better_05"] == 7
    with pytest.raises(ValueError, match="Unknown"):
        s.draws(np.array([2]), 2)


def test_mismatched_charge_fails_before_qm(module):
    s = module("deformation_check.supplement")
    data = np.zeros((3, 17))
    recipe = torch.zeros(3, 4, dtype=torch.long)
    row = dict(z=[1, 1, 8], net=1, x=np.eye(3).tolist())
    with pytest.raises(ValueError, match="Invalid multipoles"):
        s.evaluate(row, data, recipe, {}, None)
