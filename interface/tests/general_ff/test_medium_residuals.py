"""Check source-residual identities without real molecular data or trained weights."""

import numpy as np
import pytest
import torch

from medium.qm_metrics import numpy_scores
from medium.residuals import ARMS, aggregate, metrics, squared_terms


def test_cancellation_and_reinforcement():
    source = np.array([1.0, -2.0])
    truth = np.array([0.0, 0.0])
    assert squared_terms(truth, source, truth).tolist() == [5.0, 5.0, -10.0, 0.0]
    assert squared_terms(2 * source, source, truth).tolist() == [5.0, 5.0, 10.0, 20.0]
    with pytest.raises(ValueError, match="aligned"):
        squared_terms(source[:, None], source, truth)
    with pytest.raises(ValueError, match="Non-finite"):
        squared_terms(np.full_like(source, np.nan), source, truth)


def test_model_matches_independent_dipole_and_esp():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(3, 3))
    p = rng.normal(size=(11, 3)) + 2.0
    pts = {s: p for s in ("1.0", "1.2", "1.6", "2.0")}
    ref = {s: np.ones(len(p)) for s in pts}
    ref["dipole"] = rng.normal(size=3)
    q = np.array([-0.5, 0.2, 0.3])
    source = dict(
        core=np.ones(3),
        shell_population=(1 - q)[:, None],
        shell_inverse_width=np.ones((3, 1)),
        dipole=rng.normal(size=(3, 3)) * 0.1,
        quadrupole=np.zeros((3, 3, 3)),
    )
    score = {}
    methods = {}
    for m in (*ARMS, "source_full"):
        params = source if m.endswith("_full") else None
        score[m] = numpy_scores(x, pts, q, params, ref)
        methods[m] = (
            torch.tensor(q),
            (None if params is None else {k: torch.tensor(v) for k, v in source.items()}),
        )
    parts = metrics(torch.tensor(x), torch.tensor(p), methods, ref, score)
    data = aggregate([parts, parts])
    assert data["molecules"] == 2
    for metric in ("esp", "dipole"):
        assert data["arms"]["b8m_full"][metric]["model_to_source"] == 0.0
        assert data["arms"]["b8m"][metric]["model_to_source"] > 0.0
    score["b8m"][1] += 0.001
    with pytest.raises(AssertionError):
        metrics(torch.tensor(x), torch.tensor(p), methods, ref, score)
