"""Regression tests for the pretest. Synthetic labels never enter a fitted model."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from molzoo.general_ff import chemistry, fit, graph, packing, readout, supervision, vdw
from pretest import compress, evaluation, exercise, review


def graphs(*texts):
    generator = np.random.default_rng(144)
    for text in texts:
        _, mol = chemistry.prepare(text)
        state = generator.normal(size=(mol.n_atoms, 513))
        state[:, 0] = 0.0
        yield graph.build(mol, state, vdw.INITIAL)


def packed(*texts):
    return packing.valence([g.inputs() for g in graphs(*texts)], torch.float64)[0]


@pytest.mark.parametrize(
    "texts",
    [
        ("[H][H]",),
        ("C#N",),
        ("O=C=O", "CC(=O)O", "c1ccccc1", "CCO"),
    ],
)
def test_inverse_and_identical_heads(texts):
    inputs = packed(*texts)
    net = fit._new(12, 8, torch.float64).eval().requires_grad_(False)
    anchor = supervision.fingerprint(net)
    terms, raw = net(*inputs)
    logits, clipped = compress._logits(inputs, terms, raw, net.amplitudes)
    assert not any(clipped.values())
    for value, target in zip(logits, raw, strict=True):
        torch.testing.assert_close(value.tanh(), target, rtol=0, atol=1e-13)
    calibrated, _ = compress.collapse(readout.Heads(net, deepcopy(net), 0.25), inputs)
    torch.testing.assert_close(calibrated(*inputs)[0], terms, rtol=0, atol=1e-10)
    assert supervision.fingerprint(net) == anchor
    assert not any(m._forward_hooks for m in net.modules())


def test_narrow_keeps_exchange_symmetry_and_does_not_change_source_or_rng():
    x = packed("CC(=O)O", "C#N", "CCCO", "c1ccccc1")
    net = fit._new(15, 12, torch.float64).eval().requires_grad_(False)
    token = supervision.fingerprint(net)
    rng = torch.get_rng_state()
    model = compress.narrow(net, x, 8)
    assert torch.equal(rng, torch.get_rng_state())
    assert model.width == 8 and token == supervision.fingerprint(net)
    other = list(x)
    for i, order in {1: [1, 0], 4: [0, 2, 1], 7: [1, 0, 4, 3, 2], 10: [0, 3, 1, 2]}.items():
        other[i] = other[i][:, order]
    expected, raw = model(*x)
    assert all(torch.isfinite(v).all() and (v.abs() <= 1).all() for v in raw)
    torch.testing.assert_close(model(*other)[0], expected, rtol=0, atol=1e-12)
    assert supervision.fingerprint(model) == supervision.fingerprint(compress.narrow(net, x, 8))
    with pytest.raises(ValueError, match="smaller"):
        compress.narrow(net, x, 12)


def test_zero_rows_missing_families_and_invalid_budgets():
    source = fit._new(17, 8, torch.float64).eval().requires_grad_(False)
    x = packed("[H][H]")
    terms, _ = compress.narrow(source, x, 4)(*x)
    assert [len(t) for t in terms] == [1, 0, 0, 0]
    with pytest.raises(ValueError, match="64"):
        compress.candidates(None, [None] * 65)
    with pytest.raises(ValueError, match="fit panel"):
        exercise.train([SimpleNamespace(item=SimpleNamespace(split="dev"))] * 64, {})
    with pytest.raises(ValueError, match="two readouts"):
        compress.collapse(readout.Heads(source), x)


def test_invalid_morse_inverse_rejected():
    inputs = packed("C#N")
    model = fit._new(2, 8, torch.float64)
    terms, raw = model(*inputs)
    bad = terms[0].clone()
    bad[:, 1] = -10 * bad[:, 0]
    with pytest.raises(ValueError, match="Nonphysical"):
        compress._logits(inputs, (bad, *terms[1:]), raw, model.amplitudes)


def test_metrics_use_centered_energies_and_cartesian_components():
    e = np.array([2.0, 4.0, 8.0])
    f = np.zeros((3, 2, 3))
    f[0, 0, 2] = 3.0
    y = SimpleNamespace(energies=e, forces=np.zeros_like(f))
    result = evaluation.errors(y, ((e + 30)[:, None], f))
    np.testing.assert_allclose(result, [0.0, 3 / np.sqrt(f.size), 0.0])


def evidence():
    return dict(
        models=["spice", "joint", "late"],
        series=[
            dict(
                uid=str(i),
                frames=n,
                flagged=0,
                unfitted_lj=[],
                elements=[1, 6],
                errors=[[i] * 3, [2 * i] * 3, [1.5 * i] * 3],
            )
            for i, n in ((1, 5), (3, 50))
        ],
    )


def test_scaffold_pairing_and_single_domain_rejection():
    scores = evidence()
    out = evaluation.summarize(scores)
    assert out["metrics"]["spice"]["mean"] == [2] * 3
    late = out["metrics"]["late"]["paired"]
    np.testing.assert_allclose(late["relative_interval95_pct"], -25)
    assert late["wins"] == [2] * 3
    panels = {k: deepcopy(out) for k in evaluation.DEV}
    info = {"late": {"readout_parameters_saved_pct": 50, "reference": "joint"}}
    assert evaluation.screen(panels, info)["late"]["eligible"]
    one = panels["scan/dev"]["metrics"]["late"]["paired"]
    one["p95_delta_pct"][1] = 3.01
    assert not evaluation.screen(panels, info)["late"]["eligible"]
    one["p95_delta_pct"][1] = 0
    one["relative_pct"][0] = 1.01
    assert not evaluation.screen(panels, info)["late"]["eligible"]
    scores["series"][1]["uid"] = "1"
    with pytest.raises(ValueError, match="errors"):
        evaluation.summarize(scores)


def test_readout_storage_counts_do_not_double_count_encoder():
    a, b = (fit._new(s).requires_grad_(False) for s in (15, 2))
    result = evaluation.describe(
        {"spice": readout.Heads(a), "joint": readout.Heads(a, b, 0.25), "late": readout.Heads(b)},
        1134592,
    )
    assert result["spice"]["readout_parameters"] == 142219
    assert result["joint"]["total_parameters"] == 1134592 + 2 * 142219
    assert result["late"]["readout_parameters_saved_pct"] == 50
    assert result["late"]["total_weight_bytes_saved_pct"] == pytest.approx(5.569305089)


def test_review_detects_swapped_graph_ids_before_aggregation():
    s = review.read(review.HERE / "results/study.json")
    a, b = s["scores"]["spice/common"]["series"][:2]
    a["uid"], b["uid"] = b["uid"], a["uid"]
    with pytest.raises(ValueError, match="series identity"):
        review.check_scores(s)


def test_review_detects_wrong_baseline():
    s = review.read(review.HERE / "results/study.json")
    s["summary"]["spice/fit"]["metrics"]["late"]["against"] = "spice"
    with pytest.raises(ValueError, match="Wrong comparator"):
        review.check_scores(s)


def test_review_refuses_incomplete_engine_coverage():
    s = review.read(review.HERE / "results/study.json")
    b = review.read(review.HERE / "results/mbis.json")
    cases = s["native"]["cases"]
    cases["spice/joint"] = cases.pop("scan/late")
    with pytest.raises(ValueError, match="LAMMPS coverage"):
        review.check_fit(s, b)


def test_review_cannot_clear_blockers_by_relabelling_the_report():
    s = review.read(review.HERE / "results/study.json")
    b = review.read(review.HERE / "results/mbis.json")
    b["production_readiness"].update(status="needs calibration", blockers=[])
    with pytest.raises(ValueError, match="Readiness evidence"):
        review.check_fit(s, b)


def test_review_checks_pairs_before_reporting_a_speedup():
    costs = review.read(review.HERE / "results/cost.json")
    row = costs["equivalent"]["default"]
    row["timing"]["build"]["baseline_samples_ms"].pop()
    with pytest.raises(ValueError, match="Timing coverage"):
        review.check_speed(row)


def test_width_specific_restarts_are_compared_to_their_own_start():
    s = review.read(review.HERE / "results/study.json")
    sensitivity = review.sensitivity(s)
    for tag, changes in sensitivity["own_initial_mean_change_pct"].items():
        metrics = s["summary"][tag]["metrics"]
        for key, observed in changes.items():
            ref = "spice48" if key.startswith("w48_") else "spice"
            expected = 100 * (np.array(metrics[key]["mean"]) / metrics[ref]["mean"] - 1)
            np.testing.assert_allclose(observed, expected, atol=1e-12)
    for cases in sensitivity["max_mean_regression_pct"].values():
        assert min(cases.values()) > s["limits"]["mean_pct"]
