"""Compiler, supervised samples and training share the exact same ordered graphs."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from molzoo.general_ff import Labels, Parameterizer, Target, chemistry, encoder, fit, render
from molzoo.general_ff.spec import PROFILES, READOUTS
from molzoo.general_ff.validation import encode

WATER = "[H:2][O:1][H:3]"


@pytest.mark.parametrize("limit, flag", [(0, False), (True, False), (1.5, True), (32, 1)])
def test_bad_budget_and_switch_are_rejected_before_weight_loading(tmp_path, limit, flag):
    with pytest.raises(ValueError):
        Parameterizer(tmp_path, atom_limit=limit, batched=flag)


@pytest.mark.parametrize(
    "request_json,targets,calibration",
    [
        ({}, [Target()], None),
        ({"templates": {}}, [Target()], None),
        ({"templates": {"bad key": "O"}}, [Target()], None),
        ({"templates": {"X": 123}}, [Target()], None),
        ({"templates": {"X": "O"}}, [], None),
        ({"templates": {"X": "O"}}, [Target(), Target()], None),
        ({"templates": {"X": "O"}}, [Target()], {"X": []}),
        ({"templates": {"X": "O"}}, [Target(profile="gaff2")], {"Y": []}),
        ({"templates": {"X": "O"}}, [Target("joint", "gaff2", "separated")], None),
    ],
)
def test_invalid_requests_do_not_read_models(tmp_path, request_json, targets, calibration):
    with pytest.raises(ValueError):
        Parameterizer(tmp_path).build_many(request_json, targets, calibration=calibration)


def test_one_encoding_for_aliases_and_all_profiles(tmp_path, local_models):
    text = chemistry.explicit_smiles("CCO")
    request = {"templates": {"a": "CCO", "b": text, "c": "CCO", "water": WATER}}
    targets = [Target(r, p) for r in READOUTS for p in PROFILES]
    compiler = Parameterizer(tmp_path)
    with patch.object(encoder, "encode", wraps=encoder.encode) as spy:
        tables = compiler.build_many(request, iter(targets))
    assert spy.call_count == 1
    assert len(spy.call_args.args[1]) == 2
    assert list(tables) == targets
    for target in targets:
        assert tables[target] == compiler.build(request, target)
        render.PreparedTable(tables[target])
    rows = tables[Target()]["templates"]
    assert rows["a"] == rows["b"] == rows["c"]
    other = tables[Target("joint")]["templates"]["a"]
    original = encode(other)
    rows["b"]["bond"][0][1][0] = -1000
    rows["b"]["lj_type"].clear()
    assert rows["a"] == rows["c"] != rows["b"]
    assert encode(other) == original
    assert compiler.build(request)["templates"]["b"] == rows["a"]


def test_switching_elements_retains_shared_tensors_and_atom_limit_keeps_graphs_whole(
    tmp_path, local_models
):
    compiler = Parameterizer(tmp_path, atom_limit=2)
    water = {"templates": {"X": WATER}}
    first = compiler.build(water)
    with patch.object(encoder, "encode", wraps=encoder.encode) as spy:
        table = compiler.build({"templates": {"X": WATER, "b": "C", "c": "CCO"}})
    assert [len(call.args[1]) for call in spy.call_args_list] == [1, 1, 1]
    assert len(table["templates"]["c"]["z"]) == 9
    assert compiler.build(water) == first
    assert local_models == [{"z1.npz", "z8.npz", "core.npz", "context.npz"}, {"z6.npz"}]


def test_calibration_never_merges_different_ensembles(tmp_path, local_models):
    compiler = Parameterizer(tmp_path)
    text, mol = chemistry.prepare("CCO")
    xyz = chemistry.coordinates(mol, 140)
    req = {"templates": {"a": text, "b": text}}
    frames = {
        "a": [xyz.tolist(), (xyz * 0.99).tolist()],
        "b": [xyz.tolist(), (xyz * 1.02).tolist()],
    }
    targets = [Target("spice", "gaff2"), Target("joint", "opls-aa")]
    result = compiler.build_many(req, targets, calibration=frames)
    for target in targets:
        rows = result[target]["templates"]
        assert rows["a"]["bond"] != rows["b"]["bond"]
        for name in frames:
            one = compiler.build(
                {"templates": {name: text}}, target, calibration={name: frames[name]}
            )
            assert rows[name] == one["templates"][name]
    for bad in ([], frames["a"][:1], [[1], [2]], [xyz.tolist(), (xyz / 10).tolist()]):
        with pytest.raises(ValueError):
            compiler.build_many(req, targets, calibration=dict(frames, b=bad))


def ensemble():
    text, mol = chemistry.prepare("CCO")
    xyz = chemistry.coordinates(mol, seed=140)
    x = np.stack([xyz * s for s in np.linspace(0.985, 1.015, 7)])
    labels = Labels(mol.atomic_numbers(), x, np.linspace(0.0, 1.5, len(x)), np.zeros_like(x))
    return {"templates": {"ethanol": text}}, labels


def test_training_round_trip_isolated_from_the_release(tmp_path, local_models):
    compiler = Parameterizer(tmp_path)
    request, labels = ensemble()
    initial = compiler.build(request)
    rng = torch.random.get_rng_state()
    samples = compiler.training_samples(request, {"ethanol": labels})
    trainer = fit.Trainer(samples, compiler.initial_readout())
    before = compiler.build_candidate(request, trainer.model)
    assert before["templates"] == initial["templates"]
    assert trainer.step()["step"] == 1
    file = tmp_path / "step.pt"
    trainer.save(file)
    resumed = fit.Trainer.resume(file, samples)
    assert trainer.step() == resumed.step()
    candidate = compiler.build_candidate(request, resumed.model)
    assert candidate == compiler.build_candidate(request, trainer.model)
    assert candidate["experimental"] and candidate["profile"] == "internal"
    assert candidate["source"] != before["source"]
    updated = candidate["templates"]["ethanol"]
    original = initial["templates"]["ethanol"]
    assert updated["bond"] != original["bond"]
    for name in ("charge_e", "sigma_A", "epsilon_kcal", "smiles"):
        assert updated[name] == original[name]
    render.PreparedTable(candidate)
    assert compiler.build(request) == initial
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_incompatible_labels_are_rejected_before_training(tmp_path, local_models):
    compiler = Parameterizer(tmp_path)
    request, labels = ensemble()
    with pytest.raises(ValueError, match="Labels"):
        compiler.training_samples(request, {})
    for invalid in (
        replace(labels, atomic_numbers=labels.atomic_numbers[::-1]),
        replace(labels, atomic_numbers=labels.atomic_numbers.astype(float)),
        replace(labels, energies=labels.energies[:4]),
        replace(labels, forces=labels.forces[:-1]),
        replace(labels, positions=labels.positions * 0.1),
        replace(labels, energies=np.full(7, np.inf)),
    ):
        with pytest.raises(ValueError):
            compiler.training_samples(request, {"ethanol": invalid})
