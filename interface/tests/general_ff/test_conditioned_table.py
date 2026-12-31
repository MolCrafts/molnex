"""Offline input, mapping, slicing requests, geometry and native table contracts."""

from __future__ import annotations

import copy
import json

import molpy as mp
import pytest
import torch

import export_system as api


@pytest.fixture
def module():

    with api.scripts():
        from conditioned import table

        return table


@pytest.fixture
def item(module):
    return dict(
        profile=module.PROFILE,
        net_charge=0,
        electrostatics=dict(permanent_rank=0, polarization=False, penetration=False),
        templates=[
            dict(
                name="w",
                smiles="[O:1]([H:2])[H:3]",
                ids=[[1, 2, 3], [6, 4, 5]],
                reference_angstrom=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ),
            dict(
                name="same",
                smiles="[H:1][O:3][H:2]",
                ids=[[9, 8, 7]],
                reference_angstrom=[[0.0, 2.0, 1.0], [1.0, 1.0, 1.0], [1.0, 2.0, 1.0]],
            ),
        ],
    )


class Constant:
    def __call__(self, g, *, reference):
        assert reference and list(g["n"]) == [3]
        assert g["x"].shape == (3, 3)
        q = torch.where(g["z"] == 8, -0.8, 0.4).double()
        return q, 0.9 * q


def test_one_ion_needs_no_pair_and_bond_limits_are_inclusive(module):
    ion = mp.io.smiles.read_smiles("[F-]").to_atomistic()
    assert module.coordinates([[4.0, 2.0, -1.0]], ion).tolist() == [[0.0, 0.0, 0.0]]
    pair = mp.io.smiles.read_smiles("[H][H]").to_atomistic()
    for length in (0.4, 4.0):
        x = module.coordinates([[0.0, 0.0, 0.0], [length, 0.0, 0.0]], pair)
        assert float(x[1, 0] - x[0, 0]) == length
    for length in (0.0, 0.39, 4.01):
        with pytest.raises(ValueError):
            module.coordinates([[0.0, 0.0, 0.0], [length, 0.0, 0.0]], pair)


def test_reordered_reference_only_runs_once(item, module, tmp_path):
    parsed = module.parse_reference(item)
    assert parsed[1] == [1, 8] and len(parsed[3]) == 1
    out = tmp_path / "generated"
    result = module.write_table(out, json.dumps(item).encode(), Constant(), {}, parsed)
    assert result["molecules"] == 3 and result["atoms"] == 9
    assert result["inferences"] == result["inference_batches"] == 1
    assert list(result["native"]) == ["charges.in"] and result["neural_calls_per_step"] == 0
    assert result["charge_sum"] == pytest.approx(0.0)
    text = (out / "native/charges.in").read_text()
    assert text.count("set atom ") == 9
    assert "$(count(all)) != 9" in text
    records = [line.split() for line in (out / "records/charges.tsv").read_text().splitlines()[1:]]
    assert [int(r[0]) for r in records] == list(range(1, 10))
    assert [int(r[0]) for r in records if float(r[2]) < 0] == [1, 6, 7]
    assert not list(out.rglob("*.pt"))
    assert result["native"]["charges.in"] == api.digest(out / "native/charges.in")


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        [[]],
        [[0.0, 0.0, 0.0]] * 3,
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 12.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, float("nan"), 0.0]],
        [[0.0, 0.0, 0.0], [True, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.01, 0.0]],
    ],
)
def test_ambiguous_or_bad_input(item, module, bad):
    item["templates"][0]["reference_angstrom"] = bad
    with pytest.raises(ValueError):
        module.parse_reference(item)


@pytest.mark.parametrize(
    "key,value", [("permanent_rank", 1), ("polarization", True), ("penetration", True)]
)
def test_cannot_silently_change_physics(item, module, key, value):
    item["electrostatics"][key] = value
    with pytest.raises(ValueError):
        module.parse_reference(item)


def test_reference_is_explicit_and_no_partial_outputs(item, module, tmp_path):
    import export_reference as cli

    root = tmp_path / "missing"
    item["templates"][0].pop("reference_angstrom")
    with pytest.raises(ValueError):
        module.parse_reference(item)
    with pytest.raises(ValueError):
        cli.dispatch(json.dumps(item).encode(), tmp_path, root, "export", ("x", "y", 1))
    assert not root.exists()


def test_site_constraints_and_duplicate_keys(item, module):
    for action in ["profile", "net", "dup", "unknown"]:
        case = copy.deepcopy(item)
        if action == "profile":
            case["profile"] = api.TABLE
        elif action == "net":
            case["net_charge"] = 1
        elif action == "dup":
            case["templates"][0]["ids"][0][1] = 1
        else:
            case["templates"][0]["per_frame"] = True
        with pytest.raises(ValueError):
            module.parse_reference(case)
    with pytest.raises(ValueError):
        json.loads('{"x":1,"x":2}', object_pairs_hook=api.unique)


def test_oversize_request(module):
    mol = mp.io.smiles.read_smiles("C" * 71).to_atomistic()
    with pytest.raises(ValueError, match="70 atoms"):
        module.coordinates([[0.0, 0.0, 0.0]] * 71, mol)
