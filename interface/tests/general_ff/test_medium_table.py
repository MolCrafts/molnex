"""Mapping, conservation, graph aliasing and switch guards for the geometry-free path."""

from __future__ import annotations

import copy

import pytest
import torch

import export_system as api


@pytest.fixture
def item():
    return dict(
        profile=api.TABLE,
        net_charge=0,
        electrostatics=dict(permanent_rank=0, polarization=False, penetration=False),
        templates=[
            dict(name="w", smiles="[O:1]([H:2])[H:3]", ids=[[1, 2, 3], [6, 4, 5]]),
            dict(name="z", smiles="[H:1][O:3][H:2]", ids=[[7, 8, 9]]),
            dict(name="a", smiles="[Cl-:1]", ids=[[10]]),
            dict(name="b", smiles="[N+:1]([H:2])([H:3])([H:4])[H:5]", ids=[[11, 12, 13, 14, 15]]),
        ],
    )


@pytest.fixture
def module():

    from medium import charge_table

    return charge_table


def test_standalone_accepts_only_explicit_fixed_charges(item):
    for k in ("b8m", "b8m-physical"):
        assert api.choose(item, k) == "charge_table"
        with pytest.raises(ValueError):
            api.choose(item, k, has_input=True)
        for flag, v in (("permanent_rank", 1), ("polarization", True), ("penetration", True)):
            flags = dict(item["electrostatics"], **{flag: v})
            with pytest.raises(ValueError):
                api.choose(dict(item, electrostatics=flags), k)
    for k in ("b5all", "b7s", "b7e"):
        with pytest.raises(ValueError):
            api.choose(item, k)


def test_permuted_site_maps_use_one_template(module, item):
    class Fake:
        profile = "effective"

        def __call__(self, g, *, reference):
            assert reference and len(g["n"]) == 3
            charges = torch.tensor([0.0, 0.45, -0.9, -1.0, 1.0], dtype=torch.float64)
            index = torch.zeros_like(g["z"])
            for k, v in ((1, 1), (8, 2), (17, 3), (7, 4)):
                index[g["z"] == k] = v
            value = charges[index].clone()
            value[(g["z"] == 1) & (g["n"][g["owner"]] == 5)] = 0
            return {"effective": value}

    elements, groups = module.parse(item)
    assert elements == [1, 7, 8, 17] and len(groups) == 3
    got, templates, n, calls = module.rows_for(Fake(), groups)
    assert n == 5 and calls == 1 and len(templates) == 4
    assert [t[0] for t in got] == list(range(1, 16))
    assert [t[0] for t in got if t[2] == -0.9] == [1, 6, 9]
    assert templates["w"]["canonical"] == templates["z"]["canonical"]
    second = copy.deepcopy(item)
    second["templates"].reverse()
    parts = module.parse(second)
    assert module.rows_for(Fake(), parts[1]) == (got, templates, n, calls)


@pytest.mark.parametrize(
    "ids", [[[1, 1, 3]], [[1, 2, 7]], [[3, 4, 5], [2, 1, 16]], [[True, 2, 3]], [1, 2, 3], [], None]
)
def test_invalid_molecule_ids_are_rejected(module, item, ids):
    item["templates"][0]["ids"] = ids
    with pytest.raises(ValueError):
        module.parse(item)


def test_net_mismatches_and_radicals_fail_closed(module, item):
    with pytest.raises(ValueError, match="net charge"):
        module.parse(dict(item, net_charge=-1))
    for smiles in (
        "O",
        "[O:1]",
        "[O:1]([H:2])[H:3] junk",
        "[O:1]([H:3])[H:3]",
        "[O:1]([2H:2])[H:3]",
    ):
        item["templates"][0]["smiles"] = smiles
        with pytest.raises(ValueError):
            module.parse(item)
