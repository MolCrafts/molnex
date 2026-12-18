"""Synthetic, label-free tests of larger dimers, subset allocation and solver certificates."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):

    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for name in (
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
        monkeypatch.syspath_prepend(str(src / name))
    return lambda name: importlib.import_module("medium_contacts." + name)


def block(d, k="fit"):
    rows = []
    for c, n in d.ELEMENTS.items():
        for i in range(n):
            uid = k + "-" + str(len(rows))
            rows.append(
                dict(
                    split=k,
                    category=c,
                    face=i % 2 == 0,
                    key=uid,
                    pair=uid,
                    basis=500 + i,
                    block=0,
                )
            )
    return rows


def test_pilots_are_from_fit_only(api):
    d = api("design")
    mixed = [r for tag in ("confirm", "fit", "dev") for r in block(d, tag)]
    probe = d.probes(mixed)
    assert all(k.startswith("fit-") for k, _ in probe)
    assert sorted(j for _, j in probe) == [0, 0, 1, 1, 2, 2]
    assert probe == d.probes(block(d))


def test_complete_disjoint_prefix(api):
    d = api("design")
    v = api("ledger")
    doc = {"records": block(d, "dev") + block(d) + block(d, "confirm")}
    assert v.ids(doc, "fit", 64) == list(range(64, 128))
    for invalid in (0, 63, True, 66, 128):
        with pytest.raises(ValueError):
            v.ids(doc, "fit", invalid)
    doc["records"][64]["face"] = False
    with pytest.raises(ValueError):
        v.ids(doc, "fit", 64)
    doc["records"][64]["face"] = True
    doc["records"][65]["pair"] = doc["records"][64]["pair"]
    with pytest.raises(ValueError):
        v.ids(doc, "fit", 64)
    with pytest.raises(ValueError, match="Confirmation"):
        v.load(None, "confirm", None, None)


@pytest.mark.parametrize("face", [True, False])
def test_rigid_scan_no_shear(api, face):
    d = api("design")
    p = api("panel")
    monomers = {}
    for tag, raw in [("a", "CCCO"), ("b", "CCOC")]:
        r = d.organic.structure(raw)
        r.update(split="fit", basis=sum(d.placement.AOS[i] for i in r["z"]))
        monomers[tag] = r
    name = d.pair(monomers["a"]["key"], monomers["b"]["key"])
    row = dict(
        pair=d.hashtext(name),
        key=d.hashtext(d.SEED + "pair|" + name),
        split="fit",
        left="a",
        right="b",
        basis=sum(r["basis"] for r in monomers.values()),
        category="light",
    )
    cache = {}
    row["poses"] = d.contacts(row, monomers, cache, face)
    doc = dict(monomers=monomers, orientations=cache)
    x = p.cartesian(doc, row, True)
    n = len(monomers[row["left"]]["z"])
    np.testing.assert_array_equal(x[0, :n], x[2, :n])
    np.testing.assert_allclose(x[0, n:, 1:], x[2, n:, 1:], atol=1e-12, rtol=0)
    row["poses"][1]["shift"][1] += 0.1
    with pytest.raises(ValueError):
        p.cartesian(doc, row)


def test_check_independent_qm_record(api):
    m = api("ledger")
    d = dict(monomers=dict(l=dict(z=[6, 1, 1, 1, 1])))
    p = dict(left="l", key="A", pair="b", poses=[dict(a="l01", b="r02")], basis=102)
    zero = {"l01": -1.0, "r02": -2.0}
    row = dict(
        energy=-3.0,
        interaction=0.0,
        monomers=[-1.0, -2.0],
        n=5,
        pose=0,
        orientation=["l01", "r02"],
        key="A",
        pair="b",
        initial="fragment",
        initial_failure=None,
        translation=0.0,
        net=[0.0, 0.0, 0.0],
        force=[0.0, 0.0, 1.0],
        nao=102,
        grid=1234,
        nlc=222,
        cycles=7,
        seconds=1.0,
        wall=3.0,
        electron_error=1e-11,
    )
    m.validate_frame(d, p, 0, row, zero)
    for wrong in (
        dict(pose=1),
        dict(energy=-3.1),
        dict(initial="default"),
        dict(cycles=81),
        dict(nao=101),
        dict(net=[0.0, 0.0, 0.1]),
        dict(force=[np.nan, 0.0, 1.0]),
        dict(translation=np.nan),
    ):
        with pytest.raises(ValueError):
            m.validate_frame(d, p, 0, dict(row, **wrong), zero)
    for wrong in (
        dict(force=[0.004, 0.004, 1.0]),
        dict(orientation=["r02", "l01"]),
        dict(interaction=0.002),
    ):
        with pytest.raises(ValueError):
            m.discrepancy(row, dict(row, **wrong))


def test_offset_contact_distinguishes_misses_and_errors(api):
    p = api("design").placement
    x = np.zeros((1, 3))
    r = np.array([2.5])
    shift, d = p.envelope(x, x, r, r, 1.0, np.array([4.0, 0.0]))
    np.testing.assert_allclose(shift, [3.0, 4.0, 0.0], atol=1e-13)
    assert d == pytest.approx(5.0)
    with pytest.raises(p.NoIntersection):
        p.envelope(x, x, r, r, 1.0, np.array([6.0, 0.0]))
    for bad in ([np.nan, 0.0], [np.inf, 0.0]):
        with pytest.raises(ValueError) as error:
            p.envelope(x, x, r, r, 1.0, np.array(bad))
        assert not isinstance(error.value, p.NoIntersection)
    with pytest.raises(ValueError, match="Bad generated distance"):
        p.envelope(x, x, r, r, 0.2, np.zeros(2))


def test_mapped_heavy_atom_strata_do_not_depend_on_smiles_spelling(api):
    api("design")
    m = importlib.import_module("medium.medium_panel")
    # Four heavy atoms plus isotopic and ordinary explicit hydrogens.
    text = "[2H:5][C:1]([Cl:2])([F:3])[C:4]([H:6])([H:7])[3H:8]"
    assert m.candidate(text, 0, 8, 7, "small_0").n_heavy_atoms == 4
    assert m.candidate(text, 0, 8, 7, "medium_0") is None
    with pytest.raises(ValueError):
        m.candidate(text, 0, 9, 7, "small_0")
    with pytest.raises(ValueError):
        m.candidate(text.replace("[3H:8]", "[3H:7]"), 0, 8, 7, "small_0")


def test_registered_candidate_drops_mixed_roles_and_normalizes_key(api, monkeypatch):
    d = api("design")
    row = dict(
        raw="O",
        key="[H][O][H]",
        skeleton="[H][O][H]",
        group="old",
        n=3,
        heavy=1,
        category="light",
        basis=58,
        diameter=2,
        uid="water",
    )
    group = d.chemistry.group_key(d.chemistry.read_graph("O"))
    monkeypatch.setattr(d.registry, "eligible", lambda old, role: None)
    assert d.native_candidate(row) is None
    monkeypatch.setattr(d.registry, "eligible", lambda old, role: group)
    mapped = d.native_candidate(row)
    assert mapped["group"] == group and mapped["source_group"] == row["group"]
    assert mapped["key"] == d.organic.key(d.chemistry.read_graph("O"))
    with pytest.raises(ValueError):
        d.native_candidate(dict(row, n=4))
    with pytest.raises(ValueError):
        d.native_candidate(dict(row, raw="N"))
