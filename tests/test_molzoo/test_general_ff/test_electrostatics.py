"""Graph aliasing, mode validation and weight selection of the compact compiler."""

import pytest

from molzoo.general_ff import assets, chemistry
from molzoo.general_ff.electrostatics import MODES, Electrostatics, Mode, tables, topology
from molzoo.general_ff.validation import digest, encode

WATER = "[H:2][O:1][H:3]"
REQ = {"templates": {"first": WATER, "second": "[H:3][O:1][H:2]"}}


@pytest.mark.parametrize(
    "options",
    [
        ("effective", 1, "off"),
        ("shared", 1, "off"),
        ("physical", 0, "all"),
        ("physical", 1, "missing"),
        ("physical", True, "off"),
        ("physical", 3, "off"),
        ("other", 0, "off"),
    ],
)
def test_refuse_conflicting_models(options):
    with pytest.raises(ValueError):
        Mode(*options)


def test_plan_uses_union_and_never_decodes_weights(archive, tmp_path, monkeypatch):
    folder = tmp_path / assets.COMPACT / "weights"
    folder.mkdir(parents=True)
    index = folder / "index.json"
    shards = {k: {"slots": sum(t.size for t in v.values())} for k, v in archive.items()}
    index.write_bytes(encode({"shards": shards}))
    monkeypatch.setattr(assets, "INDEX", digest(index))
    plan = Electrostatics(tmp_path).plan(REQ, MODES)
    assert plan["graphs"] == 1 and plan["elements"] == [1, 8]
    assert set(plan["files"]) == set(shards) - {"z6.npz"}
    assert plan["slots"] == sum(s["slots"] for s in plan["files"].values())
    assert set(plan["outputs"]) == {m.key for m in MODES}
    for mode in MODES:
        out = plan["outputs"][mode.key]
        assert sum(shards[k]["slots"] for k in out["files"]) == out["combined"] + out["buffers"]
    index.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        Electrostatics(tmp_path).plan(REQ)


def test_mode_union_computes_one_graph_per_map_and_reuses_weights(loaded, tmp_path):
    compiler = Electrostatics(tmp_path, atom_limit=1)
    req = {"templates": dict(REQ["templates"], ethanol=chemistry.explicit_smiles("CCO"))}
    books = compiler.build_many(req, iter(MODES))
    assert compiler.build_many(req, MODES) == books
    assert len(loaded) == 1
    for mode, book in books.items():
        assert tables.validate(book) == mode
        assert book["graphs"] == 2 and book["network_calls_per_step"] == 0
        assert book["production"] is False
        refs = book["context"]["references"]
        assert refs["first"] == refs["second"] != refs["ethanol"]
        folder = tmp_path / mode.key
        tables.save_table(folder, book)
        assert tables.read_table(folder) == book
        assert compiler.build(req, mode) == book
    one = books[Mode()]
    two = books[Mode("physical")]
    key = one["context"]["references"]["first"]
    saved = encode(two)
    one["context"]["references"]["first"] = "changed"
    one["permanent"][key]["z"][0] = 77
    assert encode(two) == saved


def test_minimal_and_full_request_have_same_result(loaded, tmp_path):
    compiler = Electrostatics(tmp_path)
    mode = Mode("physical", 1)
    full = dict(REQ, **topology.flags(1))
    assert compiler.build(REQ, mode) == compiler.build(full, mode)
    for invalid in (
        dict(full, polarization=True),
        dict(full, penetration=0),
        dict(full, nh2=True),
        dict(full, permanent_rank=2),
        dict(full, typo=False),
        {"templates": {"x": "CCO"}},
        {"templates": {"x": "[O:1]([H:2])[H:2]"}},
    ):
        with pytest.raises(ValueError):
            compiler.build(invalid, mode)
    for modes in ((), (mode, mode), (Mode(), mode)):
        with pytest.raises(ValueError):
            compiler.build_many(full, modes)
