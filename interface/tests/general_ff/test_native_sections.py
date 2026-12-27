"""Lossless conversion of sectioned LAMMPS tables, numeric ranges and input rejection."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def tab(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "benchmarks/general_ff")
    )
    return importlib.import_module("native_sections.tables")


def fixture(root, tab):
    root.mkdir()
    files = {
        "system.data": "MolNex\n\n5 atoms\n5 atom types\n\n"
        "0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n"
        + "".join(f"{i} {i + 10}.0\n" for i in range(1, 6))
        + "\nAtoms # full\n\n"
        + "".join(f"{i} 1 {i} 0 {i}.0 2.0 3.0\n" for i in range(1, 6)),
        "system.in": "units real\n"
        + "".join(
            f"pair_coeff {i} {j} table 2 system.table C{int(j == 5)}\n"
            for i in (1, 2)
            for j in (3, 4, 5)
        )
        + "run 0\n",
        "system.table": "# UNITS: real  COMMENT: synthetic test\n"
        + "".join(f"\nC{j}\nN 2 FPRIME -1 0\n\n1 0.45 {j + 2} 1\n2 12 0 0\n" for j in range(2)),
    }
    for k, s in files.items():
        (root / k).write_text(s)
    deck = dict(
        steps=0,
        files={k: tab.digest(root / k) for k in files},
        pairs=6,
        curves=2,
        native_grid=32769,
        network_calls_per_step=0,
    )
    (root / "deck.json").write_text(json.dumps(deck))
    return files


@pytest.mark.parametrize("mode", ["split", "ranges", "both"])
def test_complete_round_trip(tmp_path, tab, mode):
    src, dst = tmp_path / "source", tmp_path / "prepared"
    old = fixture(src, tab)
    out = tab.compile_deck(src, dst, mode)
    assert out == tab.verify(src, dst)
    assert out["commands"] == (6 if mode == "split" else 2)
    assert out["pairs"] == 6 and out["original"]["system.data"] == out["files"]["system.data"]
    assert all((src / k).read_text() == v for k, v in old.items())
    if mode != "split":
        assert "pair_coeff 1*2 3*4 table 2 " in (dst / "system.in").read_text()
    (dst / "system.in").write_text("run 50\n")
    with pytest.raises(ValueError):
        tab.verify(src, dst)
    with pytest.raises(FileExistsError):
        tab.compile_deck(src, dst)


def test_holes_and_styles_are_preserved(tab):
    text = "".join(
        f"pair_coeff {i} {j} table {style} system.table R1_1\n"
        for i, j, style in [(1, 2, 1), (1, 3, 1), (1, 5, 1), (2, 3, 1), (2, 5, 2), (3, 5, 2)]
    )
    out, n, ncmd = tab.convert(text, 5, {"R1_1": "curve_0000.table"}, "both")
    assert n == 6 and ncmd == 4 and "2*3 5 table 2" in out
    assert (1, 4) not in tab.parse(out, 5)[1]
    with pytest.raises(ValueError):
        tab.validate(text, out.replace("table 2", "table 1"), 5, {"R1_1": "curve_0000.table"})
    with pytest.raises(ValueError):
        tab.validate(text, out.replace("2*3 5", "2*4 5"), 5, {"R1_1": "curve_0000.table"})


def test_no_silent_coverage_changes(tab):
    row = "pair_coeff 1 2 table system.table C0\n"
    for malformed in (
        row + row,
        row.replace(" 2 ", " 3 "),
        row.replace(" 1 ", " 1*2 "),
        row.replace("C0", "../C0"),
        row.replace(" 2 ", " 0 "),
        row + "jump SELF system.table\n",
        row + "pair_coeff 2 2 table other.table C2\n",
    ):
        with pytest.raises(ValueError):
            tab.convert(malformed, 2, {"C0": "system.table"}, "ranges")
    with pytest.raises(ValueError):
        tab.convert(row, 2, {"C0": "system.table", "C2": "system.table"}, "ranges")


def test_no_stale_hash_or_partial_output(tmp_path, tab):
    src = tmp_path / "src"
    old = fixture(src, tab)
    path = src / "system.table"
    for changed in (
        old[path.name].replace("C1", "C0"),
        old[path.name].replace("N 2", "N 3"),
        old[path.name].replace("real", "metal"),
        old[path.name].replace(" FPRIME -1 0", ""),
        old[path.name].replace("0.45", "nan"),
        old[path.name].replace("2 12 0 0", "2 0.4 0 0"),
        old[path.name].replace("2 12 0 0", "2 12 0 0 8"),
        old[path.name].replace("\n\nC1", "\nC1"),
        old[path.name].replace("\n\nC1", "\n\n\nC1"),
        old[path.name][:-10],
    ):
        path.write_text(changed)
        with pytest.raises(ValueError):
            tab.curves(path)
        with pytest.raises(ValueError):
            tab.compile_deck(src, tmp_path / "out")
        assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError):
        tab.compile_deck(src, src / "dest")


def test_converter_reads_a_complete_typed_system(tab, tmp_path):
    root = tmp_path / "bad"
    files = fixture(root, tab)
    assert tab.source(root)[-1] == 5
    # A valid checksum and a correct header cannot authorize duplicate IDs.
    path = root / "system.data"
    path.write_text(files[path.name].replace("5 1 5 0 ", "1 1 5 0 "))
    stamp = root / "deck.json"
    deck = json.loads(stamp.read_bytes())
    deck["files"][path.name] = tab.digest(path)
    stamp.write_text(json.dumps(deck))
    with pytest.raises(ValueError):
        tab.source(root)


def test_section_and_cluster_dump_readers_verify_time_columns_and_remapping(tab, tmp_path):
    run = importlib.import_module("native_sections_bench")
    replay = importlib.import_module("replay_static_cluster")
    dump = tmp_path / "frames.dump"
    one = (
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\n"
        "ITEM: BOX BOUNDS ff ff ff\n0 7\n0 7\n0 7\n"
        "ITEM: ATOMS id x y z fx fy fz\n"
        "1 1 2 3 4 5 6\n2 2 3 4 -4 -5 -6\n"
    )
    mapping = [dict(input_ids=[2, 1], engine_first=1)]
    dump.write_text(one)
    assert replay.forces(dump, mapping) == [[-4, -5, -6], [4, 5, 6]]
    with pytest.raises(ValueError):
        replay.forces(
            dump, [dict(input_ids=[2], engine_first=1), dict(input_ids=[1], engine_first=1)]
        )
    two = one + one.replace("TIMESTEP\n0", "TIMESTEP\n5")
    dump.write_text(two)
    run.check_dump(dump, [0, 5], 2)
    with pytest.raises(ValueError):
        replay.forces(dump, mapping)
    for times, count in (([0], 2), ([0, 4], 2), ([0, 5], 3)):
        with pytest.raises(ValueError):
            run.check_dump(dump, times, count)
    for bad in (
        one.replace("2 2 3 4", "1 2 3 4"),
        one.replace("1 1 2 3", "1 nan 2 3"),
        one.replace("fx fy fz", "fx fy energy"),
    ):
        dump.write_text(bad)
        with pytest.raises(ValueError):
            run.check_dump(dump, [0], 2)
        with pytest.raises(ValueError):
            replay.forces(dump, mapping)
    full = (
        one.replace("id x y z", "id mol type q xu yu zu")
        .replace("1 1 2 3", "1 1 2 0.5 1 2 3")
        .replace("2 2 3 4", "2 1 1 -0.5 2 3 4")
    )
    dump.write_text(full)
    run.check_dump(dump, [0], 2)
    with pytest.raises(ValueError):
        replay.forces(dump, mapping)
