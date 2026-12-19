"""Apply an exported table even when physical atom lines are out of ID order."""

from __future__ import annotations

import json

import pytest


@pytest.fixture
def module():

    import bind_charges

    return bind_charges


RAW = b"""title
3 atoms # total
2 bonds

Atoms # full

3 71 2   0.222 1 0 0   0 0 0 # mapped B
1 71 1 -0.444 0 0 0 0 0 0
2\t71\t2 0.222 0 1 0 1 0 -1

Bonds

1 1 2 1
2 1 1 3

Angles

1 1 2 1 3
"""
SITES = {1: (8, -0.5, "W", 1, 1), 2: (1, 0.25, "W", 1, 2), 3: (1, 0.25, "W", 1, 3)}
TYPES = {"1": 8, "2": 1}
EDGES = {(1, 2), (1, 3)}


def test_charge_only(module):
    test = RAW.replace(b"\n", b"\r\n")
    new = module.apply(test, SITES, EDGES, TYPES)
    assert new == test.replace(b"-0.444", b"-0.5").replace(b"0.222", b"0.25")
    assert module.apply(new, SITES, EDGES, TYPES) == new


@pytest.mark.parametrize(
    "old,new",
    [
        (b"Atoms # full", b"Atoms # charge"),
        (b"3 atoms", b"2 atoms"),
        (b"2 bonds", b"1 bonds"),
        (b"1 1 2 1", b"1 1 3 2"),
        (b"2 1 1 3", b"1 1 1 3"),
        (b"3 71 2", b"1 71 2"),
        (b"3 71 2", b"3 72 2"),
        (b"3 71 2", b"3 71 1"),
        (b"0.222", b"NaN"),
        (b"0 0 0 #", b"X 0 0 #"),
        (b"Angles", b"4 1 1 3\nAngles"),
        (b"Angles", b"Bonds"),
    ],
)
def test_reject_wrong_map(module, old, new):
    with pytest.raises(ValueError):
        module.apply(RAW.replace(old, new), SITES, EDGES, TYPES)


def test_single_site_no_bonds(module):
    raw = b"title\n1 atoms\n\nAtoms # full\n\n1 93 2 0 1 1 1\n"
    assert module.apply(raw, {1: (17, -1.0, "ion", 1, 1)}, set(), {"2": 17}) == raw.replace(
        b"2 0", b"2 -1"
    )
    with pytest.raises(ValueError):
        module.load(b'{"2":17,"2":17}')


def test_binding_is_atomic(module, tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    template = dict(name="W", smiles="[O:1]([H:2])[H:3]", ids=[[1, 2, 3]])
    request = dict(
        profile="lammps-real-fixed-table-v1",
        templates=[template],
        net_charge=0,
        electrostatics=dict(polarization=False, permanent_rank=0, penetration=False),
    )
    info = dict(z=[8, 1, 1], q_e=[-0.5, 0.25, 0.25], formal=0, molecules=1)
    (records / "request.json").write_text(json.dumps(request))
    (records / "templates.json").write_text(json.dumps({"W": info}))
    table = records / "charges.tsv"
    table.write_text(
        "id\tatomic_number\tq_e\ttemplate\tcopy\tmap\n"
        + "".join("\t".join(map(str, (k, *r))) + "\n" for k, r in SITES.items())
    )
    native = tmp_path / "native/charges.in"
    native.parent.mkdir()
    native.write_text(
        '# static\nif "$(count(all)) != 3" then "quit 1"\n'
        + "".join(f"set atom {k} charge {r[1]:.17g}\n" for k, r in SITES.items())
    )
    summary = dict(
        model="b8m",
        profile=request["profile"],
        molecules=1,
        records={p.name: module.checksum(p.read_bytes()) for p in records.iterdir()},
        native={"charges.in": module.checksum(native.read_bytes())},
    )
    (tmp_path / "export.json").write_text(json.dumps(summary))
    source = tmp_path / "system.data"
    source.write_bytes(RAW)
    types = tmp_path / "types.json"
    types.write_text(json.dumps(TYPES))
    dest = tmp_path / "out.data"
    report = module.bind(tmp_path, source, types, dest)
    assert (report["atoms"], report["bonds"]) == (3, 2)
    assert source.read_bytes() == RAW and module.checksum(dest.read_bytes()) == report["output"]
    with pytest.raises(ValueError):
        module.bind(tmp_path, source, types, source)
    table.write_text(table.read_text().replace("0.25", "0.37"))
    spare = tmp_path / "spare"
    with pytest.raises(ValueError, match="receipt"):
        module.bind(tmp_path, source, types, spare)
    assert not spare.exists()


@pytest.mark.parametrize(
    "bad",
    [
        RAW.replace(b"3 atoms", b"3 atoms\n3 atoms"),
        RAW.replace(b"2 bonds", b"2 bonds\n2 bonds"),
        RAW.replace(b"1 1 2 1", b"1 1 1 3"),
        RAW.replace(b"0.222 1", b"0.222 inf"),
        RAW.replace(b"0 -1", b"0 -2.5"),
        RAW.replace(b"1 1 2 1", b""),
        RAW + b"\nAtoms # full\n",
        RAW.replace(b"3 atoms", b""),
        RAW.replace(b"2 bonds", b""),
    ],
)
def test_stream_rejects_invalid_counts_or_rows(module, bad):
    with pytest.raises(ValueError):
        module.apply(bad, SITES, EDGES, TYPES)


def test_unchanged_crlf_trailing_data_and_comments(module):
    raw = RAW.replace(b"3 71 2   0.222", b"  3 \t 71  2\t+2.22000E-1").replace(
        b"# mapped B", b"# mapped B 0.222"
    )
    raw = raw.replace(b"Atoms # full", b"Atom Type Labels\n\n1 oxygen\n2 hydrogen\n\nAtoms # full")
    raw = raw.replace(b"\n", b"\r\n") + b"\r\nVelocities\r\n\r\n2 0.222 0 0"
    expected = (
        raw.replace(b"-0.444", b"-0.5")
        .replace(b"+2.22000E-1", b"0.25")
        .replace(b"2 0.222 0 1", b"2 0.25 0 1")
    )
    assert module.apply(raw, SITES, EDGES, TYPES) == expected


def test_stream_does_not_materialize_the_data_file(module):
    import io

    class OnlyLines(io.BytesIO):
        def read(self, *args):
            raise AssertionError("Unexpected whole-file read")

        def readlines(self, *args):
            raise AssertionError("Unexpected intermediate line list")

    dest = io.BytesIO()
    # The streaming binding consumes its own copy of the expected bonds.
    b = module.DataBinding(SITES, set(EDGES), TYPES)
    assert b.rewrite(OnlyLines(RAW), dest) == module.checksum(RAW)
    assert dest.getvalue() == module.apply(RAW, SITES, EDGES, TYPES)


def test_copy_identity_is_bijective(module):
    raw = b"title\n2 atoms\n\nAtoms # full\n\n1 19 2 0 1 1 1\n2 19 2 0 2 2 2\n"
    sites = {1: (17, -1.0, "ion", 1, 1), 2: (17, -1.0, "ion", 2, 1)}
    with pytest.raises(ValueError):
        module.apply(raw, sites, set(), {"2": 17})
