"""Tests for static periodic charge-penetration inputs and their independent checks."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch

import packed


@pytest.fixture
def scripts(monkeypatch):
    base = Path(packed.__file__).parent
    for sub in ("scaling", "routed", "penetration", "periodic"):
        monkeypatch.syspath_prepend(str(base / sub))
    return importlib.import_module


def exporter(scripts):

    return scripts("periodic_cloud")


def test_request_fails_closed(scripts):
    api = exporter(scripts)
    flags = dict(permanent_rank=0, polarization=False, penetration=True)
    spec = dict(
        profile=api.FULL_PROFILE,
        mode="direct",
        interactions=["electrostatics"],
        electrostatics=flags,
        net_charge=0,
    )
    on, request = api.choice(spec)
    assert on and "interactions" not in request and "electrostatics" not in request
    assert not api.choice(dict(spec, electrostatics=dict(flags, penetration=False)))[0]
    for patch in [
        dict(interactions=[]),
        dict(net_charge=False),
        dict(net_charge=1),
        dict(mode="projected"),
        *[
            dict(electrostatics=dict(flags, **x))
            for x in [
                dict(penetration=1),
                dict(polarization=True),
                dict(permanent_rank=False),
                dict(permanent_rank=1),
                dict(extra=True),
            ]
        ],
    ]:
        with pytest.raises(ValueError):
            api.choice(dict(spec, **patch))


def test_point_path_skips_shells_and_checks_equivalence(scripts):
    api = exporter(scripts)

    class Point:
        def direct(self, g):
            return torch.tensor([-0.8, 0.4, 0.4], dtype=torch.double)

        def __call__(self, g):
            raise AssertionError("The point path must not decode shells")

    model = api.PhysicalSites(Point(), False)
    model({"equivalent": torch.tensor([1, 0, 0])})
    assert model.tables == [[dict(q_e=q) for q in (-0.8, 0.4, 0.4)]]
    with pytest.raises(ValueError, match="equivalent"):
        model({"equivalent": torch.tensor([0, 0, 0])})


def test_physical_sites_collapse_and_grid(scripts):
    api = exporter(scripts)

    class Net:
        slots = torch.tensor([0, 1, 2])

        def __call__(self, g):
            return dict(
                charge=torch.tensor([-0.75, 0.375, 0.375], dtype=torch.double),
                valence=torch.tensor([6.75, 0.625, 0.625], dtype=torch.double),
                shell_inverse_width=torch.tensor(
                    [[31.0, 4.513], [5.004, 0], [5.004, 0]], dtype=torch.double
                ),
            )

    model = api.PhysicalSites(Net(), True)
    model({"equivalent": torch.tensor([1, 0, 0]), "z": torch.tensor([2, 1, 1])})
    assert [x["core_e"] for x in model.tables[0]] == [6.0, 1.0, 1.0]
    np.testing.assert_allclose(
        [x["k_inv_A"] for x in model.tables[0]], [4.525, 5.0, 5.0], rtol=0, atol=1e-15
    )


def test_overlay_weights_and_coupling(scripts, tmp_path):
    api = exporter(scripts)
    deck = object.__new__(api.Input)
    deck.special = "special_bonds lj 0 0 0.5 coul 0 0 0.83333333333333337"
    deck.bonded = "bond_style harmonic\n"
    deck.files = {
        "system.in": b"  pair_modify  shift\tyes table 0 # safe\n",
        "system.in.init": b"units real\n",
    }
    deck.dielectric = 1.0
    sites = {
        1: dict(sigma=1.0, epsilon=0.04, q_e=0.4, core_e=1.0, k_inv_A=4.5),
        2: dict(sigma=3.0, epsilon=0.16, q_e=-0.8, core_e=6.0, k_inv_A=4.475),
    }
    result = deck.settings(sites, tmp_path, True)
    txt = (tmp_path / "system.in.settings").read_text().splitlines()
    assert txt[0] == deck.special
    assert txt[1].startswith("pair_style hybrid/overlay lj/cut/coul/long 10 table spline ")
    assert txt[2] == "pair_modify pair table special lj 0 0 0.83333333333333337"
    assert len(result) == 3 and result[1]["sigma"] == 2 and result[1]["epsilon"] == 0.08
    assert (
        "pair_modify pair lj/cut/coul/long shift yes table 0"
        in (tmp_path / "system.in").read_text()
    )
    assert len(list((tmp_path / "tables").glob("*.table"))) == 3
    for p in result:
        a = np.loadtxt(tmp_path / p["file"], skiprows=5)
        assert a.shape == (p["knots"], 4) and a[0, 1] == 0.55
        np.testing.assert_array_equal(a[-1, 1:], [10.0, 0.0, 0.0])
        assert (np.diff(a[:, 1]) > 0).all()
    compact = tmp_path / "compact"
    compact.mkdir()
    with pytest.raises(ValueError, match="grid"):
        deck.settings(sites, compact, True, length=1025)
    with pytest.raises(ValueError, match="grid"):
        deck.settings(sites, compact, False, length=2049)
    assert deck.settings(sites, compact, True, length=2049) == result
    smaller = (compact / "system.in.settings").read_text()
    assert "table spline 2049" in smaller
    assert (
        smaller.replace("spline 2049", "spline 16385")
        == (tmp_path / "system.in.settings").read_text()
    )
    for p in result:
        assert (compact / p["file"]).read_bytes() == (tmp_path / p["file"]).read_bytes()


def test_independent_energy_and_gradient(scripts):
    grid = scripts("short_table")
    verify = scripts("periodic_verify")
    x = torch.tensor(
        [0.55, 0.9, 1.7, 2.15, 6.1, 7.9999, 8.0, 8.01, 8.7, 9.3, 9.99, 10.0, 11.0],
        dtype=torch.double,
        requires_grad=True,
    )
    for alpha in [4.5, 4.475, 5.0]:
        a = torch.tensor([-0.8, 6.0, 4.5], dtype=torch.double).repeat(len(x), 1)
        b = torch.tensor([0.375, 1.0, alpha], dtype=torch.double).repeat(len(x), 1)
        e = verify.electrostatic_energy(x, a, b)
        f = -torch.autograd.grad(e.sum(), x)[0]
        obs = grid.interaction(
            x.detach().numpy(), (6.0, 6.8, 4.5), (1.0, 0.625, alpha), verify.DIEL
        )
        np.testing.assert_allclose(obs[0], e.detach().numpy(), rtol=2e-9, atol=2e-8)
        np.testing.assert_allclose(obs[1], f.numpy(), rtol=2e-9, atol=5e-8)
        np.testing.assert_array_equal(np.array(obs)[:, -2:], 0.0)
    with pytest.raises(ValueError):
        grid.interaction(0.0, (6.0, 6.8, 4.5), (1.0, 0.625, 4.5), 1.0)
    with pytest.raises(ValueError):
        grid.parameters(dict(q_e=1.0, core_e=1.0, k_inv_A=4.2))


def test_minimum_image_shortest_bond_distances(scripts):
    verify = scripts("periodic_verify")
    x = np.array([[0, 0, 0], [43.8, 0, 0], [44.05, 0, 0], [20, 0, 0]])
    i, j, d, r = verify.edges(x, 0.3)
    assert len(i) == len(j) == 3
    np.testing.assert_allclose(sorted(r), [0.05, 0.2, 0.25], atol=1e-12, rtol=0)
    chain = [(0, 1), (1, 2), (2, 3), (3, 4)]
    depth = verify.topological_depth(6, chain)
    assert depth[0, 3] == 3 and (0, 4) not in depth and (4, 5) not in depth
    cycle = verify.topological_depth(6, chain + [(0, 3)])
    assert cycle[0, 3] == 1 and cycle[0, 4] == 2
    with pytest.raises(ValueError):
        verify.topological_depth(6, chain + [(1, 0)])


def test_molecular_exclusions_and_nearest_contact(scripts):
    verify = scripts("periodic_verify")
    contact = scripts("periodic_contacts")
    x = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [43.25, 0.0, 0.0]])
    mol = np.array([1, 1, 1, 2])
    report = contact.nearest(
        x, mol, np.array([True, False, False, False]), np.array([False, True, True, True])
    )
    assert report["min"] == 0.75 and report["count"] == 1 and report["lt12"] == 1
    atoms = np.c_[
        np.arange(1, 5), [1, 1, 1, 1], [1] * 4, [0.1] * 4, np.arange(4), np.zeros((4, 2))
    ]
    ref, total = verify.reference(
        atoms, np.array([[0, 1], [1, 2], [2, 3]]), {"1": dict(q_e=0.1, core_e=1.0, k_inv_A=5.0)}
    )
    assert total["active"] == 1 and total["pairs"] == [0, 3, 2, 1, 0]
    np.testing.assert_allclose(ref[0], -ref[-1], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(ref[1:3], 0.0)


def test_split_preserves_type_indices_beyond_nine_and_topology(scripts, tmp_path):
    api = exporter(scripts)
    mp = scripts("molpy")
    f = mp.Frame(box=mp.Box.cube(44.0))
    n = 12
    ids = np.arange(1, n + 1, dtype=np.uint64)
    f.coords = np.column_stack([ids.astype(float), np.zeros(n), np.ones(n)])
    atoms = f["atoms"]
    for key, values in {
        "id": ids,
        "mol_id": np.ones_like(ids),
        "type_id": 1 + (ids % 2),
        "mass": np.where(ids % 2, 12.011, 1.008),
        "charge": np.zeros(n),
    }.items():
        atoms[key] = values
    f["bonds"] = {
        "atomi": ids[:-1] - 1,
        "atomj": ids[:-1],
        "type_id": np.ones(n - 1, np.uint64),
    }
    f["angles"] = {
        "atomi": ids[:-2] - 1,
        "atomj": ids[:-2],
        "atomk": ids[1:-1],
        "type_id": np.ones(n - 2, np.uint64),
    }
    raw = api.frames.encode(f, amoeba=False, type_labels={"atoms": ["H", "C"]})
    (tmp_path / "system.data").write_bytes(raw)
    (tmp_path / "system.in.init").write_text(
        "units real\natom_style full\nboundary p p p\nneighbor 2 bin\n"
    )
    (tmp_path / "system.in").write_text("""include system.in.init
read_data system.data
include system.in.settings
dielectric 1
pair_modify shift yes table 0
kspace_style ewald 1e-7
thermo_style custom step atoms pe ecoul elong
thermo_modify norm no format float %.17g
run 0
""")
    (
        tmp_path / "system.in.settings"
    ).write_text(f"""special_bonds lj 0 0 0.5 coul 0 0 {api.COUL14}
pair_style lj/cut/coul/long 10
pair_modify mix arithmetic
pair_coeff H H 0.1 2
pair_coeff C C 0.2 3
bond_style harmonic
bond_coeff 1 50 1
angle_style harmonic
angle_coeff 1 10 112
""")
    deck = api.Input(tmp_path)
    mapping = {"atoms": {str(i + 1): dict(template="one", site=i) for i in range(n)}}
    sites = [dict(q_e=(i - 5.5) / 16, core_e=6.0, k_inv_A=4.0) for i in range(n)]
    output, params = deck.split(mapping, {"one": sites})
    assert len(params) == n
    api.verify(raw, output, [p["q_e"] for p in sites], params)
    check = mp.io.read_lammps_data(output, atom_style="full")
    np.testing.assert_array_equal(check["atoms"]["type_id"], ids)
    np.testing.assert_array_equal(check["atoms"]["type"], [f"cloud{i}" for i in ids])
    np.testing.assert_array_equal(check["atoms"]["mass"], f["atoms"]["mass"])
    for key in ("bonds", "angles"):
        for col in f[key].keys():
            np.testing.assert_array_equal(check[key][col], f[key][col])
    np.testing.assert_array_equal(deck.frame["atoms"]["charge"], np.zeros(n))
