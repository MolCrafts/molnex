"""Check a graph-only Fourier extension without a model checkpoint, quantum data or MD."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def modules(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    monkeypatch.syspath_prepend(str(root))
    return tuple(
        importlib.import_module("bond_harmonics." + n)
        for n in ("head", "fit", "preflight", "export")
    )


@pytest.fixture
def ethanol():
    row = dict(
        z=[6, 6, 8] + [1] * 6,
        net=0,
        q=[-0.2, 0.1, -0.5] + [0.1] * 6,
        bonds=[[0, 1], [1, 2], [0, 3], [0, 4], [0, 5], [1, 6], [1, 7], [2, 8]],
    )
    terms = [[i, 1, 2, l, 0.2, 1, 3] for i in (4, 5, 6) for l in (3, 7, 8)]
    terms.extend([[i, 2, 3, 9, 0.25, -1, 3] for i in (1, 7, 8)])
    return row, terms


def test_methyl_selection_and_graph_equivariance(modules, ethanol):
    head, _, pre, _ = modules
    spec = head.paths(*ethanol)
    assert spec.atoms.shape == (12, 4)
    assert np.all(spec.features[:9, :2] == 0)
    assert np.all(spec.features[:9, :, 6:] == 0)
    assert np.all(spec.features[9:, :, :6] == 0)
    np.testing.assert_allclose(spec.features[:9, 2, 0].sum(), 1.0)
    np.testing.assert_allclose(spec.features[9:, :, 6].sum(0), 1.0)
    assert pre.symmetry(*ethanol) < 1e-12
    with pytest.raises(ValueError, match="Invalid readout"):
        head.coefficients(spec, np.zeros(head.SHAPE, dtype=np.float32))


def test_reject_ambiguous_and_out_of_scope_paths(modules, ethanol):
    head, *_ = modules
    row, terms = ethanol
    with pytest.raises(ValueError, match="one term"):
        head.paths(row, terms[:-1])
    with pytest.raises(ValueError, match="duplicated"):
        head.paths(row, terms[:-1] + [[*terms[0][:4][::-1], *terms[0][4:]]])
    with pytest.raises(ValueError, match="threefold"):
        head.paths(row, terms[:-1] + [[*terms[-1][:-1], 2]])
    with pytest.raises(ValueError, match="neutral"):
        head.paths(dict(row, net=1), terms)
    with pytest.raises(ValueError, match="Invalid graph"):
        head.paths(dict(row, bonds=[*row["bonds"], [1, 0]]), terms)
    with pytest.raises(ValueError, match="saturated"):
        head.paths(dict(row, bonds=row["bonds"][:-1]), terms)
    with pytest.raises(ValueError, match="Uncalibrated center"):
        head.paths(
            dict(z=[1, 8, 8, 1], q=[0.0] * 4, net=0, bonds=[[0, 1], [1, 2], [2, 3]]),
            [[1, 2, 3, 4, 1.0, 1, 3]],
        )


def test_energy_rotation_gradient_and_full_graph(modules, ethanol):
    head, _, pre, _ = modules
    spec = head.paths(*ethanol)
    rng = np.random.default_rng(321)
    xyz = rng.normal(size=(3, 9, 3))
    w = rng.normal(size=head.SHAPE)
    e, f = head.predict(xyz, spec, w)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    e2, f2 = head.predict(xyz @ rot + np.array([6.0, -3.0, 7.0]), spec, w)
    np.testing.assert_allclose(e, e2, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(f @ rot, f2, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(f.sum(1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.cross(xyz, f).sum(1), 0.0, atol=1e-12)
    h, features, weights, atoms, x = map(
        torch.from_numpy, (spec.host, spec.features, w, spec.atoms, xyz)
    )
    amp = head.amplitudes(features, weights)
    for fn, args in [
        (head.export, (h, features, weights)),
        (head.energy_and_force, (x, atoms, amp)),
    ]:
        assert pre.compile_test(fn, args)["breaks"] == 0
    assert torch.autograd.gradcheck(
        head.delta, (x[:1].requires_grad_(), atoms, amp.requires_grad_())
    )
    with pytest.raises(ValueError, match="Degenerate"):
        head.predict(np.zeros_like(xyz), spec, w)


def test_periodic_bound_and_exact_ridge_solution(modules):
    head, fit, *_ = modules
    shifts = np.array([-3.0, 1.0, 6.0])
    triples = np.arange(8)[None, :] + shifts[:, None]
    assert fit.floor(triples.ravel()) == pytest.approx(3.0)
    assert fit.floor(np.tile(np.arange(8), 3)) == 0.0
    with pytest.raises(ValueError):
        fit.floor(triples)
    n = np.prod(head.SHAPE)
    a = np.stack([np.eye(n)] * 2, axis=1)
    w = np.arange(float(n))
    for mode in head.MODES:
        mask = head.selection(mode)
        result, info = fit.solve(a, a @ w, mode)
        np.testing.assert_allclose(
            result, mask * w.reshape(head.SHAPE) / (1 + fit.PENALTY * n / 2)
        )
        assert info["rank"] == mask.sum()
        assert info["gradient"] < 1e-10


def test_native_template_offsets_and_host_validation(modules, ethanol):
    head, _, _, export = modules
    row, terms = ethanol
    params = dict(
        base=head.R1,
        frozen=head.BASE,
        permanent_rank=2,
        polarization=True,
        penetration=True,
        scale14=export.FIXED,
        templates={"eth": row, "wat": {"z": [8, 1, 1]}},
        harmonic={"eth": {"dihedrals": terms}, "wat": {"dihedrals": []}},
        instances=[
            dict(name=k, molecule=j + 1, start_id=i)
            for j, (k, i) in enumerate([("eth", 1), ("wat", 10), ("eth", 13)])
        ],
    )
    data = (
        "title\n21 atoms\n24 dihedrals\n1 atom types\n2 dihedral types\n"
        "0 30 xlo xhi\n0 30 ylo yhi\n0 30 zlo zhi\n\nMasses\n\n1 12.01\n\nAtoms # amoeba\n\n"
    )
    for i in range(1, 22):
        data += f"{i} {1 if i <= 9 else 2 if i <= 12 else 3} 1 0 {i} 0 0\n"
    data += "\nDihedrals\n\n"
    for offset, prior in [(0, 0), (12, 12)]:
        for i, t in enumerate(terms):
            data += (
                " ".join(map(str, [i + prior + 1, 1 + (i >= 9), *[j + offset for j in t[:4]]]))
                + "\n"
            )
    data += "\nVelocities\n\n" + "".join(f"{i} 1 2 3\n" for i in range(1, 22))
    data += "\nTinker Types\n\n" + "".join(f"{i} 1\n" for i in range(1, 22))
    script = (
        "dihedral_style harmonic\ndihedral_coeff 1 0.2 1 3\ndihedral_coeff 2 0.25 -1 3\nrun 0\n"
    )
    w = np.random.default_rng(91).normal(size=head.SHAPE)
    new, new_in, values = export.rewrite(params, data, script, w)
    assert values["wat"] == [] and len(values["eth"]) == 12
    assert new_in.startswith("dihedral_style multi/harmonic\n") and new_in.endswith("run 0\n")
    restored = export.mp.io.read_lammps_data(new.encode(), atom_style="amoeba")
    for key, val in (("vx", 1.0), ("vy", 2.0), ("vz", 3.0), (export.frames.TINKER, 1)):
        np.testing.assert_array_equal(restored["atoms"][key], np.full(21, val))
    t = restored["dihedrals"]
    parsed = np.column_stack(
        (
            np.arange(1, 25),
            t["type_id"],
            *[t[k] + 1 for k in ("atomi", "atomj", "atomk", "atoml")],
        )
    )
    assert len(parsed) == 24 and len(set(parsed[:, 1])) > 1
    np.testing.assert_array_equal(parsed[:12, 1], parsed[12:, 1])
    np.testing.assert_array_equal(parsed[:12, 2:] + 12, parsed[12:, 2:])
    with pytest.raises(ValueError, match="atom order"):
        export.rewrite(params, data.replace("4 1 2 3", "4 2 1 3", 1), script, w)
    with pytest.raises(ValueError, match="host coefficient"):
        export.rewrite(params, data, script.replace("0.25", "0.5"), w)
    for change in [
        dict(permanent_rank=0),
        dict(scale14={}),
        dict(frozen="other"),
        dict(torsion_residual={}),
        dict(polarization=False),
    ]:
        with pytest.raises(ValueError, match="60A P2"):
            export.rewrite(dict(params, **change), data, script, w)


def test_projections_isolate_only_the_coupled_surface(modules):
    sc = importlib.import_module("bond_harmonics.score")
    # The row and column means of a product of zero-mean vectors vanish exactly.
    a, b = (np.arange(12) - 5.5)[:, None], (np.arange(8) - 3.5)[None, :]
    xy = a * b
    e = xy + 2 * a + 5 * b - 19
    t = np.stack((a + 2.0 * b, b + 3.0 * a), axis=-1).reshape(-1, 2)
    de, dt = sc.mixed(e.ravel(), t)
    np.testing.assert_allclose(de, xy.ravel(), atol=1e-12)
    np.testing.assert_allclose(dt[:, 0], np.tile((2 * b).ravel(), 12), atol=1e-12)
    np.testing.assert_allclose(dt[:, 1], np.repeat((3 * a).ravel(), 8), atol=1e-12)
    with pytest.raises(ValueError, match="Partial"):
        sc.mixed(e.ravel()[:-1], t)


def test_minimum_uses_wrapped_distance_and_quantum_cost(modules):
    sc = importlib.import_module("bond_harmonics.score")
    ref = dict(energy=[-1.0] + [1.0] * 22 + [-0.75])
    obs = dict(energy=[-0.5] + [0.0] * 22 + [-1.5])
    m = sc.minimum("ethanol-CO", obs, ref)
    assert m == dict(deg=[352.5], difference=[15.0], cost=0.25, predicted_cost=1.0)


def test_public_host_uses_calibration_terms_only(modules, ethanol):
    check = importlib.import_module("bond_harmonics.apply").check_host
    row, terms = ethanol
    for t in terms:
        if t[1] == 1:
            t[4] = 0.09 if t[3] == 3 else 1.4 / 9
        else:
            t[4] = 0.06 if t[0] == 1 else 0.123
            t[5] = 1
    check(row, terms)
    check(row, [list(reversed(t[:4])) + t[4:] for t in terms[::-1]])
    check(dict(z=[8, 1, 1]), [])
    terms[0][4] += 0.01
    with pytest.raises(ValueError, match="Incompatible host torsion"):
        check(row, terms)
    with pytest.raises(ValueError, match="spectator"):
        check(row, [])
