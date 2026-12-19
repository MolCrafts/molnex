"""Verify the projection algebra without training data, archived executables or checkpoints."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from molzoo.general_ff import bond_moments as bm
from molzoo.general_ff import (
    calibration,
    chemistry,
    graph,
    moment_projection,
    physics,
    projection,
    separated,
    vdw,
)

OPTIONS = projection.Settings(0.6, "slopes", True)
ALTERNATIVE = vdw.INITIAL * [1.01, 1.0]


def ensemble(smiles, n=6):
    _, mol = chemistry.prepare(smiles)
    state = np.zeros((mol.n_atoms, 513))
    state[:, 0] = np.linspace(-0.11, 0.11, mol.n_atoms)
    g = graph.build(mol, state, vdw.INITIAL)
    x = chemistry.coordinates(mol, seed=137)
    poses = x + np.random.default_rng(55).normal(0, 0.018, (n, *x.shape))
    c = physics.prior(g)
    b, a, t, _ = physics.split(g, c)
    b[:, 1] = np.cos(b[:, 0]) * 3
    a[:, 1] = np.where(g.angle.seed[:, 2] == 0, 0, np.sin(a[:, 0]))
    t += 0.008 * np.cos(np.arange(t.size).reshape(t.shape))
    return g, c, poses


@pytest.mark.parametrize("smiles", ["[H][H]", "O", "CC#N", "CC(=O)O", "c1ccccc1"])
@pytest.mark.parametrize("style", physics.PROFILES)
def test_energy_force_design_and_frame_scatter(smiles, style):
    g, c, x = ensemble(smiles)
    profile = physics.PROFILES[style]
    target, values, _ = projection.project(g, c, profile, ALTERNATIVE, OPTIONS)
    e, f = physics.evaluate(target, x, values, profile)
    pairs, force = physics.nonbonded(target, x, profile)
    np.testing.assert_array_equal(e[:, 4:], pairs)
    if smiles == "[H][H]":
        assert g.counts == (1, 0, 0, 0)
        assert not np.any(e[:, 1:]) and not np.any(force)
    elif smiles == "O":
        assert g.counts == (1, 1, 0, 0)
        assert not np.any(e[:, 2:]) and not np.any(force)
    elif smiles == "c1ccccc1":
        assert len(g.proper.owner) > g.proper.count and g.improper.count > 0
    # The final padding column is available to the caller for a response vector.
    workspace = np.full((*x.shape, len(values) + 1), np.nan)
    de, df = physics.design(target, x, profile, storage=workspace)
    assert np.shares_memory(workspace, df) and not np.any(workspace[..., -1])
    np.testing.assert_allclose(df @ values + force, f, rtol=1e-12, atol=2e-10)
    np.testing.assert_allclose(np.diff(de @ values), np.diff(e[:, :4].sum(1)), atol=1e-10)
    for frame, expected in zip(x, f, strict=True):
        _, single = physics.evaluate(target, frame[None], values, profile)
        np.testing.assert_allclose(single[0], expected, atol=1e-10)


@pytest.mark.parametrize("profile", physics.PROFILES.values())
def test_cartesian_derivatives_and_rigid_motion(profile):
    g, c, x = ensemble("CC(=O)O", 2)
    assert min(g.counts) > 0
    g, c, _ = projection.project(g, c, profile, ALTERNATIVE, OPTIONS)
    energy, force = physics.evaluate(g, x, c, profile)
    # Each coordinate is independently perturbed in a single vectorized call.
    step = 1e-6
    delta = np.eye(x[0].size).reshape(-1, *x.shape[1:]) * step
    displaced = x[0] + np.concatenate([delta, -delta])
    high, low = np.split(physics.evaluate(g, displaced, c, profile)[0].sum(1), 2)
    np.testing.assert_allclose((low - high) / (2 * step), force[0].ravel(), atol=5e-7, rtol=1e-7)
    np.testing.assert_allclose(force.sum(1), 0, atol=2e-10)
    np.testing.assert_allclose(np.cross(x, force).sum(1), 0, atol=2e-10)
    rotation = np.linalg.qr(np.random.default_rng(60).normal(size=(3, 3)))[0]
    rotated = x[::-1] @ rotation + [2.0, -7.0, 1.2]
    e, f = physics.evaluate(g, rotated, c, profile)
    np.testing.assert_allclose(e, energy[::-1], atol=1e-10, rtol=1e-11)
    np.testing.assert_allclose(f, force[::-1] @ rotation, atol=1e-10, rtol=1e-11)


class FixedMoments:
    @staticmethod
    def estimate(g):
        length, k, _ = g.bond.seed.T
        return length + 0.01, 0.60 / (2 * k)


@pytest.mark.parametrize("profile", [physics.GAFF2, physics.OPLS])
@pytest.mark.parametrize("method", ["standard", "moments", "separated"])
def test_calibration_matches_direct_morse_diagnostics(profile, method):
    g, c, x = ensemble("CC(=O)O")
    args = g, c, profile, ALTERNATIVE, OPTIONS
    old = c.copy()
    _, start, _ = projection.project(*args)
    if method == "standard":
        target, result, proof = projection.calibrated(*args, calibration=x)
    elif method == "moments":
        rule = moment_projection.Method(0, 0, 0.75, 1, 1)
        target, result, proof = moment_projection.project(
            *args, FixedMoments, {"calibrated": vars(rule)}, x
        )
    else:
        rule = separated.Rule(0.01, 0.75, 1, 1)
        target, result, proof = separated.project(*args, FixedMoments, rule, x)
    np.testing.assert_array_equal(c, old)
    assert proof["calibration_frames"] == len(x)
    ref = physics.evaluate(g, x, c)
    direct = projection.metrics(ref, physics.evaluate(target, x, result, profile))
    np.testing.assert_allclose(
        proof["calibration_in_sample_E_F_Fvec_joint"], direct, atol=2e-11, rtol=1e-11
    )
    if method == "standard":
        original = projection.metrics(ref, physics.evaluate(target, x, start, profile))
        assert direct[-1] <= original[-1] + 1e-11
        bound, rank = projection.floor(target, x, start, profile, ref)
        assert rank > 0 and bound[-1] <= direct[-1] + 1e-11
    for coeff, group, rad in [(0, g.bond, 0.025), (1, g.angle, 0.060)]:
        before = physics.split(target, start, profile)[coeff]
        after = physics.split(target, result, profile)[coeff]
        r0, k0 = physics.equilibrium(group, before, False)
        r, k = physics.equilibrium(group, after, False)
        assert np.all(abs(r - r0) <= rad + 1e-12)
        assert np.all((0.65 - 1e-12 <= k / k0) & (k / k0 <= 1.35 + 1e-12))
    assert np.all(physics.split(target, result, profile)[3] >= 0)


def test_symmetry_pools_population_moments_across_frames_and_sites():
    g, _, x = ensemble("C")
    assert g.bond.count == 1 and len(g.bond.index) == 4
    i, j = g.bond.index.T
    lengths = np.linalg.norm(x[:, i] - x[:, j], axis=-1)
    poses = physics.Geometry(g, x)
    for a, b in (bm.measure(g, x), bm.observed(poses)):
        np.testing.assert_allclose(a, lengths.mean(), atol=1e-13)
        np.testing.assert_allclose(b, lengths.var(), atol=1e-13)


def test_regularization_path_preserves_linear_angle_and_surrogate():
    g, c, x = ensemble("CC#N")
    args = g, c, physics.OPLS, ALTERNATIVE, OPTIONS
    conversion = separated.Conversion.prepare(*args, x)
    linear = g.angle.seed[:, 2] == 0
    assert linear.any()
    reference = physics.evaluate(g, x, c)
    surrogate = conversion.reference
    np.testing.assert_allclose(surrogate[0][:, 1:], reference[0][:, 1:], atol=1e-12)
    for strength in separated.STRENGTH:
        y = conversion.compensate(strength)
        np.testing.assert_array_equal(physics.split(g, y, physics.OPLS)[1][linear, 1], 0)
        direct = projection.metrics(
            reference, physics.evaluate(conversion.target, x, y, physics.OPLS)
        )
        np.testing.assert_allclose(
            conversion.fit.metrics(y, source_shift=conversion.source_shift), direct, atol=1e-11
        )


def test_moment_state_is_authenticated_and_restore_preserves_rng(tmp_path):
    g, _, _ = ensemble("CCO")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(771)
        model = bm.Moments().float()
    path = tmp_path / "state.pt"
    torch.save(model.state_dict(), path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    before = torch.random.get_rng_state()
    restored = bm.restore(path, sha)
    assert torch.equal(before, torch.random.get_rng_state())
    assert not restored.training and not any(p.requires_grad for p in restored.parameters())
    np.testing.assert_array_equal(model.estimate(g), restored.estimate(g))
    with pytest.raises(ValueError, match="Changed"):
        bm.restore(path, "0" * 64)
    model.scale[0] = 0
    torch.save(model.state_dict(), path)
    with pytest.raises(ValueError, match="Invalid moments"):
        bm.restore(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_input_guards():
    g, c, x = ensemble("CCO")
    args = g, c, physics.OPLS, ALTERNATIVE, OPTIONS
    with pytest.raises(ValueError, match="Insufficient calibration"):
        projection.calibrated(*args, calibration=x[:1])
    with pytest.raises(ValueError, match="Internal"):
        projection.calibrated(g, c, physics.INTERNAL, ALTERNATIVE, OPTIONS, x)
    with pytest.raises(ValueError, match="Invalid regularization"):
        projection.refine(g, x, c, physics.GAFF2, physics.evaluate(g, x, c), strength=0)
    with pytest.raises(ValueError, match="Workspace"):
        physics.design(g, x, storage=np.empty((*x.shape, len(c))))
    with pytest.raises(ValueError, match="Coordinates"):
        physics.evaluate(g, x[0], c)
    with pytest.raises(ValueError, match="does not match bonds"):
        bm.observed(physics.Geometry(g, x * 10))
    i, j = g.pairs[0]
    x[0, i] = x[0, j]
    with pytest.raises(ValueError, match="Overlapping"):
        physics.evaluate(g, x, c)


def test_shared_design_is_local_to_one_graph_and_position_snapshot():
    g, c, x = ensemble("CC(=O)O")
    expected = x.copy()
    poses = projection.Ensemble(g, x)
    x[:] += 0.01 * np.sin(np.arange(x.size).reshape(x.shape))
    np.testing.assert_array_equal(poses.x, expected)
    assert not poses.x.flags.writeable
    for profile in (physics.OPLS, physics.GAFF2, physics.OPLS):
        design = poses.design(profile)
        for coeff, alt in ((c, ALTERNATIVE), (c * 1.1, vdw.INITIAL)):
            args = (g, coeff, profile, alt, OPTIONS)
            _, first, proof = projection.calibrated(*args, expected)
            _, reused, other = projection.calibrated(*args, poses)
            np.testing.assert_array_equal(first, reused)
            assert proof == other and poses.design(profile) is design
        _, altered, _ = projection.calibrated(*args, x)
        assert not np.array_equal(altered, reused)
    another_graph, _, _ = ensemble("CC(=O)O")
    with pytest.raises(ValueError, match="Unrelated"):
        projection.calibrated(another_graph, c, physics.GAFF2, ALTERNATIVE, OPTIONS, poses)


def test_local_gram_reduction_matches_dense_normal_equations():
    g, c, x = ensemble("CC(=O)Oc1ccccc1C(=O)O", 24)
    for profile in (physics.GAFF2, physics.OPLS):
        args = (g, c, profile, ALTERNATIVE, OPTIONS)
        batched = projection.Ensemble(g, x, batched=True)
        mat = batched.design(profile).mat
        assert mat.shape[0] >= 1024 and mat.shape[1] >= 192
        local = calibration._local_gram(mat, len(x), g, profile)
        np.testing.assert_allclose(local, mat.T @ mat, atol=1e-12, rtol=1e-12)
        _, exact, _ = projection.calibrated(*args, x)
        _, approx, _ = projection.calibrated(*args, batched)
        np.testing.assert_allclose(exact, approx, atol=1e-9, rtol=0)


@pytest.mark.parametrize("profile", [physics.GAFF2, physics.OPLS])
@pytest.mark.parametrize("limit", [1, 4])
def test_blocked_fit_preserves_one_global_energy_offset_and_bond_population(profile, limit):
    g, c, x = ensemble("CC(=O)O", 11)
    # Block means intentionally differ. A local energy offset per block would
    # erase the entire energy contribution when limit == 1.
    x *= np.linspace(0.97, 1.03, len(x))[:, None, None]
    plan = projection.calibration_plan(g, 1)
    row_cost = max(plan["dense_matrix_bytes"], plan["workspace_bytes_per_frame"])
    dense = projection.Ensemble(g, x)
    blocks = projection.Ensemble(g, x, matrix_budget=limit * row_cost)
    assert blocks.plan["max_block_frames"] <= limit
    assert blocks.plan["blocks"] == (len(x) + limit - 1) // limit
    assert blocks.design(profile).mat is None
    np.testing.assert_allclose(bm.observed(blocks), bm.observed(dense), atol=1e-13, rtol=1e-13)
    opts = g, c, profile, ALTERNATIVE, OPTIONS
    rules = {"calibrated": vars(moment_projection.Method(0.1, 0.1, 0.75, 0.75, 0.25))}
    methods = (
        (projection.calibrated, ()),
        (moment_projection.project, (FixedMoments, rules)),
        (separated.project, (FixedMoments, separated.Rule(0.01, 0.75, 1, 1))),
    )
    for fn, args in methods:
        _, expected, a = fn(*opts, *args, dense)
        _, result, b = fn(*opts, *args, blocks)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)
        key = "calibration_in_sample_E_F_Fvec_joint"
        np.testing.assert_allclose(b[key], a[key], rtol=0, atol=1e-10)
        assert b["calibration_frames"] == len(x)


def test_frame_budget_and_batched_local_reductions():
    g, c, x = ensemble("CC(=O)Oc1ccccc1C(=O)O", 35)
    size = (1 + 3 * len(g.z)) * g.width * 2 * np.dtype(float).itemsize
    boundary = (128 << 20) // size
    assert projection.calibration_plan(g, boundary)["blocks"] == 1
    assert projection.calibration_plan(g, boundary + 1)["blocks"] == 2
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            projection.calibration_plan(g, invalid)
        with pytest.raises(ValueError):
            projection.calibration_plan(g, len(x), matrix_budget=invalid)
    chunks = projection.Ensemble(g, x, batched=True, matrix_budget=18 * size)
    assert [len(block.x) for _, block in chunks.chunks()] == [17, 18]
    args = g, c, physics.OPLS, ALTERNATIVE, OPTIONS
    _, expected, _ = projection.calibrated(*args, x)
    _, result, _ = projection.calibrated(*args, chunks)
    np.testing.assert_allclose(result, expected, atol=1e-9, rtol=0)


def test_cubane_splits_on_physical_paths_despite_few_independent_columns():
    g, c, x = ensemble("C12C3C4C1C5C2C3C45", 11)
    assert len(g.proper.index) > g.proper.count
    scratch = physics.workspace_bytes_per_frame(g)
    # Gradient and stable gather alone must be counted at physical path width.
    assert scratch >= 2 * g.proper.index.size * 3 * physics.INTERNAL.orders * 8
    budget = 3 * scratch
    chunks = projection.Ensemble(g, x, matrix_budget=budget)
    assert chunks.plan["dense_matrix_bytes"] < budget
    assert chunks.plan["workspace_bytes_per_frame"] == scratch
    assert chunks.plan["max_block_frames"] == 3 and chunks.plan["blocks"] == 4
    args = g, c, physics.GAFF2, ALTERNATIVE, OPTIONS
    _, expected, _ = projection.calibrated(*args, x)
    _, result, _ = projection.calibrated(*args, chunks)
    np.testing.assert_allclose(result, expected, atol=1e-9, rtol=0)
