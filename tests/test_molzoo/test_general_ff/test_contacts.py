"""Independent small-cluster checks of the complete, nonperiodic pair sum."""

import json
from itertools import combinations
from math import exp, log, sqrt

import numpy as np
import pytest

from molzoo.general_ff import contacts, validation

# Unequal lengths split across block boundaries. The first two groups activate
# all three short-range parameter sets. The last one checks for unintended cutoffs.
GROUPS = [
    [
        ([0, 0, 0], 8, -0.6, 3.2, 0.16),
        ([0, 1, 0], 1, 0.3, 2.3, 0.02),
        ([0, -1, 0], 1, 0.3, 2.3, 0.02),
    ],
    [([1.95, 0.15, 0.1], 6, -0.2, 3.35, 0.1), ([1.6, 1, -0.15], 1, 0.2, 2.3, 0.02)],
    [([7, -0.35, 0], 14, 0, 3.85, 0.156)],
    [([24, 2, 1], 1, -0.1, 1.8, 0.021), ([24, 1, 1], 1, 0.1, 1.8, 0.021)],
]
X = np.array([a[0] for group in GROUPS for a in group])
NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)


def scalar_lj(r, sigma, eps, option):
    """Integrate the inner force numerically, independent of its closed-form energy."""
    b, k = option if option is not None else (0, 0)
    u = r / sigma
    p = max(u, b) ** -6
    energy, virial = 4 * eps * (p**2 - p), 24 * eps * (2 * p**2 - p)
    if u >= b:
        return energy, virial
    t = log(b / u)
    slope = 144 * eps * (4 * p**2 - p) - k * virial
    tau = 0.5 * t * (NODES + 1)
    energy += 0.5 * t * WEIGHTS @ ((virial + slope * tau) * np.exp(k * tau))
    return energy, (virial + slope * t) * exp(k * t)


def reference(settings):
    atoms = [a for group in GROUPS for a in group]
    owner = np.repeat(np.arange(len(GROUPS)), list(map(len, GROUPS)))
    force = np.zeros_like(X)
    modified, distances = [], []
    q = v = 0.0
    for i, j in combinations(range(len(X)), 2):
        if owner[i] == owner[j]:
            continue
        _, zi, qi, si, ei = atoms[i]
        _, zj, qj, sj, ej = atoms[j]
        r = np.linalg.norm(X[i] - X[j])
        distances.append(r)
        kind = int(zi == 1) + int(zj == 1)
        rule = settings[kind] if settings else None
        sigma = (si + sj) / 2
        if rule and r < sigma * rule[0]:
            modified.append(kind)
        lj, virial = scalar_lj(r, sigma, sqrt(ei * ej), rule)
        el = 332.06371 * qi * qj / r
        q += el
        v += lj
        f = (X[i] - X[j]) * ((el + virial) / r**2)
        force[i] += f
        force[j] -= f
    if settings:
        assert set(modified) == {0, 1, 2}
    return len(distances), min(distances), len(modified), q, v, force


@pytest.mark.parametrize("settings", [None, contacts.SHORT])
@pytest.mark.parametrize("size", [1, 2, 3, 5, 128])
def test_triangular_blocks_match_scalar_integral(settings, size):
    result = contacts.compute(GROUPS, settings, block_size=size)
    assert json.loads(validation.encode(result)) == result
    count, minimum, modified, q, v, force = reference(settings)
    assert result["atom_pairs"] == count
    assert result["modified_pairs"] == modified
    assert result["minimum_A"] == pytest.approx(minimum)
    assert result["coulomb_kcal"] == pytest.approx(q, abs=1e-12)
    assert result["vdw_kcal"] == pytest.approx(v, abs=1e-11)
    np.testing.assert_allclose(result.pop("forces_kcal_per_A"), force, rtol=2e-13, atol=2e-12)
    energy_only = contacts.compute(GROUPS, settings, forces=False, block_size=size)
    assert energy_only == pytest.approx(result, abs=1e-11)


def move(x):
    points = iter(x.tolist())
    return [[(next(points), *a[1:]) for a in group] for group in GROUPS]


@pytest.mark.parametrize("settings", [None, contacts.SHORT])
def test_interaction_conserves_momentum_and_matches_coordinate_derivatives(settings):
    result = contacts.compute(GROUPS, settings, block_size=3)
    force = np.array(result["forces_kcal_per_A"])
    np.testing.assert_allclose(force.sum(0), 0.0, atol=1e-11)
    np.testing.assert_allclose(np.cross(X, force).sum(0), 0.0, atol=1e-11)
    rotation = np.linalg.qr(np.random.default_rng(481).normal(size=(3, 3)))[0]
    transformed = move(X @ rotation + [1.0, -0.5, 0.1])
    other = contacts.compute([g[::-1] for g in transformed[::-1]], settings, block_size=2)
    assert result["interaction_kcal"] == pytest.approx(other["interaction_kcal"], abs=1e-11)
    np.testing.assert_allclose(other["forces_kcal_per_A"][::-1], force @ rotation, atol=1e-11)
    h = 2e-6
    for direction in np.eye(X.size).reshape(-1, *X.shape):
        left, right = (
            contacts.compute(move(X + d * direction), settings, forces=False)["interaction_kcal"]
            for d in (-h, h)
        )
        assert (left - right) / (2 * h) == pytest.approx(
            np.sum(direction * force), abs=2e-7, rel=2e-8
        )


@pytest.mark.parametrize("kind", [0, 1, 2])
def test_inner_join_is_c2_and_excludes_the_boundary(kind):
    option = contacts.SHORT[kind]
    b = option[0]
    # This sigma makes (b * sigma) / sigma round below b in binary64.
    sigma, epsilon = 1.29, 0.12
    r = b * sigma
    z = [(8, 6), (8, 1), (1, 1)][kind]
    pair = [[([i * r, 0, 0], k, 0, sigma, epsilon)] for i, k in enumerate(z)]
    assert contacts.compute(pair)["modified_pairs"] == 0
    value, rf = contacts.radial(r, sigma, epsilon, None)
    np.testing.assert_allclose(contacts.radial(r, sigma, epsilon, option), [value, rf], rtol=1e-14)
    stiffness = 4 * epsilon / sigma**2 * (156 * b**-14 - 42 * b**-8)
    for d in [-1e-7, 1e-7]:
        v, g = contacts.radial(r + d, sigma, epsilon, option)
        assert (value - v) / d == pytest.approx(rf / r, rel=2e-6)
        assert (rf / r - g / (r + d)) / d == pytest.approx(stiffness, rel=2e-6)


def test_bounded_tiles_and_no_intramolecular_contribution(monkeypatch):
    seen = []
    original = contacts._tile

    def tracked(atoms, i, j, *args):
        assert j.start <= i.start
        seen.append((i.stop - i.start, j.stop - j.start))
        return original(atoms, i, j, *args)

    monkeypatch.setattr(contacts, "_tile", tracked)
    # Repeated rows in the same pre-bound group must never cause division by zero.
    groups = [[([5 * i, 0, 0], 1, 0, 2.0, 0.03)] * n for i, n in enumerate((1, 251, 3, 41))]
    with np.errstate(divide="raise", invalid="raise"):
        result = contacts.compute(groups, block_size=31)
    assert seen and max(max(pair) for pair in seen) <= 31
    assert result["atom_pairs"] == sum(len(a) * len(b) for a, b in combinations(groups, 2))
    assert result["minimum_A"] == 5
    with pytest.raises(ValueError, match="overlap"):
        contacts.compute([groups[0], groups[0]])
    with pytest.raises(ValueError, match="block"):
        contacts.compute(GROUPS, block_size=0)
