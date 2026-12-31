"""The rank fit: the probe shells, and charges / dipoles recovered from a potential."""

from __future__ import annotations

import pytest
import torch

from molpot.potentials.elec.esp_fit import PointMultipoleFit, VdwShells

DTYPE = torch.float64
COULOMB = 332.0637141491396
#: Water, Å.
POS = torch.tensor([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]], dtype=DTYPE)
RADII = torch.tensor([1.52, 1.20, 1.20], dtype=DTYPE)
CLASSES = torch.tensor([0, 1, 1])


class TestVdwShells:
    def test_every_point_is_on_its_own_sphere_and_outside_the_others(self) -> None:
        points = VdwShells([1.4]).points(POS, RADII)
        ratio = (points[:, None, :] - POS[None, :, :]).norm(dim=-1) / (1.4 * RADII)
        assert float(ratio.min(dim=1).values.min()) == pytest.approx(1.0, abs=1e-9)
        assert 0 < len(points) < 3 * 80

    def test_an_isolated_atom_keeps_every_point(self) -> None:
        points = VdwShells([1.0, 2.0], points=50).points(POS[:1], RADII[:1])
        assert points.shape == (100, 3)
        torch.testing.assert_close(
            (points - POS[0]).norm(dim=-1),
            torch.cat([torch.full((50,), 1.52), torch.full((50,), 3.04)]).to(DTYPE),
        )

    def test_bad_arguments_are_refused(self) -> None:
        with pytest.raises(ValueError, match="scales"):
            VdwShells([])
        with pytest.raises(ValueError, match="points"):
            VdwShells([1.4], points=0)


class TestPointMultipoleFit:
    def fit(self, *, dipoles: bool) -> PointMultipoleFit:
        points = VdwShells([1.4, 1.8]).points(POS, RADII)
        return PointMultipoleFit(points, POS, CLASSES, coulomb=COULOMB, dipoles=dipoles)

    def test_charges_are_recovered_from_their_own_potential(self) -> None:
        fit = self.fit(dipoles=False)
        truth = torch.tensor([-0.8, 0.4, 0.4], dtype=DTYPE)
        got, dipole = fit.fit(
            fit.potential(truth), charge=torch.zeros(3, dtype=DTYPE), restraint=0.0
        )
        assert dipole is None
        torch.testing.assert_close(got, truth, atol=1e-9, rtol=0)

    def test_charges_and_dipoles_are_recovered_together(self) -> None:
        fit = self.fit(dipoles=True)
        charge = torch.tensor([-0.6, 0.3, 0.3], dtype=DTYPE)
        dipole = torch.tensor(
            [[0.0, 0.0, 0.2], [0.0, 0.05, -0.03], [0.0, -0.05, -0.03]], dtype=DTYPE
        )
        got_q, got_mu = fit.fit(
            fit.potential(charge, dipole),
            charge=torch.zeros(3, dtype=DTYPE),
            dipole=torch.zeros(3, 3, dtype=DTYPE),
            restraint=0.0,
        )
        torch.testing.assert_close(
            fit.potential(got_q, got_mu), fit.potential(charge, dipole), atol=1e-8, rtol=0
        )
        assert float(got_q.sum()) == pytest.approx(0.0, abs=1e-10)

    def test_total_charge_and_ties_hold_for_a_target_the_rank_cannot_reach(self) -> None:
        fit = self.fit(dipoles=False)
        lopsided = fit.potential(
            torch.tensor([-0.5, 0.9, 0.1], dtype=DTYPE),
            None,
        )
        got, _ = fit.fit(
            lopsided, charge=torch.tensor([-0.5, 0.9, 0.6], dtype=DTYPE), restraint=0.0
        )
        assert float(got.sum()) == pytest.approx(1.0, abs=1e-10)
        assert float(got[1] - got[2]) == pytest.approx(0.0, abs=1e-12)

    def test_a_strong_restraint_returns_the_class_means_of_the_prior(self) -> None:
        fit = self.fit(dipoles=False)
        target = fit.potential(torch.tensor([-0.8, 0.4, 0.4], dtype=DTYPE))
        prior = torch.tensor([-0.2, 0.3, -0.1], dtype=DTYPE)
        got, _ = fit.fit(target, charge=prior, restraint=1e9)
        torch.testing.assert_close(
            got, torch.tensor([-0.2, 0.1, 0.1], dtype=DTYPE), atol=1e-6, rtol=0
        )

    def test_the_restraint_trades_potential_error_for_closeness_to_the_prior(self) -> None:
        fit = self.fit(dipoles=False)
        target = fit.potential(torch.tensor([-0.8, 0.4, 0.4], dtype=DTYPE))
        prior = torch.tensor([-0.4, 0.2, 0.2], dtype=DTYPE)
        errors, shifts = [], []
        for restraint in (0.0, 1e-3, 1e-1):
            got, _ = fit.fit(target, charge=prior, restraint=restraint)
            errors.append(float((fit.potential(got) - target).square().mean()))
            shifts.append(float((got - prior).norm()))
        assert errors == sorted(errors) and shifts == sorted(shifts, reverse=True)

    def test_inconsistent_arguments_are_refused(self) -> None:
        fit = self.fit(dipoles=False)
        target = torch.zeros(len(fit.charge_design), dtype=DTYPE)
        with pytest.raises(ValueError, match="dipole"):
            fit.fit(
                target,
                charge=torch.zeros(3, dtype=DTYPE),
                dipole=torch.zeros(3, 3, dtype=DTYPE),
                restraint=0.0,
            )
        with pytest.raises(ValueError, match="restraint"):
            fit.fit(target, charge=torch.zeros(3, dtype=DTYPE), restraint=-1.0)
        with pytest.raises(ValueError, match="classes"):
            PointMultipoleFit(
                POS, POS + 5.0, torch.tensor([0, 2, 2]), coulomb=COULOMB, dipoles=False
            )
