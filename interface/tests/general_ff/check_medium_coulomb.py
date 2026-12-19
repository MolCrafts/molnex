"""Run this unittest file in the isolated PySCF environment with one BLAS thread."""

from __future__ import annotations

import unittest

import numpy as np
from pyscf import df, gto

from medium_coulomb import approval, basis, project


class ReferenceChecks(unittest.TestCase):
    def test_dm(self):
        dm = np.diag([2.0, 0.0])
        self.assertEqual(max(basis.check_dm(dm, np.eye(2), 2).values()), 0.0)
        for wrong in (
            dm.T + np.array([[0.0, 1.0], [0.0, 0.0]]),
            np.eye(2),
            dm + 1.0,
            dm[:1],
            np.full_like(dm, np.nan),
        ):
            with self.assertRaises(ValueError):
                basis.check_dm(wrong, np.eye(2), 2)

    def test_triangular(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
        aux = project.auxiliary(mol)
        full = df.incore.aux_e2(mol, aux, aosym="s1")
        dm = np.array([[1.0, 0.2], [0.2, 0.88]])
        p = project.projection(mol, dm, aux)
        np.testing.assert_allclose(p, np.einsum("ijP,ij->P", full, dm), rtol=0.0, atol=1.0e-10)

    def test_metric(self):
        m = np.array([[4.0, 0.2], [0.2, 1.0]])
        a, b = np.array([0.1, 0.4]), np.array([2.0, 4.0])
        value, err, resid = project.solve(m, a, b)
        self.assertAlmostEqual(value, a @ np.linalg.solve(m, b), places=12)
        self.assertAlmostEqual(value, project.solve(m, b, a)[0], places=12)
        self.assertLess(err, 1.0e-8)
        self.assertLess(resid, 1.0e-12)
        for bad in (np.array([[4.0, 1.2], [0.2, 1.0]]), np.full_like(m, np.nan), m[:1]):
            with self.assertRaises(ValueError):
                project.solve(bad, a, b)

    def test_rejection(self):
        self.assertLess(approval.assess([0.001] * 6, [1.0e-9] * 6)["maximum"], 0.01)
        for x, y in (
            ([0.006] * 6, [0.0] * 6),
            ([0.01] * 5, [0.0] * 5),
            ([0.0] * 6, [2.0e-6] * 6),
            ([0.011] + [0.0] * 5, [0.0] * 6),
            ([0.0] * 6, [float("nan")] * 6),
        ):
            with self.assertRaises(ValueError):
                approval.assess(x, y)


if __name__ == "__main__":
    unittest.main()
