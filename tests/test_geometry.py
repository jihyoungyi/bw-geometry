"""Numerical checks independent of image generation and saved experiments."""
import unittest
import numpy as np
from bw_geometry import (
    BuresWasserstein, PreparedReference, ShrinkageCalibrator,
)


def root(a):
    values, vectors = np.linalg.eigh(a)
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T


def energies(result):
    return [result.total_sq, result.spectral_sq, result.organizational_sq]


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261120)
        self.geometry = BuresWasserstein(delta=1e-4)
        self.x = self.rng.normal(size=(8, 24))
        self.y = self.rng.normal(size=(11, 24))

    def test_operator_construction(self):
        a = self.geometry.operator(self.x)
        self.assertAlmostEqual(np.trace(a), 1)
        self.assertGreater(np.linalg.eigvalsh(a)[0], 0)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(a)[0], self.geometry.delta / 24, atol=1e-15,
        )

    def test_square_root_formula_and_split(self):
        a, b = self.geometry.operator(self.x), self.geometry.operator(self.y)
        r = self.geometry.compare_operators(a, b)
        ah = root(a)
        independent_distance = np.trace(a) + np.trace(b) - 2 * np.trace(root(ah @ b @ ah))
        self.assertAlmostEqual(r.total_sq, independent_distance, places=9)
        self.assertAlmostEqual(r.total_sq, r.spectral_sq + r.organizational_sq, places=10)
        self.assertGreaterEqual(r.spectral_sq, r.total_sq ** 2 / 4 - 1e-10)

    def test_joint_span_matches_ambient_operator(self):
        fast = self.geometry.compare_features(self.x, self.y)
        dense = self.geometry.compare_operators(
            self.geometry.operator(self.x), self.geometry.operator(self.y),
        )
        np.testing.assert_allclose(energies(fast), energies(dense), atol=2e-10, rtol=2e-8)

    def test_commuting_pair(self):
        a = np.diag([0.1, 0.2, 0.7])
        b = np.diag([0.4, 0.3, 0.3])
        r = self.geometry.compare_operators(a, b)
        self.assertAlmostEqual(r.organizational_sq, 0, places=14)
        self.assertAlmostEqual(r.total_sq, np.sum((np.sqrt(a.diagonal())-np.sqrt(b.diagonal()))**2))

    def test_orthogonal_coordinate_invariance(self):
        a, b = self.geometry.operator(self.x), self.geometry.operator(self.y)
        u = np.linalg.qr(self.rng.normal(size=(24, 24)))[0]
        before = self.geometry.compare_operators(a, b)
        after = self.geometry.compare_operators(u @ a @ u.T, u @ b @ u.T)
        np.testing.assert_allclose(energies(before), energies(after), atol=2e-10)

    def test_basis_rotation_inside_repeated_eigenspace(self):
        a = np.diag([0.4, 0.3, 0.1, 0.1, 0.1])
        b = self.geometry.operator(self.rng.normal(size=(12, 5)))
        u = np.eye(5)
        u[2:, 2:] = np.linalg.qr(self.rng.normal(size=(3, 3)))[0]
        np.testing.assert_allclose(u.T @ a @ u, a, atol=1e-15)
        np.testing.assert_allclose(
            energies(self.geometry.compare_operators(a, b)),
            energies(self.geometry.compare_operators(a, u.T @ b @ u)),
            atol=2e-14,
        )

    def test_grouping_changes_only_at_threshold(self):
        a = np.diag([0.5, 0.25 + 2e-8, 0.25 - 2e-8])
        fine = PreparedReference(a, atol=1e-9, rtol=0)
        coarse = PreparedReference(a, atol=1e-7, rtol=0)
        self.assertEqual(fine.group_sizes, (1, 1, 1))
        self.assertEqual(coarse.group_sizes, (1, 2))

    def test_identity_has_undefined_share(self):
        r = self.geometry.compare_features(self.x, self.x.copy())
        self.assertEqual(energies(r), [0, 0, 0])
        self.assertTrue(np.isnan(r.spectral_fraction))

    def test_reference_cache_isolated_from_caller_mutation(self):
        a, b = self.geometry.operator(self.x), self.geometry.operator(self.y)
        reference = self.geometry.prepare_reference(a)
        before = reference.compare(b)
        a[:] = 0
        exposed_copy = reference.operator
        exposed_copy[:] = 0
        np.testing.assert_array_equal(energies(before), energies(reference.compare(b)))

    def test_reference_direction_can_change_allocation(self):
        a, b = self.geometry.operator(self.x), self.geometry.operator(self.y)
        ab, ba = self.geometry.compare_operators(a, b), self.geometry.compare_operators(b, a)
        self.assertAlmostEqual(ab.total_sq, ba.total_sq, places=12)
        self.assertGreater(abs(ab.spectral_sq - ba.spectral_sq), 1e-6)

    def test_centered_joint_span_matches_full_matrix(self):
        for center in [False, True]:
            reduced = self.geometry.compare_features(self.x, self.y, center=center)
            full = self.geometry.compare_operators(
                self.geometry.operator(self.x, center=center),
                self.geometry.operator(self.y, center=center),
            )
            np.testing.assert_allclose(energies(reduced), energies(full), atol=2e-10)

    def test_transport_square_root_formula(self):
        # Independent formula: T = A^(-1/2) (A^(1/2) B A^(1/2))^(1/2) A^(-1/2).
        # Use well-conditioned matrices to isolate the algebra from roundoff.
        a = np.diag([0.4, 0.3, 0.15, 0.15])
        z = self.rng.normal(size=(4, 4))
        b = z @ z.T + np.eye(4)
        b /= np.trace(b)
        ah = root(a)
        aih = np.linalg.inv(ah)
        displacement = aih @ root(ah @ b @ ah) @ aih - np.eye(4)
        mass = 0.5 * (a.diagonal()[:, None] + a.diagonal()[None, :]) * displacement**2
        block = a.diagonal()[:, None] == a.diagonal()[None, :]
        expected = [mass.sum(), mass[block].sum(), mass[~block].sum()]
        np.testing.assert_allclose(
            energies(self.geometry.compare_operators(a, b)), expected, atol=2e-14,
        )

    def test_full_rank_and_one_dimensional_features(self):
        for n, m, d in [(30, 40, 6), (2, 5, 1), (1, 1, 10)]:
            x, y = self.rng.normal(size=(n, d)), self.rng.normal(size=(m, d))
            fast = self.geometry.compare_features(x, y)
            dense = self.geometry.compare_operators(self.geometry.operator(x), self.geometry.operator(y))
            np.testing.assert_allclose(energies(fast), energies(dense), atol=2e-10)

    def test_bad_features(self):
        for x in [[], [1, 2], [[0., 0.]], [[np.nan, 1]], [[np.inf, 1]], [[1j, 1]]]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                self.geometry.compare_features(x, self.y)
        with self.assertRaises(ValueError):
            self.geometry.compare_features(self.x, self.y[:, :3])
        with self.assertRaises(ValueError):
            self.geometry.compare_features(np.ones((4, 3)), np.ones((4, 3)), center=True)

    def test_bad_operators_and_settings(self):
        for a in [np.zeros((2, 2)), np.array([[1, 2], [0, 1]]), np.ones((2, 3))]:
            with self.assertRaises(ValueError):
                self.geometry.prepare_reference(a)
        for delta in [-1, 0, 1, float('nan')]:
            with self.assertRaises(ValueError):
                BuresWasserstein(delta=delta)
        with self.assertRaises(ValueError):
            BuresWasserstein(atol=-1)

    def test_calibration_low_rank_condition_formula(self):
        refs = {'a': self.x, 'b': self.y}
        grid = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)
        calibrator = ShrinkageCalibrator(grid)
        result = calibrator.fit(refs)
        conditions = {}
        for label, features in refs.items():
            x = features / np.linalg.norm(features, axis=1, keepdims=True)
            largest = np.linalg.eigvalsh(x @ x.T / len(x))[-1]
            for delta in grid:
                conditions[label, delta] = 1 + (1 - delta) * largest * x.shape[1] / delta
        for label, delta, condition in result.audit:
            np.testing.assert_allclose(condition, conditions[label, delta], rtol=1e-12)
        passing = [d for d in grid if all(conditions[k, d] <= calibrator.threshold for k in refs)]
        self.assertEqual(result.delta_min, min(passing))
        self.assertEqual(result.delta_used, 10 * result.delta_min)

    def test_calibration_full_rank_checks_actual_eigenvalues(self):
        x = self.rng.normal(size=(40, 5))
        c = ShrinkageCalibrator((1e-8, 1e-5))
        r = c.fit({'independent': x})
        self.assertEqual(r.delta_min, 1e-8)
        for _, delta, condition in r.audit:
            a = BuresWasserstein(delta).operator(x)
            vals = np.linalg.eigvalsh(a)
            np.testing.assert_allclose(condition, vals[-1] / vals[0], rtol=1e-12)

    def test_calibration_failures(self):
        for grid in [(), (0,), (np.nan,), (-1,), (1,)]:
            with self.assertRaises(ValueError):
                ShrinkageCalibrator(grid)
        with self.assertRaises(ValueError):
            ShrinkageCalibrator((1e-8,)).fit({})
        with self.assertRaises(ValueError):
            ShrinkageCalibrator((1e-8,), threshold=2).fit({'x': self.x})
        with self.assertRaises(ValueError):
            ShrinkageCalibrator((0.2,)).fit({'x': self.x})

    def test_explicit_energy_gaps(self):
        for x, y in [(self.x, self.y), (self.x, self.x)]:
            result = self.geometry.compare_features(x, y)
            self.assertEqual(result.spec_minus_org, result.spectral_sq - result.organizational_sq)
            self.assertEqual(result.org_minus_spec, -result.spec_minus_org)

    def test_normalization_is_invariant_to_small_row_scales(self):
        x = np.eye(3)
        scaled = x * np.array([1e-14, 1e-13, 1e-15])[:, None]
        np.testing.assert_allclose(self.geometry.operator(x), self.geometry.operator(scaled))
        result = self.geometry.compare_features(x, scaled)
        self.assertAlmostEqual(result.total_sq, 0, places=14)
        calibrator = ShrinkageCalibrator((1e-8, 1e-6, 1e-4))
        self.assertEqual(calibrator.fit({'x': x}), calibrator.fit({'x': scaled}))

    def test_identical_features_cannot_be_centered(self):
        x = np.tile([0.1, 0.2, 0.3], (7, 1))
        for normalize in (False, True):
            with self.assertRaises(ValueError):
                self.geometry.operator(x, normalize=normalize, center=True)
        with self.assertRaises(ValueError):
            self.geometry.compare_features(x, x, center=True)
        with self.assertRaises(ValueError):
            ShrinkageCalibrator((1e-4,)).fit({'x': x}, center=True)

    def test_small_raw_centered_features_keep_scale_invariance(self):
        x = np.eye(2)
        np.testing.assert_allclose(
            self.geometry.operator(x, normalize=False, center=True),
            self.geometry.operator(x * 1e-10, normalize=False, center=True),
        )

    def test_overflowing_raw_second_moment_is_rejected(self):
        with self.assertRaises(ValueError):
            self.geometry.operator(np.full((2, 1), 1e154), normalize=False)


if __name__ == '__main__':
    unittest.main()
