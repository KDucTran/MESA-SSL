"""Unit tests for MESA-SSL / MIR-SSL analytical estimators (NumPy/SciPy only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mesa_ssl.estimators import (
    estimate_three_cornered_hat_variances,
    fit_instrumented_gls,
    fuse_two_views,
    inverse_variance_fusion,
    predict_gls,
    split_conformal_sets,
)


class TestEstimators(unittest.TestCase):
    def test_gls_recovers_linear_concepts_and_left_inverse(self) -> None:
        rng = np.random.default_rng(42)
        A = np.array([
            [1.0, 0.3, -0.2, 0.5, 0.1],
            [0.2, 1.1, 0.4, -0.3, 0.6],
            [-0.1, 0.2, 1.2, 0.4, -0.4],
        ])
        c = rng.normal(0.0, 1.0, size=(1500, 3))
        delta = rng.uniform(-0.8, 0.8, size=(1500, 3))
        x = c @ A + rng.normal(0.0, 0.05, size=(1500, 5))
        x_p = (c + delta) @ A + rng.normal(0.0, 0.05, size=(1500, 5))

        est = fit_instrumented_gls(x, x_p, delta)
        np.testing.assert_allclose(est.A_hat @ est.W, np.eye(3), atol=1e-4)
        c_hat = predict_gls(est, x)
        rmse = np.sqrt(np.mean((c_hat - c) ** 2))
        self.assertLess(rmse, 0.08)

    def test_two_view_fusion_reduces_variance(self) -> None:
        rng = np.random.default_rng(7)
        c = rng.normal(0.0, 1.0, size=(2000, 3))
        delta = rng.uniform(-1.0, 1.0, size=(2000, 3))
        c1 = c + rng.normal(0.0, 0.2, size=(2000, 3))
        c2 = c + delta + rng.normal(0.0, 0.2, size=(2000, 3))
        fused = fuse_two_views(c1, c2, delta)
        var_single = np.var(c1 - c)
        var_fused = np.var(fused - c)
        self.assertLess(var_fused, 0.6 * var_single)

    def test_three_cornered_hat_recovers_heteroscedastic_weights(self) -> None:
        rng = np.random.default_rng(11)
        c = rng.normal(0.0, 1.0, size=(3000, 3))
        z1 = c + rng.normal(0.0, 0.15, size=(3000, 3))
        z2 = c + rng.normal(0.0, 0.50, size=(3000, 3))
        z3 = c + rng.normal(0.0, 1.00, size=(3000, 3))
        _, weights, nonpos = estimate_three_cornered_hat_variances((z1, z2, z3), shrinkage=0.15)
        self.assertEqual(nonpos, 0)
        self.assertGreater(np.mean(weights[0]), np.mean(weights[1]))
        self.assertGreater(np.mean(weights[1]), np.mean(weights[2]))
        fused = inverse_variance_fusion((z1, z2, z3), weights)
        self.assertLess(np.sqrt(np.mean((fused - c) ** 2)), 0.18)

    def test_split_conformal_marginal_coverage(self) -> None:
        rng = np.random.default_rng(99)
        cal_probs = rng.dirichlet([2.0, 2.0, 2.0], size=500)
        cal_labels = np.array([rng.choice(3, p=p) for p in cal_probs])
        test_probs = rng.dirichlet([2.0, 2.0, 2.0], size=1000)
        test_labels = np.array([rng.choice(3, p=p) for p in test_probs])
        sets, _ = split_conformal_sets(cal_probs, cal_labels, test_probs, alpha=0.10)
        cov = np.mean(sets[np.arange(1000), test_labels])
        self.assertGreaterEqual(cov, 0.87)


if __name__ == "__main__":
    unittest.main()
