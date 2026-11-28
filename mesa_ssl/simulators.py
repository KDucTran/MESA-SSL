"""Synthetic sensor simulators and stress-test data generators."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _mix_eight_sensors(
    c: np.ndarray,
    u: np.ndarray,
    eps: np.ndarray,
) -> np.ndarray:
    """Map (N, 3) latent concepts + nuisance u + noise eps to 8 sensor channels.

    Channels X1 and X4 match the manuscript equations verbatim; X2, X3, X5-X8
    are documented reference realizations of the linear/mildly nonlinear family.
    """
    c1, c2, c3 = c[:, 0], c[:, 1], c[:, 2]
    x1 = 0.90 * c1 + 0.30 * c2 + 0.10 * c3 + 0.20 * u + eps[:, 0]
    x2 = 0.25 * c1 + 1.05 * c2 - 0.20 * c3 + 0.25 * u + eps[:, 1]
    x3 = -0.15 * c1 + 0.35 * c2 + 1.10 * c3 + 0.18 * u + eps[:, 2]
    x4 = 1.40 * c1 - 0.35 * c2 + 0.15 * c3 + 0.20 * c1 * c2 + 0.16 * u + eps[:, 3]
    x5 = 0.20 * c1 + 0.95 * c2 + 0.40 * c3 - 0.15 * c2 * c3 + 0.22 * u + eps[:, 4]
    x6 = -0.30 * c1 + 0.20 * c2 + 1.15 * c3 + 0.12 * c1 * c3 + 0.19 * u + eps[:, 5]
    x7 = 0.70 * c1 + 0.70 * c2 - 0.25 * c3 + 0.24 * u + eps[:, 6]
    x8 = 0.15 * c1 - 0.40 * c2 + 0.85 * c3 + 0.21 * u + eps[:, 7]
    return np.column_stack([x1, x2, x3, x4, x5, x6, x7, x8])


def _sample_concepts(rng: np.random.Generator, n: int) -> np.ndarray:
    cov = np.array([
        [1.0, 0.25, 0.15],
        [0.25, 1.0, 0.20],
        [0.15, 0.20, 1.0],
    ])
    return rng.multivariate_normal(np.zeros(3), cov, size=n)


def generate_paired_synthetic_dataset(
    seed: int,
    n_train: int = 2800,
    n_test: int = 1700,
    n_cal: int = 500,
    anchor_frac: float = 0.12,
    anchor_noise_sd: float = 0.14,
    sensor_noise_sd: float = 0.16,
    nuisance_shift_mean: float = 3.0,
    concept_shift: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Generate source, paired-intervention, calibration, and shifted test splits."""
    rng = np.random.default_rng(seed)

    def _make_split(n: int, nuis_mean: float, c_offset: np.ndarray | None = None) -> Dict[str, np.ndarray]:
        c = _sample_concepts(rng, n)
        if c_offset is not None:
            c = c + c_offset[None, :]
        u = rng.normal(nuis_mean, 1.0, size=n)
        eps = rng.normal(0.0, sensor_noise_sd, size=(n, 8))
        x = _mix_eight_sensors(c, u, eps)

        # Single-mechanism intervention per pair
        delta = np.zeros((n, 3), dtype=float)
        idx = rng.integers(0, 3, size=n)
        delta[np.arange(n), idx] = rng.uniform(-0.85, 0.85, size=n)
        c_plus = c + delta
        u_plus = rng.normal(nuis_mean, 1.0, size=n)
        eps_plus = rng.normal(0.0, sensor_noise_sd, size=(n, 8))
        x_plus = _mix_eight_sensors(c_plus, u_plus, eps_plus)

        y = np.argmax(c, axis=1)
        return {"x": x, "x_plus": x_plus, "delta": delta, "c": c, "y": y}

    train = _make_split(n_train, 0.0)
    cal = _make_split(n_cal, 0.0)
    test_id = _make_split(n_test, 0.0)
    test_shift = _make_split(n_test, nuisance_shift_mean, concept_shift)

    anchor_mask = rng.random(n_train) < anchor_frac
    anchors = train["c"] + rng.normal(0.0, anchor_noise_sd, size=(n_train, 3))

    return {
        "train_x": train["x"],
        "train_x_plus": train["x_plus"],
        "train_delta": train["delta"],
        "train_c": train["c"],
        "train_y": train["y"],
        "anchor_mask": anchor_mask,
        "anchors": anchors,
        "cal_x": cal["x"],
        "cal_y": cal["y"],
        "test_id_x": test_id["x"],
        "test_id_x_plus": test_id["x_plus"],
        "test_id_delta": test_id["delta"],
        "test_id_c": test_id["c"],
        "test_id_y": test_id["y"],
        "test_shift_x": test_shift["x"],
        "test_shift_c": test_shift["c"],
        "test_shift_y": test_shift["y"],
    }


def generate_three_view_heteroscedastic(
    seed: int,
    n_train: int = 2800,
    n_test: int = 1700,
    channel_noise_sds: Tuple[float, float, float] = (0.15, 0.50, 1.00),
) -> Dict[str, np.ndarray]:
    """Generate three-view heteroscedastic observations with known increments."""
    rng = np.random.default_rng(seed)

    def _make(n: int) -> Dict[str, np.ndarray]:
        c = _sample_concepts(rng, n)
        views_x, views_delta = [], []
        for sd in channel_noise_sds:
            delta = rng.uniform(-0.85, 0.85, size=(n, 3))
            u = rng.normal(0.0, 1.0, size=n)
            eps = rng.normal(0.0, np.hypot(0.16, sd), size=(n, 8))
            x = _mix_eight_sensors(c + delta, u, eps)
            views_x.append(x)
            views_delta.append(delta)
        y = np.argmax(c, axis=1)
        return {"c": c, "y": y, "views_x": views_x, "views_delta": views_delta}

    return {"train": _make(n_train), "test": _make(n_test)}


def generate_analytic_stress_trial(
    seed: int,
    n_source: int = 2800,
    n_test: int = 1700,
    marginal_sds: Tuple[float, float, float] = (0.15, 0.50, 1.00),
    rho: float = 0.0,
    metadata_noise_tau: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Generate one analytic 3-view trial for Table 8 (seeds 200-219)."""
    rng = np.random.default_rng(seed)
    s1, s2, s3 = marginal_sds

    def _sample_errors(n: int, tau: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        shared = rng.normal(0.0, 1.0, size=(n, 3))
        indep = [rng.normal(0.0, 1.0, size=(n, 3)) for _ in range(3)]
        e1 = s1 * (np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * indep[0])
        e2 = s2 * (np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * indep[1])
        e3 = s3 * (np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * indep[2])
        if tau > 0.0:
            e2 = e2 + rng.normal(0.0, tau, size=(n, 3))
            e3 = e3 + rng.normal(0.0, tau, size=(n, 3))
        return e1, e2, e3

    c_src = rng.normal(0.0, 1.0, size=(n_source, 3))
    e_src = _sample_errors(n_source, 0.0)
    z_src = tuple(c_src + e for e in e_src)

    c_tst = rng.normal(0.0, 1.0, size=(n_test, 3))
    e_tst = _sample_errors(n_test, metadata_noise_tau)
    z_tst = tuple(c_tst + e for e in e_tst)

    return {
        "c_source": c_src,
        "z_source": z_src,
        "c_test": c_tst,
        "z_test": z_tst,
    }
