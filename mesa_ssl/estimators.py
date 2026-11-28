"""Core statistical estimators for MESA-SSL and MIR-SSL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class GLSEstimator:
    """Fitted instrumental generalized least-squares concept inverse."""

    A_hat: np.ndarray        # shape (K, d)
    Sigma_delta: np.ndarray  # shape (d, d)
    W: np.ndarray            # shape (d, K)
    x_mean: np.ndarray       # shape (d,)
    m_c: np.ndarray          # shape (K,)
    condition_number: float


def fit_instrumented_gls(
    x: np.ndarray,
    x_plus: np.ndarray,
    delta: np.ndarray,
    m_c: np.ndarray | None = None,
    ridge: float = 1e-4,
) -> GLSEstimator:
    """Fit Eq. (13)-(14): OLS response matrix A_hat and GLS inverse W."""
    dx = x_plus - x  # (N, d)
    k = delta.shape[1]
    d = x.shape[1]

    A_hat, _, _, _ = np.linalg.lstsq(delta, dx, rcond=None)  # (K, d)
    residuals = dx - delta @ A_hat
    sigma_delta = np.cov(residuals, rowvar=False, ddof=1)
    if sigma_delta.ndim == 0:
        sigma_delta = np.array([[float(sigma_delta)]])
    sigma_delta = sigma_delta + ridge * np.eye(d)

    sigma_inv_AT = np.linalg.solve(sigma_delta, A_hat.T)  # (d, K)
    gram = A_hat @ sigma_inv_AT                           # (K, K)
    cond = float(np.linalg.cond(gram))
    W = np.linalg.solve(gram.T, sigma_inv_AT.T).T         # (d, K)

    if m_c is None:
        m_c = np.zeros(k, dtype=float)
    x_mean = np.mean(x, axis=0)
    return GLSEstimator(
        A_hat=A_hat,
        Sigma_delta=sigma_delta,
        W=W,
        x_mean=x_mean,
        m_c=np.asarray(m_c, dtype=float),
        condition_number=cond,
    )


def predict_gls(estimator: GLSEstimator, x: np.ndarray) -> np.ndarray:
    """Compute c_hat_GLS(x) = W^T (x - x_bar_source) + m_c."""
    return (x - estimator.x_mean) @ estimator.W + estimator.m_c


def fuse_two_views(
    c_hat: np.ndarray,
    c_hat_plus: np.ndarray,
    delta: np.ndarray,
) -> np.ndarray:
    """Compute Eq. (17): 0.5 * [c_hat(x) + c_hat(x+) - Delta]."""
    return 0.5 * (c_hat + c_hat_plus - delta)


def estimate_three_cornered_hat_variances(
    z_views: Tuple[np.ndarray, np.ndarray, np.ndarray],
    shrinkage: float = 0.15,
    floor: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Estimate channel-specific error variances via Eq. (18).

    Returns:
        variances: array of shape (3, K) after flooring and pooled shrinkage.
        weights: inverse-variance weights of shape (3, K) summing to 1 along axis 0.
        nonpositive_count: number of raw coordinate-wise estimates <= 0.
    """
    z1, z2, z3 = [np.asarray(z, dtype=float) for z in z_views]
    d12 = np.var(z1 - z2, axis=0, ddof=1)
    d13 = np.var(z1 - z3, axis=0, ddof=1)
    d23 = np.var(z2 - z3, axis=0, ddof=1)

    raw = np.vstack([
        0.5 * (d12 + d13 - d23),
        0.5 * (d12 + d23 - d13),
        0.5 * (d13 + d23 - d12),
    ])  # (3, K)
    nonpositive_count = int(np.sum(raw <= 0.0))

    floored = np.maximum(raw, floor)
    pooled = np.mean(floored, axis=0, keepdims=True)
    shrunk = (1.0 - shrinkage) * floored + shrinkage * pooled

    inv_var = 1.0 / shrunk
    weights = inv_var / np.sum(inv_var, axis=0, keepdims=True)
    return shrunk, weights, nonpositive_count


def inverse_variance_fusion(
    z_views: Tuple[np.ndarray, np.ndarray, np.ndarray],
    weights: np.ndarray,
) -> np.ndarray:
    """Fuse three corrected concept estimates using normalized weights (3, K)."""
    stacked = np.stack(z_views, axis=0)  # (3, N, K)
    return np.sum(stacked * weights[:, None, :], axis=0)


def split_conformal_sets(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    test_probs: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[np.ndarray, float]:
    """Compute split-conformal prediction sets (Eq. 11) and threshold q_hat."""
    n_cal = len(cal_labels)
    scores = 1.0 - cal_probs[np.arange(n_cal), cal_labels]
    level = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
    if level > n_cal:
        q_hat = float("inf")
    else:
        q_hat = float(np.sort(scores)[level - 1])
    pred_sets = (1.0 - test_probs) <= q_hat
    return pred_sets, q_hat


def screen_nuisance_shift(
    source_residuals: np.ndarray,
    x_target_adapt: np.ndarray,
    x_target_audit: np.ndarray,
    x_source_mean: np.ndarray,
    min_shift: float = 5.0,
    max_unexplained_ratio: float = 0.25,
    max_amp_disagreement: float = 0.25,
    min_eigengap: float = 2.0,
) -> Dict[str, object]:
    """Evaluate the 4-criterion unlabelled nuisance-shift screen."""
    cov = np.cov(source_residuals, rowvar=False, ddof=1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    v = eigvecs[:, idx[0]]
    eigengap = float(eigvals[0] / max(eigvals[1], 1e-12)) if len(eigvals) > 1 else float("inf")

    shift_adapt = np.mean(x_target_adapt, axis=0) - x_source_mean
    shift_audit = np.mean(x_target_audit, axis=0) - x_source_mean

    a_adapt = float(shift_adapt @ v)
    a_audit = float(shift_audit @ v)

    unexplained_adapt = float(
        np.linalg.norm(shift_adapt - a_adapt * v) / max(np.linalg.norm(shift_adapt), 1e-12)
    )
    unexplained_audit = float(
        np.linalg.norm(shift_audit - a_audit * v) / max(np.linalg.norm(shift_audit), 1e-12)
    )
    amp_disagree = float(
        abs(a_adapt - a_audit) / max(0.5 * (abs(a_adapt) + abs(a_audit)), 1e-12)
    )

    accepted = (
        abs(a_adapt) > min_shift
        and abs(a_audit) > min_shift
        and unexplained_adapt < max_unexplained_ratio
        and unexplained_audit < max_unexplained_ratio
        and amp_disagree <= max_amp_disagreement
        and eigengap > min_eigengap
    )
    return {
        "accepted": bool(accepted),
        "nuisance_dir": v,
        "a_hat": a_adapt,
        "eigengap": eigengap,
        "unexplained_adapt": unexplained_adapt,
        "unexplained_audit": unexplained_audit,
        "amp_disagreement": amp_disagree,
    }
