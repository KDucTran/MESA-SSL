"""Reproduce Table 8: 20-seed analytic assumption stress test (seeds 200-219)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mesa_ssl.estimators import (
    estimate_three_cornered_hat_variances,
    inverse_variance_fusion,
)
from mesa_ssl.simulators import generate_analytic_stress_trial


CONDITIONS = [
    (0.00, 0.00),
    (0.30, 0.00),
    (0.65, 0.00),
    (0.00, 0.35),
    (0.30, 0.70),
]


def run(seeds: range = range(200, 220), out_csv: Path | None = None) -> pd.DataFrame:
    rows = []
    for rho, tau in CONDITIONS:
        rmse_single, rmse_equal, rmse_weighted, nonpos_total = [], [], [], 0
        for seed in seeds:
            trial = generate_analytic_stress_trial(seed=seed, rho=rho, metadata_noise_tau=tau)
            _, weights, n_nonpos = estimate_three_cornered_hat_variances(
                trial["z_source"], shrinkage=0.15, floor=1e-6
            )
            nonpos_total += n_nonpos

            z1, z2, z3 = trial["z_test"]
            c_true = trial["c_test"]
            c_equal = (z1 + z2 + z3) / 3.0
            c_weighted = inverse_variance_fusion(trial["z_test"], weights)

            rmse_single.append(float(np.sqrt(np.mean((z1 - c_true) ** 2))))
            rmse_equal.append(float(np.sqrt(np.mean((c_equal - c_true) ** 2))))
            rmse_weighted.append(float(np.sqrt(np.mean((c_weighted - c_true) ** 2))))

        rows.append({
            "rho": rho,
            "metadata_noise_tau": tau,
            "single_view_rmse": float(np.mean(rmse_single)),
            "equal_mean_3view_rmse": float(np.mean(rmse_equal)),
            "variance_weighted_3view_rmse": float(np.mean(rmse_weighted)),
            "nonpositive_var_fraction": nonpos_total / (len(list(seeds)) * 9.0),
        })

    df = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()
    df_res = run(out_csv=args.out_csv)
    print(df_res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
