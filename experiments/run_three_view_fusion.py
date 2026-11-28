"""Reproduce Table 7: 10-seed heteroscedastic three-view fusion (seeds 30-39)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mesa_ssl.estimators import (
    estimate_three_cornered_hat_variances,
    fit_instrumented_gls,
    inverse_variance_fusion,
    predict_gls,
)
from mesa_ssl.models import train_mir_ssl_residual
from mesa_ssl.simulators import generate_three_view_heteroscedastic


def run(seeds: range = range(30, 40), out_csv: Path | None = None) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        d3 = generate_three_view_heteroscedastic(seed=seed)
        tr, te = d3["train"], d3["test"]

        # Fit GLS and anchor-free MIR-SSL on views 1 and 2
        gls = fit_instrumented_gls(tr["views_x"][0], tr["views_x"][1], tr["views_delta"][1] - tr["views_delta"][0])
        c_gls_tr = [predict_gls(gls, vx) for vx in tr["views_x"]]
        c_gls_te = [predict_gls(gls, vx) for vx in te["views_x"]]

        res_net, offset = train_mir_ssl_residual(
            x=tr["views_x"][0],
            x_plus=tr["views_x"][1],
            delta=tr["views_delta"][1] - tr["views_delta"][0],
            c_gls=c_gls_tr[0],
            c_gls_plus=c_gls_tr[1],
            lambda_anc=0.0,
            seed=seed,
        )
        with torch.no_grad():
            z_tr = tuple(
                c_gls_tr[i] + res_net(torch.tensor(tr["views_x"][i], dtype=torch.float32)).numpy() + offset - tr["views_delta"][i]
                for i in range(3)
            )
            z_te = tuple(
                c_gls_te[i] + res_net(torch.tensor(te["views_x"][i], dtype=torch.float32)).numpy() + offset - te["views_delta"][i]
                for i in range(3)
            )

        _, weights, nonpos = estimate_three_cornered_hat_variances(z_tr, shrinkage=0.15, floor=1e-6)
        policies = {
            "Single view (control)": z_te[0],
            "Equal mean, 2-view (control)": 0.5 * (z_te[0] + z_te[1]),
            "Equal mean, 3-view (control)": (z_te[0] + z_te[1] + z_te[2]) / 3.0,
            "Variance-weighted, 3-view": inverse_variance_fusion(z_te, weights),
        }

        rng = np.random.default_rng(seed + 900)
        idx75 = rng.choice(len(tr["y"]), size=75, replace=False)
        clf = LogisticRegression(C=1.0, max_iter=1500).fit(z_tr[0][idx75], tr["y"][idx75])

        for pname, c_hat in policies.items():
            rows.append({
                "seed": seed,
                "policy": pname,
                "f1_0": float(f1_score(te["y"], np.argmax(c_hat, axis=1), average="macro")),
                "f1_75": float(f1_score(te["y"], clf.predict(c_hat), average="macro")),
                "concept_rmse": float(np.sqrt(np.mean((c_hat - te["c"]) ** 2))),
                "nonpositive_variances": nonpos,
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
    print(df_res.groupby("policy")[["f1_0", "f1_75", "concept_rmse"]].agg(["mean", "std"]))
    w = df_res[df_res["policy"] == "Variance-weighted, 3-view"]["f1_75"].to_numpy()
    eq = df_res[df_res["policy"] == "Equal mean, 3-view (control)"]["f1_75"].to_numpy()
    t_stat, p_val = stats.ttest_rel(w, eq)
    print(f"\nPaired F1_75 gain (weighted - equal 3-view): {np.mean(w - eq):.4f}, p={p_val:.3e}")
