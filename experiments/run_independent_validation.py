"""Reproduce Tables 4-6: 10-seed independent evaluation, semantic audit & shift screen (seeds 10-19)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mesa_ssl.estimators import (
    fit_instrumented_gls,
    fuse_two_views,
    predict_gls,
    screen_nuisance_shift,
)
from mesa_ssl.models import train_mesa_ssl, train_mir_ssl_residual
from mesa_ssl.simulators import generate_paired_synthetic_dataset


def _balanced_indices(y: np.ndarray, per_class: int, rng: np.random.Generator) -> np.ndarray:
    idxs = []
    for cls in np.unique(y):
        pool = np.where(y == cls)[0]
        idxs.append(rng.choice(pool, size=per_class, replace=False))
    return np.concatenate(idxs)


def run(seeds: range = range(10, 20), out_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, gate_rows = [], []

    for seed in seeds:
        data = generate_paired_synthetic_dataset(seed=seed)
        rng = np.random.default_rng(seed + 500)
        idx_map = {n: _balanced_indices(data["train_y"], n, rng) for n in (1, 5, 25)}

        gls = fit_instrumented_gls(data["train_x"], data["train_x_plus"], data["train_delta"])
        c_gls_tr = predict_gls(gls, data["train_x"])
        c_gls_tr_p = predict_gls(gls, data["train_x_plus"])
        c_gls_te = predict_gls(gls, data["test_id_x"])
        c_gls_te_p = predict_gls(gls, data["test_id_x_plus"])

        # Train MIR-SSL (anchor-free and anchored)
        for anchored in (False, True):
            res_net, offset = train_mir_ssl_residual(
                x=data["train_x"],
                x_plus=data["train_x_plus"],
                delta=data["train_delta"],
                c_gls=c_gls_tr,
                c_gls_plus=c_gls_tr_p,
                anchor_mask=data["anchor_mask"] if anchored else None,
                anchors=data["anchors"] if anchored else None,
                lambda_anc=3.0 if anchored else 0.0,
                seed=seed,
            )
            with torch.no_grad():
                r_tr = res_net(torch.tensor(data["train_x"], dtype=torch.float32)).numpy()
                r_te = res_net(torch.tensor(data["test_id_x"], dtype=torch.float32)).numpy()
                r_tep = res_net(torch.tensor(data["test_id_x_plus"], dtype=torch.float32)).numpy()

            c1_tr = c_gls_tr + r_tr + offset
            c1_te = c_gls_te + r_te + offset
            c1_tep = c_gls_te_p + r_tep + offset
            c2_te = fuse_two_views(c1_te, c1_tep, data["test_id_delta"])

            for views, feat_te in ((1, c1_te), (2, c2_te)):
                if anchored and views == 1:
                    continue
                res_row = {
                    "seed": seed,
                    "method": f"MIR-SSL ({'anchored' if anchored else 'anchor-free'}), {views}-view",
                    "f1_0": float(f1_score(data["test_id_y"], np.argmax(feat_te, axis=1), average="macro")),
                    "concept_rmse": float(np.sqrt(np.mean((feat_te - data["test_id_c"]) ** 2))),
                }
                for per_cls in (1, 5, 25):
                    idx = idx_map[per_cls]
                    clf = LogisticRegression(C=1.0, max_iter=1500).fit(c1_tr[idx], data["train_y"][idx])
                    res_row[f"f1_{per_cls * 3}"] = float(f1_score(data["test_id_y"], clf.predict(feat_te), average="macro"))
                rows.append(res_row)

        # Evaluate target-shift screen (Table 6)
        src_res = (data["train_x_plus"] - data["train_x"]) - data["train_delta"] @ gls.A_hat
        for label, nuis_mean, c_shift in [
            ("Nuisance mean +3", 3.0, None),
            ("Nuisance mean +6", 6.0, None),
            ("Nuisance mean +9", 9.0, None),
            ("Nuisance +9, concept 1 +1", 9.0, np.array([1.0, 0.0, 0.0])),
        ]:
            sh_data = generate_paired_synthetic_dataset(
                seed=seed + 100, nuisance_shift_mean=nuis_mean, concept_shift=c_shift
            )
            x_sh = sh_data["test_shift_x"]
            y_sh = sh_data["test_shift_y"]
            screen = screen_nuisance_shift(src_res, x_sh[:600], x_sh[600:1000], gls.x_mean)
            x_eval, y_eval = x_sh[1000:1700], y_sh[1000:1700]

            idx25 = idx_map[25]
            clf = LogisticRegression(C=1.0, max_iter=1500).fit(c_gls_tr[idx25], data["train_y"][idx25])
            frozen_f1 = f1_score(y_eval, clf.predict(predict_gls(gls, x_eval)), average="macro")
            if screen["accepted"]:
                x_corr = x_eval - screen["a_hat"] * screen["nuisance_dir"][None, :]
                screened_f1 = f1_score(y_eval, clf.predict(predict_gls(gls, x_corr)), average="macro")
            else:
                screened_f1 = frozen_f1
            gate_rows.append({
                "seed": seed,
                "shift": label,
                "frozen_f1": float(frozen_f1),
                "screened_f1": float(screened_f1),
                "accepted": int(screen["accepted"]),
            })

    df_main = pd.DataFrame(rows)
    df_gate = pd.DataFrame(gate_rows)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df_main.to_csv(out_dir / "table4_independent_validation.csv", index=False)
        df_gate.to_csv(out_dir / "table6_target_shift_screen.csv", index=False)
    return df_main, df_gate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    df_m, df_g = run(out_dir=args.out_dir)
    print(df_m.groupby("method")[["f1_0", "f1_3", "f1_15", "f1_75", "concept_rmse"]].agg(["mean", "std"]))
    print("\nTarget-shift screen:")
    print(df_g.groupby("shift")[["frozen_f1", "screened_f1", "accepted"]].mean())
