"""Reproduce Tables 2-3: 5-seed synthetic representation ablation & release screen (seeds 0-4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mesa_ssl.estimators import split_conformal_sets
from mesa_ssl.models import train_mesa_ssl
from mesa_ssl.simulators import generate_paired_synthetic_dataset


def _eval_variant(data: dict, lambda_eq: float, lambda_anc: float, seed: int) -> dict:
    model = train_mesa_ssl(
        x=data["train_x"],
        x_plus=data["train_x_plus"],
        delta=data["train_delta"],
        anchor_mask=data["anchor_mask"],
        anchors=data["anchors"],
        lambda_eq=lambda_eq,
        lambda_anc=lambda_anc,
        seed=seed,
    )
    with torch.no_grad():
        c_tr, _ = model.encode(torch.tensor(data["train_x"], dtype=torch.float32))
        c_cal, _ = model.encode(torch.tensor(data["cal_x"], dtype=torch.float32))
        c_id, _ = model.encode(torch.tensor(data["test_id_x"], dtype=torch.float32))
        c_idp, _ = model.encode(torch.tensor(data["test_id_x_plus"], dtype=torch.float32))
        c_sh, _ = model.encode(torch.tensor(data["test_shift_x"], dtype=torch.float32))

    rng = np.random.default_rng(seed + 1000)
    idx75 = rng.choice(len(data["train_y"]), size=75, replace=False)
    clf = LogisticRegression(C=1.0, max_iter=1500)
    clf.fit(c_tr.numpy()[idx75], data["train_y"][idx75])

    id_f1 = f1_score(data["test_id_y"], clf.predict(c_id.numpy()), average="macro")
    sh_f1 = f1_score(data["test_shift_y"], clf.predict(c_sh.numpy()), average="macro")
    c_rmse = float(np.sqrt(np.mean((c_id.numpy() - data["test_id_c"]) ** 2))) if (lambda_eq > 0 or lambda_anc > 0) else np.nan
    d_rmse = float(np.sqrt(np.mean(((c_idp.numpy() - c_id.numpy()) - data["test_id_delta"]) ** 2)))

    pred_sets, _ = split_conformal_sets(
        clf.predict_proba(c_cal.numpy()),
        data["cal_y"],
        clf.predict_proba(c_id.numpy()),
        alpha=0.10,
    )
    coverage = float(np.mean(pred_sets[np.arange(len(data["test_id_y"])), data["test_id_y"]]))
    return {
        "id_f1": float(id_f1),
        "shift_f1": float(sh_f1),
        "concept_rmse": c_rmse,
        "delta_rmse": d_rmse,
        "coverage": coverage,
        "model": model,
        "clf": clf,
    }


def run(seeds: range = range(0, 5), out_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    configs = [
        ("AE (reconstruction)", 0.0, 0.0),
        ("MESA-SSL (anchor-only)", 0.0, 3.0),
        ("MESA-SSL (equivariance-only)", 2.5, 0.0),
        ("MESA-SSL (full)", 2.5, 3.0),
    ]
    ablation_rows, adapt_rows = [], []

    for seed in seeds:
        data = generate_paired_synthetic_dataset(seed=seed)
        for name, leq, lanc in configs:
            res = _eval_variant(data, leq, lanc, seed)
            ablation_rows.append({
                "seed": seed,
                "method": name,
                "id_f1": res["id_f1"],
                "shift_f1": res["shift_f1"],
                "concept_rmse": res["concept_rmse"],
                "delta_rmse": res["delta_rmse"],
                "coverage": res["coverage"],
            })
            if name == "MESA-SSL (full)":
                frozen_model = res["model"]
                clf = res["clf"]
                # Disjoint 600 adapt, 400 source audit, 700 shifted eval
                x_adapt = torch.tensor(data["test_shift_x"][:600], dtype=torch.float32)
                x_eval = data["test_shift_x"][600:1300]
                y_eval = data["test_shift_y"][600:1300]
                x_aud = torch.tensor(data["cal_x"][:400], dtype=torch.float32)
                c_aud_true = data["cal_y"][:400]

                with torch.no_grad():
                    c_f, _ = frozen_model.encode(x_aud)
                    f_logloss = float(F.cross_entropy(torch.tensor(clf.predict_proba(c_f.numpy())).log(), torch.tensor(c_aud_true)).item())
                    f_eval_f1 = f1_score(y_eval, clf.predict(frozen_model.encode(torch.tensor(x_eval, dtype=torch.float32))[0].numpy()), average="macro")

                cand = train_mesa_ssl(
                    x=x_adapt.numpy(), x_plus=x_adapt.numpy(), delta=np.zeros((len(x_adapt), 3)),
                    epochs=25, lambda_eq=0.0, lambda_anc=0.0, seed=seed + 50,
                )
                with torch.no_grad():
                    c_u, _ = cand.encode(x_aud)
                    u_logloss = float(F.cross_entropy(torch.tensor(clf.predict_proba(c_u.numpy())).log(), torch.tensor(c_aud_true)).item())
                    u_eval_f1 = f1_score(y_eval, clf.predict(cand.encode(torch.tensor(x_eval, dtype=torch.float32))[0].numpy()), average="macro")

                accepted = int(u_logloss <= 1.02 * f_logloss + 0.0005)
                adapt_rows.append({
                    "seed": seed,
                    "frozen_f1": float(f_eval_f1),
                    "unconditional_f1": float(u_eval_f1),
                    "screened_f1": float(u_eval_f1 if accepted else f_eval_f1),
                    "accepted": accepted,
                })

    df_ab = pd.DataFrame(ablation_rows)
    df_ad = pd.DataFrame(adapt_rows)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df_ab.to_csv(out_dir / "table2_synthetic_ablation.csv", index=False)
        df_ad.to_csv(out_dir / "table3_adaptation_controls.csv", index=False)
    return df_ab, df_ad


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    df_ab, df_ad = run(out_dir=args.out_dir)
    print(df_ab.groupby("method")[["id_f1", "shift_f1", "concept_rmse", "delta_rmse", "coverage"]].agg(["mean", "std"]))
    print("\nAdaptation controls:")
    print(df_ad.mean(numeric_only=True))
