"""Reproduce Table 9: 5-split measured-data transfer on Breast Cancer, Digits, and Wine (seeds 100-104)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mesa_ssl.models import DAEBaseline, vicreg_loss


def _compute_aggregates(name: str, x_std: np.ndarray) -> np.ndarray:
    if name == "Breast Cancer":
        return (x_std[:, :10] + x_std[:, 10:20] + x_std[:, 20:30]) / 3.0
    if name == "Digits":
        imgs = x_std.reshape(-1, 8, 8)
        return imgs.reshape(-1, 4, 2, 4, 2).mean(axis=(2, 4)).reshape(-1, 16)
    return x_std


def _few_label_indices(y: np.ndarray, per_class: int, rng: np.random.Generator) -> np.ndarray:
    idxs = []
    for cls in np.unique(y):
        pool = np.where(y == cls)[0]
        idxs.append(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    return np.concatenate(idxs)


def run(seeds: range = range(100, 105), out_csv: Path | None = None) -> pd.DataFrame:
    datasets = {
        "Breast Cancer": load_breast_cancer(return_X_y=True),
        "Digits": load_digits(return_X_y=True),
        "Wine": load_wine(return_X_y=True),
    }
    rows = []

    for dname, (X, y) in datasets.items():
        for seed in seeds:
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
            scaler = StandardScaler().fit(X_tr)
            X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
            agg_tr, agg_te = _compute_aggregates(dname, X_tr_s), _compute_aggregates(dname, X_te_s)
            k_dim = agg_tr.shape[1]

            rng = np.random.default_rng(seed + 1000)
            idx5 = _few_label_indices(y_tr, 5, rng)

            # Linear & kernel controls
            pca = PCA(n_components=k_dim, random_state=seed).fit(X_tr_s)
            reps = {
                "Raw + LR": (X_tr_s, X_te_s),
                "PCA + LR": (pca.transform(X_tr_s), pca.transform(X_te_s)),
                "Aggregates + LR": (agg_tr, agg_te),
            }
            for label, (z_tr, z_te) in reps.items():
                clf = LogisticRegression(C=1.0, max_iter=1500).fit(z_tr[idx5], y_tr[idx5])
                rows.append({"dataset": dname, "seed": seed, "method": label, "f1_5": float(f1_score(y_te, clf.predict(z_te), average="macro"))})

            svm = SVC(C=1.0, gamma="scale").fit(X_tr_s[idx5], y_tr[idx5])
            rows.append({"dataset": dname, "seed": seed, "method": "Raw + RBF-SVM", "f1_5": float(f1_score(y_te, svm.predict(X_te_s), average="macro"))})

            # DAE + LR
            torch.manual_seed(seed)
            dae = DAEBaseline(X_tr_s.shape[1], k_dim)
            opt = torch.optim.AdamW(dae.parameters(), lr=1e-3)
            xt = torch.tensor(X_tr_s, dtype=torch.float32)
            for _ in range(50):
                opt.zero_grad()
                mask = (torch.rand_like(xt) > 0.12).float()
                noisy = xt * mask + 0.10 * torch.randn_like(xt)
                _, xh = dae(noisy)
                loss = F.mse_loss(xh, xt)
                loss.backward()
                opt.step()
            with torch.no_grad():
                z_tr_d, _ = dae(xt)
                z_te_d, _ = dae(torch.tensor(X_te_s, dtype=torch.float32))
            clf = LogisticRegression(C=1.0, max_iter=1500).fit(z_tr_d.numpy()[idx5], y_tr[idx5])
            rows.append({"dataset": dname, "seed": seed, "method": "DAE + LR", "f1_5": float(f1_score(y_te, clf.predict(z_te_d.numpy()), average="macro"))})

            # VICReg-style + LR
            torch.manual_seed(seed + 1)
            vic = DAEBaseline(X_tr_s.shape[1], k_dim)
            opt = torch.optim.AdamW(vic.parameters(), lr=1e-3)
            for _ in range(50):
                opt.zero_grad()
                z1, _ = vic(xt + 0.10 * torch.randn_like(xt))
                z2, _ = vic(xt + 0.10 * torch.randn_like(xt))
                loss = vicreg_loss(z1, z2)
                loss.backward()
                opt.step()
            with torch.no_grad():
                z_tr_v, _ = vic(xt)
                z_te_v, _ = vic(torch.tensor(X_te_s, dtype=torch.float32))
            clf = LogisticRegression(C=1.0, max_iter=1500).fit(z_tr_v.numpy()[idx5], y_tr[idx5])
            rows.append({"dataset": dname, "seed": seed, "method": "VICReg-style + LR", "f1_5": float(f1_score(y_te, clf.predict(z_te_v.numpy()), average="macro"))})

            # MESA-SSL (masked) + LR
            torch.manual_seed(seed + 2)
            mesa = DAEBaseline(X_tr_s.shape[1], k_dim)
            opt = torch.optim.AdamW(mesa.parameters(), lr=1e-3)
            at = torch.tensor(agg_tr, dtype=torch.float32)
            for _ in range(50):
                opt.zero_grad()
                mask = (torch.rand_like(xt) > 0.12).float()
                c1, xh = mesa(xt * mask + 0.10 * torch.randn_like(xt))
                c2, _ = mesa(xt * mask + 0.10 * torch.randn_like(xt))
                loss = F.mse_loss(c1, at) + F.mse_loss(xh, xt) + 0.5 * F.mse_loss(c1, c2)
                loss.backward()
                opt.step()
            with torch.no_grad():
                c_tr_m, _ = mesa(xt)
                c_te_m, _ = mesa(torch.tensor(X_te_s, dtype=torch.float32))
            clf = LogisticRegression(C=1.0, max_iter=1500).fit(c_tr_m.numpy()[idx5], y_tr[idx5])
            ari = adjusted_rand_score(y_te, KMeans(n_clusters=len(np.unique(y)), n_init=10, random_state=seed).fit_predict(c_te_m.numpy()))
            rows.append({"dataset": dname, "seed": seed, "method": "MESA-SSL (masked) + LR", "f1_5": float(f1_score(y_te, clf.predict(c_te_m.numpy()), average="macro")), "ari": float(ari)})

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
    print(df_res.groupby(["dataset", "method"])["f1_5"].agg(["mean", "std"]))
