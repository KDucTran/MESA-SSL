"""Neural architectures and training routines for MESA-SSL and MIR-SSL."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MESASSLEncoder(nn.Module):
    """Encoder phi_theta(X) = (c_theta(X), n_theta(X)) and decoder D_psi."""

    def __init__(self, input_dim: int, concept_dim: int, nuisance_dim: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.concept_head = nn.Linear(hidden_dim, concept_dim)
        self.nuisance_head = nn.Linear(hidden_dim, nuisance_dim)
        self.decoder = nn.Sequential(
            nn.Linear(concept_dim + nuisance_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.concept_head(h), self.nuisance_head(h)

    def decode(self, c: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([c, n], dim=-1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c, n = self.encode(x)
        x_hat = self.decode(c, n)
        return c, n, x_hat


class MIRSSLResidual(nn.Module):
    """Regularized 48-unit two-hidden-layer residual network r_theta(x) for Eq. (15)."""

    def __init__(self, input_dim: int, concept_dim: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, concept_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DAEBaseline(nn.Module):
    """Denoising autoencoder control with dimension-matched bottleneck."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_widths: Tuple[int, int] = (128, 96)) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_widths[0]),
            nn.ReLU(),
            nn.Linear(hidden_widths[0], hidden_widths[1]),
            nn.ReLU(),
            nn.Linear(hidden_widths[1], latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_widths[1]),
            nn.ReLU(),
            nn.Linear(hidden_widths[1], hidden_widths[0]),
            nn.ReLU(),
            nn.Linear(hidden_widths[0], input_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return z, self.decoder(z)


def vicreg_loss(z1: torch.Tensor, z2: torch.Tensor, inv_w: float = 16.0, var_w: float = 14.0, cov_w: float = 1.2) -> torch.Tensor:
    """VICReg-style invariance, variance, and covariance objective."""
    inv = F.mse_loss(z1, z2)
    std1 = torch.sqrt(z1.var(dim=0) + 1e-4)
    std2 = torch.sqrt(z2.var(dim=0) + 1e-4)
    var = 0.5 * (torch.mean(F.relu(1.0 - std1)) + torch.mean(F.relu(1.0 - std2)))

    def _off_diag_cov(z: torch.Tensor) -> torch.Tensor:
        zc = z - z.mean(dim=0)
        cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
        d = cov.shape[0]
        off = cov - torch.diag(torch.diag(cov))
        return torch.sum(off ** 2) / d

    cov = _off_diag_cov(z1) + _off_diag_cov(z2)
    return inv_w * inv + var_w * var + cov_w * cov


def train_mesa_ssl(
    x: np.ndarray,
    x_plus: np.ndarray,
    delta: np.ndarray,
    anchor_mask: Optional[np.ndarray] = None,
    anchors: Optional[np.ndarray] = None,
    concept_dim: int = 3,
    nuisance_dim: int = 5,
    hidden_dim: int = 48,
    epochs: int = 60,
    lr: float = 2e-3,
    lambda_eq: float = 2.5,
    lambda_anc: float = 3.0,
    lambda_dec: float = 0.0,
    seed: int = 0,
) -> MESASSLEncoder:
    """Train MESA-SSL encoder-decoder under Eq. (7)."""
    torch.manual_seed(seed)
    model = MESASSLEncoder(x.shape[1], concept_dim, nuisance_dim, hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    xt = torch.tensor(x, dtype=torch.float32)
    xpt = torch.tensor(x_plus, dtype=torch.float32)
    dt = torch.tensor(delta, dtype=torch.float32)
    has_anc = anchor_mask is not None and anchors is not None and np.any(anchor_mask) and lambda_anc > 0.0
    if has_anc:
        amask = torch.tensor(anchor_mask, dtype=torch.bool)
        at = torch.tensor(anchors, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        c, n, x_hat = model(xt)
        c_p, _, _ = model(xpt)
        loss = F.mse_loss(x_hat, xt)
        if lambda_eq > 0.0:
            loss = loss + lambda_eq * F.mse_loss(c_p - c, dt)
        if has_anc:
            loss = loss + lambda_anc * F.mse_loss(c[amask], at[amask])
        if lambda_dec > 0.0:
            cc = c - c.mean(dim=0)
            nc = n - n.mean(dim=0)
            cov = (cc.T @ nc) / max(c.shape[0] - 1, 1)
            loss = loss + lambda_dec * torch.sum(cov ** 2)
        loss.backward()
        opt.step()
    model.eval()
    return model


def train_mir_ssl_residual(
    x: np.ndarray,
    x_plus: np.ndarray,
    delta: np.ndarray,
    c_gls: np.ndarray,
    c_gls_plus: np.ndarray,
    anchor_mask: Optional[np.ndarray] = None,
    anchors: Optional[np.ndarray] = None,
    m_c: Optional[np.ndarray] = None,
    hidden_dim: int = 48,
    epochs: int = 60,
    lr: float = 2e-3,
    lambda_delta: float = 2.5,
    lambda_anc: float = 3.0,
    lambda_r: float = 1.0,
    seed: int = 0,
) -> Tuple[MIRSSLResidual, np.ndarray]:
    """Train MIR-SSL residual network under Eq. (15) and calibrate mean offset."""
    torch.manual_seed(seed)
    concept_dim = delta.shape[1]
    res_net = MIRSSLResidual(x.shape[1], concept_dim, hidden_dim)
    opt = torch.optim.AdamW(res_net.parameters(), lr=lr, weight_decay=1e-4)

    xt = torch.tensor(x, dtype=torch.float32)
    xpt = torch.tensor(x_plus, dtype=torch.float32)
    dt = torch.tensor(delta, dtype=torch.float32)
    gt = torch.tensor(c_gls, dtype=torch.float32)
    gpt = torch.tensor(c_gls_plus, dtype=torch.float32)

    has_anc = anchor_mask is not None and anchors is not None and np.any(anchor_mask) and lambda_anc > 0.0
    if has_anc:
        amask = torch.tensor(anchor_mask, dtype=torch.bool)
        at = torch.tensor(anchors, dtype=torch.float32)

    res_net.train()
    for _ in range(epochs):
        opt.zero_grad()
        r = res_net(xt)
        r_p = res_net(xpt)
        c_mir = gt + r
        c_mir_p = gpt + r_p
        loss = lambda_delta * F.mse_loss(c_mir_p - c_mir, dt) + lambda_r * 0.5 * (
            torch.mean(torch.sum(r ** 2, dim=-1)) + torch.mean(torch.sum(r_p ** 2, dim=-1))
        )
        if has_anc:
            loss = loss + lambda_anc * F.mse_loss(c_mir[amask], at[amask])
        loss.backward()
        opt.step()

    res_net.eval()
    with torch.no_grad():
        pred = (gt + res_net(xt)).numpy()
    target_mean = np.zeros(concept_dim) if m_c is None else np.asarray(m_c, dtype=float)
    offset = np.zeros(concept_dim) if has_anc else (target_mean - np.mean(pred, axis=0))
    return res_net, offset
