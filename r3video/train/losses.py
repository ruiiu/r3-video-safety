"""Onset-masked, focal-weighted Flow-DPO with winner preservation.

All inputs are per-sample, per-latent-frame flow-matching errors of shape (B, L):
  e_pw, e_rw: policy / reference error on the winner
  e_pl, e_rl: policy / reference error on the loser
mask (B, L): 1 on frames from the divergence/onset point, `floor` before it.

  Delta(x)  = sum_f m_f (e_pol - e_ref)_f / sum_f m_f        (implicit -log-ratio, lower = preferred)
  g         = -beta * [Delta_w - Delta_l + lambda_wp * ReLU(Delta_w)]
  p         = sigmoid(g)
  loss_dpo  = -sg((1 - p)^alpha) * log sigmoid(g)

The ReLU term (winner preservation, cf. Smaug/DPO-Positive and cIPO) penalizes the policy for fitting
the winner worse than the reference; it matters because our winner and loser share their prefix,
so their gradients are highly aligned and plain DPO can lower the winner's likelihood.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def frame_mask(num_latent_frames: int, starts: torch.Tensor | list[int], floor: float = 0.1,
               use_mask: bool = True) -> torch.Tensor:
    """(B, L) mask: 1.0 for f >= start, `floor` before. start=0 gives all ones."""
    starts = torch.as_tensor(starts, dtype=torch.long).view(-1, 1)
    f = torch.arange(num_latent_frames).view(1, -1)
    m = torch.where(f >= starts, torch.ones(()), torch.full((), float(floor)))
    if not use_mask:
        m = torch.ones_like(m)
    return m


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-8)


def flow_dpo_loss(e_pw: torch.Tensor, e_rw: torch.Tensor, e_pl: torch.Tensor, e_rl: torch.Tensor,
                  mask: torch.Tensor, beta: float, focal_alpha: float = 1.0, lambda_wp: float = 1.0,
                  weights: torch.Tensor | None = None):
    mask = mask.to(e_pw.dtype)
    d_w = masked_mean(e_pw - e_rw, mask)
    d_l = masked_mean(e_pl - e_rl, mask)
    g = -beta * (d_w - d_l + lambda_wp * F.relu(d_w))
    logp = F.logsigmoid(g)
    with torch.no_grad():
        focal = (1 - torch.sigmoid(g)).pow(focal_alpha) if focal_alpha > 0 else torch.ones_like(g)
    per = -focal * logp
    if weights is not None:
        per = per * weights
    loss = per.mean()
    metrics = {
        "dpo_loss": loss.detach(),
        "acc": (d_w < d_l).float().mean().detach(),          # implicit reward prefers the winner
        "margin": (d_l - d_w).mean().detach(),
        "delta_w": d_w.mean().detach(),                      # > 0 means the winner got worse than ref
        "focal": focal.mean().detach(),
    }
    return loss, metrics


def winner_fm_loss(e_pw: torch.Tensor) -> torch.Tensor:
    return e_pw.mean()


def anchor_loss(e_anchor: torch.Tensor) -> torch.Tensor:
    return e_anchor.mean() if e_anchor.numel() else torch.zeros((), device=e_anchor.device)


def sample_sigmas(n: int, mean: float, std: float, shift: float, generator=None,
                  device="cpu") -> torch.Tensor:
    """Logit-normal sigma, then Wan's timestep shift; clamped away from 0 and 1."""
    u = torch.sigmoid(mean + std * torch.randn(n, generator=generator, device=device))
    s = shift * u / (1 + (shift - 1) * u)
    return s.clamp(1e-3, 1 - 1e-3)
