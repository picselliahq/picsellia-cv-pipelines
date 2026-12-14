"""KLD loss between oriented boxes (Yang et al., "Learning High-Precision
Bounding Box for Rotated Object Detection via Kullback-Leibler Divergence",
NeurIPS 2021), as used by YOLOX-OBB (``yolox/models/KLD_loss.py``).

Each box ``(cx, cy, w, h, angle)`` is turned into a 2-D Gaussian with mean the
centre and covariance ``R diag(w²/4, h²/4) Rᵀ``. The loss is
``1 - 1 / (tau + ln(1 + KL(pred || target)))``: 0 for identical boxes, close
to 1 for far apart ones, and it is the same for a box and its ``w``/``h``
swapped version turned by 90°, so the angle has no boundary problem.

Differences with YOLOX-OBB: one broadcasting implementation instead of a
per-target loop, computed in float32 with sizes clamped away from 0, and the
regression loss is ``KL(pred || target)`` as in the paper (YOLOX-OBB passes
the arguments the other way round in the head, ``KL(target || pred)``).
"""

import math

import torch

MIN_SIZE = 1e-3


def kld(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``KL(N_pred || N_target)`` for boxes ``(..., 5)``; broadcasts."""
    pred = pred.float()
    target = target.float()
    dx = pred[..., 0] - target[..., 0]
    dy = pred[..., 1] - target[..., 1]
    wp = pred[..., 2].clamp(min=MIN_SIZE)
    hp = pred[..., 3].clamp(min=MIN_SIZE)
    wt = target[..., 2].clamp(min=MIN_SIZE)
    ht = target[..., 3].clamp(min=MIN_SIZE)
    at = target[..., 4] * (math.pi / 180.0)
    da = pred[..., 4] * (math.pi / 180.0) - at
    cos_t, sin_t = torch.cos(at), torch.sin(at)
    cos_d2, sin_d2 = torch.cos(da) ** 2, torch.sin(da) ** 2

    # Mahalanobis distance of the centres, in the target's frame
    along_w = dx * cos_t + dy * sin_t
    along_h = dy * cos_t - dx * sin_t
    mahalanobis = 4 * along_w**2 / wt**2 + 4 * along_h**2 / ht**2
    # tr(Σt⁻¹ Σp)
    trace = (wp**2 * cos_d2 + hp**2 * sin_d2) / wt**2 + (
        wp**2 * sin_d2 + hp**2 * cos_d2
    ) / ht**2
    # ln(det Σt / det Σp)
    log_det = 2 * (torch.log(wt) + torch.log(ht) - torch.log(wp) - torch.log(hp))
    return 0.5 * (mahalanobis + trace + log_det) - 1.0


def kld_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = 1.0):
    """Per-box loss in ``[0, 1)``; broadcasts like ``kld``."""
    divergence = kld(pred, target).clamp(min=0.0)
    return 1.0 - 1.0 / (tau + torch.log1p(divergence))
