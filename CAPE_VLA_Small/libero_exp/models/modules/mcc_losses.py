import torch


def simple_mcc_loss(y_pred, y_true, sigma=0.5, eps=1e-8):
    """Gaussian-kernel maximum correntropy loss."""
    error = (y_pred.float() - y_true.float()).reshape(-1, y_pred.shape[-1])
    residual = error.square().mean(dim=-1)
    sigma_sq = torch.as_tensor(sigma, device=residual.device, dtype=residual.dtype).square()
    kernel = torch.exp(-residual / (2.0 * sigma_sq + eps))
    return 1.0 - kernel.mean()


def robust_scale_heavy_tailed_mcc_loss(
    y_pred,
    y_true,
    mad_weight=1.4826,
    min_scale=1e-4,
    max_scale=None,
    eps=1e-8,
):
    """
    Robust-scale heavy-tailed MCC from the reference VLA-TMEE project.

    The residual scale is estimated from the batch residual distribution using
    a detached MAD-based plug-in estimator, then used in a rational-quadratic
    correntropy kernel. This keeps the objective robust without requiring a
    hand-tuned sigma during training.
    """
    error = (y_pred.float() - y_true.float()).reshape(-1, y_pred.shape[-1])
    residual = error.square().mean(dim=-1)

    residual_for_scale = residual.detach()
    median = torch.median(residual_for_scale)
    mad = torch.median(torch.abs(residual_for_scale - median))
    scale = median + float(mad_weight) * mad
    scale = scale.clamp_min(float(min_scale))
    if max_scale is not None and float(max_scale) > 0:
        scale = scale.clamp_max(float(max_scale))

    kernel = 1.0 / (1.0 + residual / (scale + eps))
    return 1.0 - kernel.mean()


def mcc_loss(y_pred, y_true, sigma=0.5, mcc_type="mcc", eps=1e-8):
    mcc_type = str(mcc_type).lower()
    if mcc_type in {"mcc", "simple", "simple-mcc", "simple_mcc"}:
        return simple_mcc_loss(y_pred, y_true, sigma=sigma, eps=eps)
    if mcc_type in {"rsht", "rs-ht-mcc", "rs_ht_mcc", "robust-scale-ht-mcc"}:
        return robust_scale_heavy_tailed_mcc_loss(y_pred, y_true, eps=eps)
    raise ValueError(f"Unsupported MCC type: {mcc_type}. Expected 'mcc' or 'rs-ht-mcc'.")
