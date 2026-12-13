import torch


def simple_mcc_loss(y_pred, y_true, sigma: float = 10.0, eps: float = 1e-8):
    """
    Maximum Correntropy Criterion (MCC) loss with a Gaussian kernel.

    For VLA action prediction, the kernel is computed on the mean squared
    residual of each action vector. This keeps sigma independent of action
    dimensionality and preserves the MCC-to-MSE approximation for large sigma.
    """
    error = (y_pred.float() - y_true.float()).reshape(-1, y_pred.shape[-1])
    vector = (error ** 2).mean(dim=-1)
    kernel = torch.exp(-vector / (2 * (sigma ** 2) + eps))
    return 1.0 - kernel.mean()
