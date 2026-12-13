import numpy as np
import torch
import math


def _normalize_seed(seed: int | None) -> int | None:
    if seed is None:
        return None


    return int(seed) & 0xFFFFFFFFFFFFFFFF


def get_action_noise_severity_config(severity: str) -> dict[str, float]:
    severity_cfg = {
        "low": {
            "uniform": 0.25,
            "gaussian": 0.18,
            "constant": 0.10,
            "salt_pepper_prob": 0.12,
            "impulse_prob": 0.20,
            "impulse_mag": 0.45,
            "calibration_bias": 0.10,
            "cauchy_scale": 0.20,
        },
        "medium": {
            "uniform": 0.45,
            "gaussian": 0.35,
            "constant": 0.22,
            "salt_pepper_prob": 0.25,
            "impulse_prob": 0.35,
            "impulse_mag": 0.70,
            "calibration_bias": 0.18,
            "cauchy_scale": 0.35,
        },
        "high": {
            "uniform": 0.70,
            "gaussian": 0.55,
            "constant": 0.35,
            "salt_pepper_prob": 0.40,
            "impulse_prob": 0.50,
            "impulse_mag": 1.00,
            "calibration_bias": 0.60,
            "cauchy_scale": 0.55,
        },
    }
    if severity not in severity_cfg:
        raise ValueError(f"Unsupported action noise severity: {severity}")
    return severity_cfg[severity]


def _make_torch_generator(device: torch.device, seed: int | None):
    normalized_seed = _normalize_seed(seed)
    if normalized_seed is None:
        return None
    gen_device = device.type if device.type in {"cpu", "cuda"} else "cpu"
    generator = torch.Generator(device=gen_device)
    generator.manual_seed(normalized_seed)
    return generator


def apply_action_noise_numpy(
    action: np.ndarray,
    noise_type: str = "gaussian",
    severity: str = "medium",
    seed: int | None = None,
) -> np.ndarray:
    cfg = get_action_noise_severity_config(severity)
    action_array = np.asarray(action)
    original_shape = action_array.shape
    original_dtype = action_array.dtype
    noisy_action = action_array.astype(np.float32, copy=True)
    if noisy_action.ndim == 0:
        noisy_action_2d = noisy_action.reshape(1, 1)
    elif noisy_action.ndim == 1:


        noisy_action_2d = noisy_action.reshape(1, -1)
    else:
        noisy_action_2d = noisy_action.reshape(-1, noisy_action.shape[-1])
    rng = np.random.default_rng(_normalize_seed(seed))
    magnitude = float(cfg["uniform"])
    std = float(cfg["gaussian"])
    constant_mag = float(cfg["constant"])
    salt_pepper_prob = float(cfg["salt_pepper_prob"])
    impulse_prob = float(cfg["impulse_prob"])
    impulse_mag = float(cfg["impulse_mag"])
    calibration_bias = float(cfg["calibration_bias"])
    cauchy_scale = float(cfg["cauchy_scale"])

    if noise_type == "uniform":
        noise = rng.uniform(-magnitude, magnitude, size=noisy_action_2d.shape).astype(np.float32)
        noisy_action_2d = noisy_action_2d + noise
    elif noise_type == "gaussian":
        noise = rng.normal(0.0, std, size=noisy_action_2d.shape).astype(np.float32)
        noisy_action_2d = noisy_action_2d + noise
    elif noise_type == "constant":
        signs = rng.choice([-1.0, 1.0], size=(noisy_action_2d.shape[0], 1)).astype(np.float32)
        noisy_action_2d = noisy_action_2d + signs * constant_mag
    elif noise_type == "calibration_bias":
        bias = rng.uniform(-calibration_bias, calibration_bias, size=(1, noisy_action_2d.shape[-1])).astype(np.float32)
        noisy_action_2d = noisy_action_2d + bias
    elif noise_type == "salt_pepper":
        mask = rng.random(noisy_action_2d.shape) < salt_pepper_prob
        salt = np.full(noisy_action_2d.shape, constant_mag, dtype=np.float32)
        pepper = np.full(noisy_action_2d.shape, -constant_mag, dtype=np.float32)
        noisy_action_2d = np.where(
            mask,
            np.where(rng.random(noisy_action_2d.shape) < 0.5, salt, pepper),
            noisy_action_2d,
        )
    elif noise_type == "impulse":
        mask = rng.random(noisy_action_2d.shape) < impulse_prob
        impulse = rng.uniform(-impulse_mag, impulse_mag, size=noisy_action_2d.shape).astype(np.float32)
        noisy_action_2d = np.where(mask, noisy_action_2d + impulse, noisy_action_2d)
    elif noise_type == "cauchy":
        noise = rng.standard_cauchy(size=noisy_action_2d.shape).astype(np.float32) * cauchy_scale
        noisy_action_2d = noisy_action_2d + noise
    else:
        raise ValueError(f"Unsupported noise type: {noise_type}")

    noisy_action = np.clip(noisy_action_2d, -1.0, 1.0).reshape(original_shape)
    return noisy_action.astype(original_dtype, copy=False)


def apply_action_noise(action, noise_type: str = "gaussian", severity: str = "medium", seed: int | None = None):
    """
    Apply stochastic perturbations in action space to evaluate robustness.

    Args:
        action (torch.Tensor):
            Action tensor of shape (B, T, D), where
            B is the batch size,
            T is the temporal horizon (or chunk length),
            and D = 7 * chunk_size denotes the flattened action dimension.
        noise_type (str):
            Type of noise to apply. Supported options are:
            - "uniform": uniform additive noise
            - "gaussian": zero-mean Gaussian noise
            - "constant": constant signed offset noise
            - "calibration_bias": per-axis calibration offset noise
            - "salt_pepper": sparse salt-and-pepper corruption
            - "impulse": sparse impulse noise
            - "cauchy": heavy-tailed additive noise
        severity (str):
            Perturbation severity. One of: "low", "medium", "high".

    Returns:
        torch.Tensor:
            Noisy action tensor of the same shape as the input, i.e., (B, T, D),
            with values clipped to the valid action range [-1, 1].
    """
    device = action.device
    dtype = action.dtype
    B, T, D = action.shape


    action_flat = action.reshape(-1, D)
    N = action_flat.shape[0]

    cfg = get_action_noise_severity_config(severity)
    generator = _make_torch_generator(device, seed)

    magnitude = float(cfg["uniform"])
    std = float(cfg["gaussian"])
    constant_mag = float(cfg["constant"])
    salt_pepper_prob = float(cfg["salt_pepper_prob"])
    impulse_prob = float(cfg["impulse_prob"])
    impulse_mag = float(cfg["impulse_mag"])
    calibration_bias = float(cfg["calibration_bias"])
    cauchy_scale = float(cfg["cauchy_scale"])

    noise = torch.zeros_like(action_flat, dtype=torch.float32)

    if noise_type == "uniform":
        noise = (torch.rand((N, D), device=device, dtype=torch.float32, generator=generator) * 2.0 - 1.0) * magnitude
        noisy_action_flat = action_flat.float() + noise
    elif noise_type == "gaussian":
        noise = torch.randn((N, D), device=device, dtype=torch.float32, generator=generator) * std
        noisy_action_flat = action_flat.float() + noise
    elif noise_type == "constant":
        signs = torch.where(
            torch.rand((N, 1), device=device, dtype=torch.float32, generator=generator) > 0.5,
            torch.ones((N, 1), device=device, dtype=torch.float32),
            -torch.ones((N, 1), device=device, dtype=torch.float32),
        )
        noisy_action_flat = action_flat.float() + signs * constant_mag
    elif noise_type == "calibration_bias":
        bias = (
            torch.rand((1, D), device=device, dtype=torch.float32, generator=generator) * 2.0 - 1.0
        ) * calibration_bias
        noisy_action_flat = action_flat.float() + bias
    elif noise_type == "salt_pepper":
        mask = torch.rand((N, D), device=device, dtype=torch.float32, generator=generator) < salt_pepper_prob
        salt_mask = torch.rand((N, D), device=device, dtype=torch.float32, generator=generator) > 0.5
        noisy_action_flat = action_flat.float().clone()
        noisy_action_flat[mask & salt_mask] = constant_mag
        noisy_action_flat[mask & ~salt_mask] = -constant_mag
    elif noise_type == "impulse":
        mask = torch.rand((N, D), device=device, dtype=torch.float32, generator=generator) < impulse_prob
        impulse_values = (
            torch.rand((N, D), device=device, dtype=torch.float32, generator=generator) * 2.0 - 1.0
        ) * impulse_mag
        noisy_action_flat = action_flat.float() + impulse_values * mask.float()
    elif noise_type == "cauchy":
        u = torch.rand((N, D), device=device, dtype=torch.float32, generator=generator)
        cauchy_noise = torch.tan(math.pi * (u - 0.5)) * cauchy_scale
        noisy_action_flat = action_flat.float() + cauchy_noise
    else:
        raise ValueError(f"Unsupported noise type: {noise_type}")


    noisy_action_flat = torch.clamp(noisy_action_flat, -1.0, 1.0)


    return noisy_action_flat.to(dtype=dtype).view(B, T, D)


def apply_action_noise_per_sample(
    action: torch.Tensor,
    noise_enabled: list[bool] | None = None,
    noise_types: list[str | None] | None = None,
    noise_severities: list[str | None] | None = None,
    noise_seeds: list[int | None] | None = None,
):
    """
    Apply action noise to model outputs on a per-sample basis.

    Args:
        action: Tensor of shape (B, T, D).
        noise_enabled: Per-sample enable flags.
        noise_types: Per-sample noise types.
        noise_severities: Per-sample severities.
        noise_seeds: Per-sample deterministic seeds.

    Returns:
        Tensor with noise applied only to the selected samples.
    """
    if action.dim() != 3:
        raise ValueError(f"Expected action tensor with shape (B, T, D), got {tuple(action.shape)}")

    batch_size = action.shape[0]
    if noise_enabled is None:
        noise_enabled = [False] * batch_size
    if noise_types is None:
        noise_types = [None] * batch_size
    if noise_severities is None:
        noise_severities = ["medium"] * batch_size
    if noise_seeds is None:
        noise_seeds = [None] * batch_size

    if not (len(noise_enabled) == len(noise_types) == len(noise_severities) == len(noise_seeds) == batch_size):
        raise ValueError("Per-sample action noise metadata must match batch size")

    noisy_action = action.clone()
    for idx in range(batch_size):
        if not noise_enabled[idx] or noise_types[idx] is None:
            continue
        noisy_action[idx : idx + 1] = apply_action_noise(
            noisy_action[idx : idx + 1],
            noise_type=str(noise_types[idx]),
            severity=str(noise_severities[idx] or "medium"),
            seed=noise_seeds[idx],
        )
    return noisy_action
