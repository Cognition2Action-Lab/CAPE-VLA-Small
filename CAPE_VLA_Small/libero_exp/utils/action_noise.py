import math
import numpy as np
import torch


def normalize_seed(seed):
    if seed is None:
        return None
    try:
        seed_int = int(seed)
    except (TypeError, ValueError):
        return None
    if seed_int < 0:
        return None
    return seed_int & 0xFFFFFFFFFFFFFFFF


def get_action_noise_severity_config(severity):
    severity_cfg = {
        "low": {
            "uniform": 0.25,
            "gaussian": 0.18,
            "constant": 0.25,
            "salt_pepper_prob": 0.12,
            "impulse_prob": 0.20,
            "impulse_mag": 0.45,
            "cauchy_scale": 0.20,
        },
        "medium": {
            "uniform": 0.45,
            "gaussian": 0.35,
            "constant": 0.45,
            "salt_pepper_prob": 0.25,
            "impulse_prob": 0.35,
            "impulse_mag": 0.70,
            "cauchy_scale": 0.35,
        },
        "high": {
            "uniform": 0.70,
            "gaussian": 0.55,
            "constant": 0.70,
            "salt_pepper_prob": 0.40,
            "impulse_prob": 0.50,
            "impulse_mag": 1.00,
            "cauchy_scale": 0.55,
        },
    }
    if severity not in severity_cfg:
        raise ValueError(f"Unsupported action noise severity: {severity}")
    return severity_cfg[severity]


def apply_action_noise_numpy(action, noise_type="gaussian", severity="medium", seed=None):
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

    rng = np.random.default_rng(normalize_seed(seed))
    magnitude = float(cfg["uniform"])
    std = float(cfg["gaussian"])
    constant_mag = float(cfg["constant"])
    salt_pepper_prob = float(cfg["salt_pepper_prob"])
    impulse_prob = float(cfg["impulse_prob"])
    impulse_mag = float(cfg["impulse_mag"])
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
        raise ValueError(f"Unsupported action noise type: {noise_type}")

    noisy_action = np.clip(noisy_action_2d, -1.0, 1.0).reshape(original_shape)
    return noisy_action.astype(original_dtype, copy=False)


def _make_torch_generator(device, seed):
    normalized_seed = normalize_seed(seed)
    if normalized_seed is None:
        return None
    gen_device = device.type if device.type in {"cpu", "cuda"} else "cpu"
    generator = torch.Generator(device=gen_device)
    generator.manual_seed(normalized_seed)
    return generator


def apply_action_noise(action, noise_type="gaussian", severity="medium", seed=None):
    squeeze_time = False
    if action.dim() == 2:
        action = action.unsqueeze(1)
        squeeze_time = True
    if action.dim() != 3:
        raise ValueError(f"Expected action tensor with shape (B, T, D) or (B, D), got {tuple(action.shape)}")

    device = action.device
    dtype = action.dtype
    batch_size, horizon, action_dim = action.shape
    action_flat = action.reshape(-1, action_dim)
    num_rows = action_flat.shape[0]

    cfg = get_action_noise_severity_config(severity)
    generator = _make_torch_generator(device, seed)
    magnitude = float(cfg["uniform"])
    std = float(cfg["gaussian"])
    constant_mag = float(cfg["constant"])
    salt_pepper_prob = float(cfg["salt_pepper_prob"])
    impulse_prob = float(cfg["impulse_prob"])
    impulse_mag = float(cfg["impulse_mag"])
    cauchy_scale = float(cfg["cauchy_scale"])

    if noise_type == "uniform":
        noise = (torch.rand((num_rows, action_dim), device=device, dtype=torch.float32, generator=generator) * 2.0 - 1.0) * magnitude
        noisy_action_flat = action_flat.float() + noise
    elif noise_type == "gaussian":
        noise = torch.randn((num_rows, action_dim), device=device, dtype=torch.float32, generator=generator) * std
        noisy_action_flat = action_flat.float() + noise
    elif noise_type == "constant":
        signs = torch.where(
            torch.rand((num_rows, 1), device=device, dtype=torch.float32, generator=generator) > 0.5,
            torch.ones((num_rows, 1), device=device, dtype=torch.float32),
            -torch.ones((num_rows, 1), device=device, dtype=torch.float32),
        )
        noisy_action_flat = action_flat.float() + signs * constant_mag
    elif noise_type == "salt_pepper":
        mask = torch.rand((num_rows, action_dim), device=device, dtype=torch.float32, generator=generator) < salt_pepper_prob
        salt_mask = torch.rand((num_rows, action_dim), device=device, dtype=torch.float32, generator=generator) > 0.5
        noisy_action_flat = action_flat.float().clone()
        noisy_action_flat[mask & salt_mask] = constant_mag
        noisy_action_flat[mask & ~salt_mask] = -constant_mag
    elif noise_type == "impulse":
        mask = torch.rand((num_rows, action_dim), device=device, dtype=torch.float32, generator=generator) < impulse_prob
        impulse = (torch.rand((num_rows, action_dim), device=device, dtype=torch.float32, generator=generator) * 2.0 - 1.0) * impulse_mag
        noisy_action_flat = action_flat.float() + impulse * mask.float()
    elif noise_type == "cauchy":
        u = torch.rand((num_rows, action_dim), device=device, dtype=torch.float32, generator=generator)
        cauchy_noise = torch.tan(math.pi * (u - 0.5)) * cauchy_scale
        noisy_action_flat = action_flat.float() + cauchy_noise
    else:
        raise ValueError(f"Unsupported action noise type: {noise_type}")

    noisy_action = torch.clamp(noisy_action_flat, -1.0, 1.0).to(dtype=dtype).view(batch_size, horizon, action_dim)
    return noisy_action.squeeze(1) if squeeze_time else noisy_action


def _batch_value_to_list(value, batch_size, default=None):
    if value is None:
        return [default] * batch_size
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value] * batch_size


def apply_output_action_noise_from_batch(action, batch):
    enabled = batch.get("output_action_noise_enabled", None)
    if enabled is None:
        return action, False

    batch_size = action.shape[0]
    enabled_list = [bool(item) for item in _batch_value_to_list(enabled, batch_size, False)]
    if not any(enabled_list):
        return action, False

    noise_types = _batch_value_to_list(batch.get("output_action_noise_type", None), batch_size, "")
    severities = _batch_value_to_list(batch.get("output_action_noise_severity", None), batch_size, "medium")
    seeds = _batch_value_to_list(batch.get("output_action_noise_seed", None), batch_size, -1)

    if not (len(enabled_list) == len(noise_types) == len(severities) == len(seeds) == batch_size):
        raise ValueError("Per-sample output action noise metadata must match batch size")

    noisy_action = action.clone()
    for idx in range(batch_size):
        if not enabled_list[idx] or not noise_types[idx]:
            continue
        noisy_action[idx : idx + 1] = apply_action_noise(
            noisy_action[idx : idx + 1],
            noise_type=str(noise_types[idx]),
            severity=str(severities[idx] or "medium"),
            seed=seeds[idx],
        )
    return noisy_action, True
