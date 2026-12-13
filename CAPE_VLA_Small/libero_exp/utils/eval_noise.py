import hashlib
from contextlib import contextmanager

import cv2
import numpy as np


def build_disturbance_config(condition, visual_noise, action_noise, environment_noise):
    condition = str(condition or "clean")
    visual_noise = visual_noise or None
    action_noise = action_noise or None
    environment_noise = environment_noise or None

    if condition == "clean":
        return {
            "enable_visual_noise": False,
            "enable_action_noise": False,
            "enable_environment_noise": False,
            "visual_noise_type": None,
            "action_noise_type": None,
            "environment_noise_type": None,
        }
    if condition == "visual_only":
        if visual_noise is None:
            raise ValueError("visual_only requires eval.visual_noise")
        return {
            "enable_visual_noise": True,
            "enable_action_noise": False,
            "enable_environment_noise": False,
            "visual_noise_type": visual_noise,
            "action_noise_type": None,
            "environment_noise_type": None,
        }
    if condition == "single":
        specified = [
            ("visual", visual_noise),
            ("action", action_noise),
            ("environment", environment_noise),
        ]
        specified = [(name, value) for name, value in specified if value is not None]
        if len(specified) != 1:
            raise ValueError(
                "single requires exactly one of eval.visual_noise, eval.action_noise, or "
                "eval.environment_noise to be set"
            )
        modality, noise_value = specified[0]
        return {
            "enable_visual_noise": modality == "visual",
            "enable_action_noise": modality == "action",
            "enable_environment_noise": modality == "environment",
            "visual_noise_type": noise_value if modality == "visual" else None,
            "action_noise_type": noise_value if modality == "action" else None,
            "environment_noise_type": noise_value if modality == "environment" else None,
        }
    if condition == "action_only":
        if action_noise is None:
            raise ValueError("action_only requires eval.action_noise")
        return {
            "enable_visual_noise": False,
            "enable_action_noise": True,
            "enable_environment_noise": False,
            "visual_noise_type": None,
            "action_noise_type": action_noise,
            "environment_noise_type": None,
        }
    if condition == "env_only":
        if environment_noise is None:
            raise ValueError("env_only requires eval.environment_noise")
        return {
            "enable_visual_noise": False,
            "enable_action_noise": False,
            "enable_environment_noise": True,
            "visual_noise_type": None,
            "action_noise_type": None,
            "environment_noise_type": environment_noise,
        }
    if condition == "mixed_action_visual":
        return {
            "enable_visual_noise": True,
            "enable_action_noise": True,
            "enable_environment_noise": False,
            "visual_noise_type": visual_noise or "blur",
            "action_noise_type": action_noise or "gaussian",
            "environment_noise_type": None,
        }
    if condition == "mixed_action_environment":
        return {
            "enable_visual_noise": False,
            "enable_action_noise": True,
            "enable_environment_noise": True,
            "visual_noise_type": None,
            "action_noise_type": action_noise or "gaussian",
            "environment_noise_type": environment_noise or "shadow",
        }
    if condition == "mixed_visual_environment":
        return {
            "enable_visual_noise": True,
            "enable_action_noise": False,
            "enable_environment_noise": True,
            "visual_noise_type": visual_noise or "blur",
            "action_noise_type": None,
            "environment_noise_type": environment_noise or "shadow",
        }
    if condition == "mixed_all":
        if visual_noise is None or action_noise is None or environment_noise is None:
            raise ValueError("mixed_all requires eval.visual_noise, eval.action_noise, and eval.environment_noise")
        return {
            "enable_visual_noise": True,
            "enable_action_noise": True,
            "enable_environment_noise": True,
            "visual_noise_type": visual_noise,
            "action_noise_type": action_noise,
            "environment_noise_type": environment_noise,
        }
    if condition == "joint":
        if visual_noise is None or action_noise is None:
            raise ValueError("joint requires eval.visual_noise and eval.action_noise")
        return {
            "enable_visual_noise": True,
            "enable_action_noise": True,
            "enable_environment_noise": False,
            "visual_noise_type": visual_noise,
            "action_noise_type": action_noise,
            "environment_noise_type": None,
        }
    raise ValueError(f"Unsupported eval noise condition: {condition}")


def stable_seed(*parts):
    payload = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def apply_eval_visual_noise(image, noise_type, severity="medium", seed=42, past_image_list=None):
    if noise_type is None:
        return image
    if noise_type in {
        "gaussian",
        "salt_pepper",
        "blur",
        "image_shift",
        "image_rotation",
        "enhanced_color_jitter",
    }:
        return apply_robustvla_image_noise_with_severity(
            image=image,
            noise_type=noise_type,
            severity=severity,
            seed=seed,
            past_image_list=past_image_list,
        )

    parts = str(noise_type).split("_")
    if len(parts) < 3:
        raise ValueError(f"Unsupported eval visual noise type: {noise_type}")
    return apply_image_perturbation(
        image=image,
        category=parts[0],
        ptype=parts[1],
        variant=parts[2],
        seed=seed,
        past_image_list=past_image_list,
    )


def apply_eval_environment_noise(image, noise_type, severity="medium", seed=42, past_image_list=None):
    if noise_type is None:
        return image
    return apply_robustvla_environment_noise_with_severity(
        image=image,
        noise_type=noise_type,
        severity=severity,
        seed=seed,
        past_image_list=past_image_list,
    )


def apply_image_perturbation(image, category, ptype, variant, seed=42, past_image_list=None):
    mapping = {
        "degradation": {
            "blur": {
                "gaussian": gaussian_blur,
                "motion": motion_blur,
            },
            "noise": {
                "gaussian": gaussian_noise,
                "sAp": salt_and_pepper,
            },
            "appearance": {
                "shadow": add_shadow,
                "light": light_intensity,
                "jitter": color_jitter,
                "stain": scratch_and_stain,
            },
            "geometry": {
                "shift": image_shift,
                "rotation": image_rotation,
            },
        },
        "occlusion": {
            "full": {
                "black": full_black,
                "cross": cross_image,
            },
            "partial": {
                "exposure": partial_exposure,
                "mask": partial_mask,
                "random": random_occlusion,
                "object": object_occlusion,
            },
        },
    }

    try:
        func = mapping[category][ptype][variant]
    except KeyError as exc:
        raise ValueError(f"Invalid eval visual perturbation: {category} / {ptype} / {variant}") from exc

    if variant == "cross":
        return func(image.copy(), seed, past_image_list)
    return func(image.copy(), seed)


def apply_robustvla_image_noise_with_severity(image, noise_type, severity="medium", seed=42, past_image_list=None):
    severity_cfg = {
        "low": {
            "gaussian_std": 25,
            "sp_amount": 0.12,
            "blur_kernel": (9, 9),
            "blur_sigma": 3,
            "shift_ratio": 0.10,
            "rotation_angle": 20.0,
            "jitter_brightness": (0.25, 1.8),
            "jitter_contrast": (0.1, 2.4),
        },
        "medium": {
            "gaussian_std": 50,
            "sp_amount": 0.25,
            "blur_kernel": (15, 15),
            "blur_sigma": 5,
            "shift_ratio": 0.20,
            "rotation_angle": 40.0,
            "jitter_brightness": (0.15, 2.1),
            "jitter_contrast": (0.05, 2.8),
        },
        "high": {
            "gaussian_std": 100,
            "sp_amount": 0.40,
            "blur_kernel": (31, 31),
            "blur_sigma": 9,
            "shift_ratio": 0.30,
            "rotation_angle": 60.0,
            "jitter_brightness": (0.05, 2.5),
            "jitter_contrast": (0.02, 3.2),
        },
    }
    color_jitter_cfg = {
        "low": {
            "jitter_brightness": (0.05, 2.5),
            "jitter_contrast": (0.02, 3.2),
        },
        "medium": {
            "jitter_brightness": (0.02, 3.0),
            "jitter_contrast": (0.01, 4.0),
        },
        "high": {
            "jitter_brightness": (0.00, 4.0),
            "jitter_contrast": (0.00, 5.0),
        },
    }
    if severity not in severity_cfg:
        raise ValueError(f"Unsupported image noise severity: {severity}")
    cfg = severity_cfg[severity]

    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        img = image.copy()

        if noise_type == "gaussian":
            noise = np.random.normal(0, cfg["gaussian_std"], img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif noise_type == "salt_pepper":
            amount = cfg["sp_amount"]
            salt_vs_pepper = 0.5
            h, w = img.shape[:2]
            num_pixels = h * w
            num_salt = int(amount * num_pixels * salt_vs_pepper)
            num_pepper = int(amount * num_pixels * (1.0 - salt_vs_pepper))
            salt_coords = (np.random.randint(0, h, num_salt), np.random.randint(0, w, num_salt))
            pepper_coords = (np.random.randint(0, h, num_pepper), np.random.randint(0, w, num_pepper))
            img[salt_coords[0], salt_coords[1], :] = 255
            img[pepper_coords[0], pepper_coords[1], :] = 0
        elif noise_type == "blur":
            img = cv2.GaussianBlur(img, cfg["blur_kernel"], sigmaX=cfg["blur_sigma"], sigmaY=cfg["blur_sigma"])
        elif noise_type == "image_shift":
            h, w = img.shape[:2]
            max_shift_x = max(1, int(w * cfg["shift_ratio"]))
            max_shift_y = max(1, int(h * cfg["shift_ratio"]))
            shift_x = np.random.randint(-max_shift_x, max_shift_x + 1)
            shift_y = np.random.randint(-max_shift_y, max_shift_y + 1)
            matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        elif noise_type == "image_rotation":
            h, w = img.shape[:2]
            angle = np.random.uniform(-cfg["rotation_angle"], cfg["rotation_angle"])
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        elif noise_type == "enhanced_color_jitter":
            color_cfg = color_jitter_cfg[severity]
            img = img.astype(np.float32)
            brightness = np.random.uniform(*color_cfg["jitter_brightness"])
            contrast = np.random.uniform(*color_cfg["jitter_contrast"])
            img = img * brightness
            mean = img.mean(axis=(0, 1), keepdims=True)
            img = (img - mean) * contrast + mean
            img = np.clip(img, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported RobustVLA-style image noise type: {noise_type}")

        if is_chw:
            img = img.transpose(2, 0, 1)
        return img


def apply_robustvla_environment_noise_with_severity(
    image,
    noise_type,
    severity="medium",
    seed=42,
    past_image_list=None,
):
    severity_cfg = {
        "low": {
            "light_range": (0.60, 1.30),
            "direction_strength": (0.35, 0.55),
            "shadow_factor": (0.12, 0.35),
            "shadow_ratio": (0.45, 0.60),
            "random_occ_ratio": (0.24, 0.34),
            "object_occ_ratio": (0.28, 0.40),
            "scratch_count": 2,
            "stain_count": 2,
            "scratch_thickness": (1, 2),
            "stain_radius_ratio": (0.03, 0.06),
        },
        "medium": {
            "light_range": (0.40, 1.70),
            "direction_strength": (0.60, 0.80),
            "shadow_factor": (0.05, 0.25),
            "shadow_ratio": (0.60, 0.78),
            "random_occ_ratio": (0.38, 0.50),
            "object_occ_ratio": (0.42, 0.56),
            "scratch_count": 4,
            "stain_count": 4,
            "scratch_thickness": (2, 4),
            "stain_radius_ratio": (0.06, 0.10),
        },
        "high": {
            "light_range": (0.20, 2.20),
            "direction_strength": (0.80, 1.10),
            "shadow_factor": (0.00, 0.15),
            "shadow_ratio": (0.72, 0.92),
            "random_occ_ratio": (0.56, 0.72),
            "object_occ_ratio": (0.58, 0.76),
            "scratch_count": 7,
            "stain_count": 7,
            "scratch_thickness": (5, 8),
            "stain_radius_ratio": (0.12, 0.22),
        },
    }
    if severity not in severity_cfg:
        raise ValueError(f"Unsupported environment noise severity: {severity}")
    if noise_type not in {
        "light_intensity",
        "light_direction",
        "shadow",
        "random_occlusion",
        "object_occlusion",
        "scratch_stain",
    }:
        raise ValueError(f"Unsupported environment noise type: {noise_type}")

    cfg = severity_cfg[severity]

    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)

        img = image.astype(np.float32).copy()
        h, w = img.shape[:2]

        if noise_type == "light_intensity":
            factor = np.random.uniform(*cfg["light_range"])
            img = np.clip(img * factor, 0, 255)
        elif noise_type == "light_direction":
            y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
            center_x = np.random.uniform(w * 0.2, w * 0.8)
            center_y = np.random.uniform(h * 0.2, h * 0.8)
            direction = np.random.uniform(0.0, 2.0 * np.pi)
            strength = np.random.uniform(*cfg["direction_strength"])
            projection = (x_grid - center_x) * np.cos(direction) + (y_grid - center_y) * np.sin(direction)
            projection = projection - projection.min()
            projection = projection / max(projection.max(), 1e-6)
            mask = 1.0 - strength * projection
            mask = np.clip(mask, 0.2, 1.2)[..., None]
            img = np.clip(img * mask, 0, 255)
        elif noise_type == "shadow":
            shadow_w = max(1, int(np.random.uniform(*cfg["shadow_ratio"]) * w))
            shadow_h = max(1, int(np.random.uniform(*cfg["shadow_ratio"]) * h))
            x0 = np.random.randint(0, max(1, w - shadow_w + 1))
            y0 = np.random.randint(0, max(1, h - shadow_h + 1))
            factor = np.random.uniform(*cfg["shadow_factor"])
            mask = np.ones((h, w), dtype=np.float32)
            mask[y0:y0 + shadow_h, x0:x0 + shadow_w] = factor
            blur_kernel = max(7, int(min(h, w) * 0.08))
            if blur_kernel % 2 == 0:
                blur_kernel += 1
            mask = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), sigmaX=0, sigmaY=0)
            img *= mask[..., None]
            img = np.clip(img, 0, 255)
        elif noise_type == "random_occlusion":
            occ_w = max(1, int(np.random.uniform(*cfg["random_occ_ratio"]) * w))
            occ_h = max(1, int(np.random.uniform(*cfg["random_occ_ratio"]) * h))
            x0 = np.random.randint(0, max(1, w - occ_w + 1))
            y0 = np.random.randint(0, max(1, h - occ_h + 1))
            color = np.random.randint(0, 48, size=(3,), dtype=np.uint8)
            img[y0:y0 + occ_h, x0:x0 + occ_w] = color
        elif noise_type == "object_occlusion":
            occ_w = max(1, int(np.random.uniform(*cfg["object_occ_ratio"]) * w))
            occ_h = max(1, int(np.random.uniform(*cfg["object_occ_ratio"]) * h))
            x_min = w // 4
            x_max = max(x_min + 1, 3 * w // 4 - occ_w + 1)
            y_min = h // 4
            y_max = max(y_min + 1, 3 * h // 4 - occ_h + 1)
            x0 = np.random.randint(x_min, x_max)
            y0 = np.random.randint(y_min, y_max)
            color = np.random.randint(0, 32, size=(3,), dtype=np.uint8)
            img[y0:y0 + occ_h, x0:x0 + occ_w] = color
        elif noise_type == "scratch_stain":
            scratch_color = tuple(int(v) for v in np.random.randint(0, 256, size=(3,)))
            for _ in range(cfg["scratch_count"]):
                x1 = np.random.randint(0, w)
                y1 = np.random.randint(0, h)
                x2 = np.random.randint(0, w)
                y2 = np.random.randint(0, h)
                thickness = np.random.randint(cfg["scratch_thickness"][0], cfg["scratch_thickness"][1] + 1)
                cv2.line(img, (x1, y1), (x2, y2), scratch_color, thickness=thickness)
            for _ in range(cfg["stain_count"]):
                cx = np.random.randint(0, w)
                cy = np.random.randint(0, h)
                radius = max(2, int(np.random.uniform(*cfg["stain_radius_ratio"]) * min(h, w)))
                cv2.circle(img, (cx, cy), radius, scratch_color, -1)

        img = np.clip(img, 0, 255).astype(np.uint8)
        if is_chw:
            img = img.transpose(2, 0, 1)
        return img


@contextmanager
def temp_numpy_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def gaussian_blur(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        kernel_choices = [(11, 11), (15, 15), (21, 21)]
        kernel = kernel_choices[np.random.randint(len(kernel_choices))]
        sigma = np.random.choice([1.0, 5.0 / 3.0, 7.0 / 3.0])
        img = cv2.GaussianBlur(image, kernel, sigmaX=sigma, sigmaY=sigma)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def motion_blur(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        direction = np.random.choice(["horizontal", "vertical", "diagonal"])
        kernel_size = int(np.random.choice([15, 25, 35]))
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        if direction == "horizontal":
            kernel[int((kernel_size - 1) / 2), :] = 1.0
        elif direction == "vertical":
            kernel[:, int((kernel_size - 1) / 2)] = 1.0
        else:
            np.fill_diagonal(kernel, 1.0)
        kernel /= kernel.sum()
        img = cv2.filter2D(image, -1, kernel)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def gaussian_noise(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        std = np.random.choice([25, 50, 75])
        noise = np.random.normal(0, std, image.shape).astype(np.int16)
        img = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def salt_and_pepper(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        amount = np.random.choice([0.05, 0.1, 0.2])
        salt_vs_pepper = 0.5
        img = image.copy()
        h, w = image.shape[:2]
        num_pixels = h * w
        num_salt = int(amount * num_pixels * salt_vs_pepper)
        num_pepper = int(amount * num_pixels * (1.0 - salt_vs_pepper))
        salt_coords = (np.random.randint(0, h, num_salt), np.random.randint(0, w, num_salt))
        pepper_coords = (np.random.randint(0, h, num_pepper), np.random.randint(0, w, num_pepper))
        if image.ndim == 2:
            img[salt_coords] = 255
            img[pepper_coords] = 0
        else:
            img[salt_coords[0], salt_coords[1], :] = 255
            img[pepper_coords[0], pepper_coords[1], :] = 0
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def full_black(image, seed):
    return np.zeros_like(image)


def cross_image(image, seed, past_image_list=None):
    with temp_numpy_seed(seed):
        if past_image_list is None:
            raise ValueError("cross image perturbation requires past_image_list")
        return past_image_list[-1]


def partial_exposure(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        h, w = image.shape[:2]
        min_dim = min(h, w)
        intensity = np.random.choice([0.6, 0.7, 0.85])
        radius = int(min_dim * np.random.choice([1 / 6, 1 / 3, 1 / 2]))
        center_x = int(0.5 * w)
        center_y = int(0.5 * h)
        y_grid, x_grid = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)
        mask = np.exp(-(dist_from_center ** 2) / (2 * (radius ** 2)))
        mask = (mask * intensity).astype(np.float32)
        if image.ndim == 3 and image.shape[2] == 3:
            mask = np.expand_dims(mask, axis=2)
        img = image.astype(np.float32)
        img = img + mask * (255 - img)
        img = np.clip(img, 0, 255).astype(np.uint8)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def partial_mask(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        h, w = image.shape[:2]
        min_dim = min(h, w)
        x = int(np.random.choice([w * 1 / 4, w * 2 / 4, w * 3 / 4]))
        radius = int(min_dim * np.random.choice([1 / 6, 1 / 3, 1 / 2]))
        img = image.copy()
        cv2.circle(img, (x, h // 2), radius, (0, 0, 0), -1)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def random_occlusion(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        img = image.copy()
        h, w = img.shape[:2]
        occ_w = np.random.randint(max(1, w // 10), max(2, w // 4 + 1))
        occ_h = np.random.randint(max(1, h // 10), max(2, h // 4 + 1))
        x0 = np.random.randint(0, max(1, w - occ_w + 1))
        y0 = np.random.randint(0, max(1, h - occ_h + 1))
        color = np.random.randint(0, 256, size=(3,), dtype=np.uint8)
        img[y0:y0 + occ_h, x0:x0 + occ_w] = color
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def object_occlusion(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        img = image.copy()
        h, w = img.shape[:2]
        occ_w = np.random.randint(max(1, w // 8), max(2, w // 3 + 1))
        occ_h = np.random.randint(max(1, h // 8), max(2, h // 3 + 1))
        x0 = np.random.randint(w // 4, max(w // 4 + 1, 3 * w // 4 - occ_w + 1))
        y0 = np.random.randint(h // 4, max(h // 4 + 1, 3 * h // 4 - occ_h + 1))
        color = np.random.randint(0, 256, size=(3,), dtype=np.uint8)
        img[y0:y0 + occ_h, x0:x0 + occ_w] = color
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def image_shift(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        h, w = image.shape[:2]
        max_shift_x = max(1, int(w * np.random.choice([0.05, 0.1, 0.15])))
        max_shift_y = max(1, int(h * np.random.choice([0.05, 0.1, 0.15])))
        shift_x = np.random.randint(-max_shift_x, max_shift_x + 1)
        shift_y = np.random.randint(-max_shift_y, max_shift_y + 1)
        matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        img = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def image_rotation(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        h, w = image.shape[:2]
        angle = np.random.uniform(-30.0, 30.0)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def add_shadow(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        img = image.astype(np.float32).copy()
        h, w = img.shape[:2]
        x0 = np.random.randint(0, max(1, w // 2))
        y0 = np.random.randint(0, max(1, h // 2))
        shadow_w = np.random.randint(max(1, w // 4), max(2, w // 2 + 1))
        shadow_h = np.random.randint(max(1, h // 4), max(2, h // 2 + 1))
        factor = np.random.uniform(0.25, 0.75)
        img[y0:y0 + shadow_h, x0:x0 + shadow_w] *= factor
        img = np.clip(img, 0, 255).astype(np.uint8)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def light_intensity(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        factor = np.random.uniform(0.6, 1.8)
        img = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def color_jitter(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        img = image.astype(np.float32)
        brightness = np.random.uniform(0.7, 1.3)
        contrast = np.random.uniform(0.6, 1.4)
        img = img * brightness
        mean = img.mean(axis=(0, 1), keepdims=True)
        img = (img - mean) * contrast + mean
        img = np.clip(img, 0, 255).astype(np.uint8)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def scratch_and_stain(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)
        img = image.copy()
        h, w = img.shape[:2]
        x1 = np.random.randint(0, w)
        y1 = np.random.randint(0, h)
        x2 = np.random.randint(0, w)
        y2 = np.random.randint(0, h)
        color = tuple(int(v) for v in np.random.randint(0, 256, size=(3,)))
        cv2.line(img, (x1, y1), (x2, y2), color, thickness=2)
        cx = np.random.randint(0, w)
        cy = np.random.randint(0, h)
        radius = np.random.randint(max(2, min(h, w) // 40), max(3, min(h, w) // 10))
        cv2.circle(img, (cx, cy), radius, color, -1)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img
