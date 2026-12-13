import cv2
import hashlib
import numpy as np
from contextlib import contextmanager


def apply_image_perturbation(
    image,
    category,
    ptype,
    variant,
    seed=42,
    past_image_list=None
):
    """
    Apply visual perturbation to the input image.
    
    Args:
        image (np.ndarray): Input image (uint8)
        category (str): 'degradation' or 'occlusion'
        ptype (str): Type inside category: e.g. 'blur', 'noise', 'full', 'partial'
        variant (str): Variant: e.g. 'gaussian', 'motion', 's&p', 'mask'
        seed (int): Random seed for reproducibility
        frame_idx (int): Current frame index
        interval (int): Apply perturbation every `interval` frames
    
    Returns:
        perturbed_image (np.ndarray): Output image after perturbation
    """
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
            }
        }
    }

    try:
        func = mapping[category][ptype][variant]
    except KeyError:
        raise ValueError(f"Invalid combination: {category} / {ptype} / {variant}")
    
    if variant == "cross":
        img = func(image.copy(), seed, past_image_list)
    else:
        img = func(image.copy(), seed)
    
    return img


def apply_robustvla_image_noise(image, noise_type: str, seed=42, past_image_list=None):
    if noise_type not in {
        "gaussian",
        "salt_pepper",
        "blur",
        "motion_blur",
        "image_shift",
        "image_rotation",
        "enhanced_color_jitter",
        "partial_exposure",
    }:
        raise ValueError(f"Unsupported RobustVLA-style image noise type: {noise_type}")
    return apply_robustvla_image_noise_with_severity(
        image=image,
        noise_type=noise_type,
        severity="medium",
        seed=seed,
        past_image_list=past_image_list,
    )


def apply_robustvla_environment_noise(image, noise_type: str, seed=42, past_image_list=None):
    return apply_robustvla_environment_noise_with_severity(
        image=image,
        noise_type=noise_type,
        severity="medium",
        seed=seed,
        past_image_list=past_image_list,
    )


def apply_robustvla_image_noise_with_severity(image, noise_type: str, severity: str = "medium", seed=42, past_image_list=None):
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
    motion_blur_cfg = {
        "low": {"kernel_size": 7},
        "medium": {"kernel_size": 13},
        "high": {"kernel_size": 25},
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
    partial_exposure_cfg = {
        "low": {
            "exposure_choices": (0.70, 0.85, 1.00),
            "radius_choices": (1 / 6, 1 / 4, 1 / 3),
        },
        "medium": {
            "exposure_choices": (0.95, 1.10, 1.25),
            "radius_choices": (1 / 4, 1 / 3, 1 / 2),
        },
        "high": {
            "exposure_choices": (1.05, 1.15, 1.25),
            "radius_choices": (1 / 4, 1 / 3, 1 / 2),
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
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        elif noise_type == "image_rotation":
            h, w = img.shape[:2]
            angle = np.random.uniform(-cfg["rotation_angle"], cfg["rotation_angle"])
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        elif noise_type == "motion_blur":
            ksize = int(motion_blur_cfg[severity]["kernel_size"])
            angle = np.random.uniform(0.0, 180.0)
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            kernel[ksize // 2, :] = 1.0
            M = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle, 1.0)
            kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
            kernel /= max(kernel.sum(), 1e-6)
            img = cv2.filter2D(img, -1, kernel)
        elif noise_type == "enhanced_color_jitter":
            color_cfg = color_jitter_cfg[severity]
            img = img.astype(np.float32)
            brightness = np.random.uniform(*color_cfg["jitter_brightness"])
            contrast = np.random.uniform(*color_cfg["jitter_contrast"])
            img = img * brightness
            mean = img.mean(axis=(0, 1), keepdims=True)
            img = (img - mean) * contrast + mean
            img = np.clip(img, 0, 255).astype(np.uint8)
        elif noise_type == "partial_exposure":
            exposure_cfg = partial_exposure_cfg[severity]
            h, w = img.shape[:2]
            min_dim = min(h, w)
            intensity = float(np.random.choice(exposure_cfg["exposure_choices"]))
            radius = max(2, int(min_dim * float(np.random.choice(exposure_cfg["radius_choices"]))))
            center_x = int(0.5 * w)
            center_y = int(0.5 * h)
            y_grid, x_grid = np.ogrid[:h, :w]
            dist_from_center = np.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)
            mask = np.exp(-(dist_from_center**2) / (2 * (radius**2))).astype(np.float32)
            mask = np.clip(mask * intensity, 0.0, 1.25).astype(np.float32)
            if img.ndim == 3 and img.shape[2] == 3:
                mask = np.expand_dims(mask, axis=2)
            img = img.astype(np.float32)
            img = img + 0.90 * mask * (255.0 - img)
            img = np.clip(img, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported RobustVLA-style image noise type: {noise_type}")

        if is_chw:
            img = img.transpose(2, 0, 1)
        return img


def apply_robustvla_environment_noise_with_severity(
    image,
    noise_type: str,
    severity: str = "medium",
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
            "light_range": (0.05, 3.50),
            "direction_strength": (1.10, 1.50),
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
            mask = np.clip(mask, 0.1, 1.4)[..., None]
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


def string_to_seed(s: str, max_seed: int = 2**32 - 1) -> int:
    hash_bytes = hashlib.sha256(s.encode('utf-8')).digest()
    seed = int.from_bytes(hash_bytes[:8], 'big')
    return seed % max_seed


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
        sigmaX = np.random.choice([1.0, 5.0 / 3.0, 7.0 / 3.0])
        sigmaY = sigmaX
        img = cv2.GaussianBlur(image, kernel, sigmaX=sigmaX, sigmaY=sigmaY)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img


def motion_blur(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)


        direction = np.random.choice(["horizontal", "vertical", "diagonal"])
        k = int(np.random.choice([15, 25, 35]))
        kernel = np.zeros((k, k), dtype=np.float32)
        if direction == 'horizontal':
            kernel[int((k - 1) / 2), :] = 1.0
        elif direction == 'vertical':
            kernel[:, int((k - 1) / 2)] = 1.0
        elif direction == 'diagonal':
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
        if image.ndim == 2:
            img[salt_coords] = 255
        else:
            img[salt_coords[0], salt_coords[1], :] = 255


        pepper_coords = (np.random.randint(0, h, num_pepper), np.random.randint(0, w, num_pepper))
        if image.ndim == 2:
            img[pepper_coords] = 0
        else:
            img[pepper_coords[0], pepper_coords[1], :] = 0
        
        if is_chw:
            img = img.transpose(2, 0, 1)

    return img


def full_black(image, seed):
    img = np.zeros_like(image)
    return img


def cross_image(image, seed, past_image_list=None):
    with temp_numpy_seed(seed):
        assert past_image_list is not None
        image_list = past_image_list
        img = image_list[-1]
    return img


def partial_exposure(image, seed):
    with temp_numpy_seed(seed):
        is_chw = image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
        if is_chw:
            image = image.transpose(1, 2, 0)

        h, w = image.shape[:2]
        min_dim = min(h, w)


        intensity = np.random.choice([0.6, 0.7, 0.85])
        radius = int(min_dim * np.random.choice([1 / 6, 1 / 3, 1 / 2]))

        h, w = image.shape[:2]
        center_x = int(0.5*w)
        center_y = int(0.5*h)

        Y, X = np.ogrid[:h, :w]                
        dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
        mask = np.exp(-(dist_from_center**2) / (2 * (radius**2)))
        mask = (mask * intensity).astype(np.float32)
        if image.ndim == 3 and image.shape[2] == 3:
            mask = np.expand_dims(mask, axis=2)

        image = image.astype(np.float32)
        img = image + mask * (255 - image)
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
        r = int(min_dim * np.random.choice([1 / 6, 1 / 3, 1 / 2]))

        img = image.copy()
        cv2.circle(img, (x,  h//2), r, (0, 0, 0), -1)
        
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
        x = np.random.randint(0, max(1, w - occ_w + 1))
        y = np.random.randint(0, max(1, h - occ_h + 1))
        color = np.random.randint(0, 256, size=(3,), dtype=np.uint8)
        img[y:y + occ_h, x:x + occ_w] = color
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
        x = np.random.randint(w // 4, max(w // 4 + 1, 3 * w // 4 - occ_w + 1))
        y = np.random.randint(h // 4, max(h // 4 + 1, 3 * h // 4 - occ_h + 1))
        color = np.random.randint(0, 256, size=(3,), dtype=np.uint8)
        img[y:y + occ_h, x:x + occ_w] = color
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
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        img = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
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
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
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
        x = np.random.randint(0, max(1, w // 2))
        y = np.random.randint(0, max(1, h // 2))
        shadow_w = np.random.randint(max(1, w // 4), max(2, w // 2 + 1))
        shadow_h = np.random.randint(max(1, h // 4), max(2, h // 2 + 1))
        factor = np.random.uniform(0.25, 0.75)
        img[y:y + shadow_h, x:x + shadow_w] *= factor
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
        r = np.random.randint(max(2, min(h, w) // 40), max(3, min(h, w) // 10))
        cv2.circle(img, (cx, cy), r, color, -1)
        if is_chw:
            img = img.transpose(2, 0, 1)
    return img
