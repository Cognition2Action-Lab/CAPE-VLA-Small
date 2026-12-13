# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch  # noqa: F401 # isort: skip
import torchvision  # noqa: F401 # isort: skip
import av
import cv2
import decord  # noqa: F401
import hashlib
import numpy as np
from cape_vla.utils.img_noise import (
    apply_image_perturbation,
    apply_robustvla_environment_noise_with_severity,
    apply_robustvla_image_noise_with_severity,
)

NOISE_INPUT_SIZE = (224, 224)


def _resize_frame_for_noise(image: np.ndarray, target_size: tuple[int, int] = NOISE_INPUT_SIZE) -> np.ndarray:
    target_h, target_w = int(target_size[0]), int(target_size[1])
    is_chw = image.ndim == 3 and image.shape[0] <= 4 and image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]
    if is_chw:
        if image.shape[1] == target_h and image.shape[2] == target_w:
            return image
        resized = cv2.resize(image.transpose(1, 2, 0), (target_w, target_h), interpolation=cv2.INTER_AREA)
        return resized.transpose(2, 0, 1)
    if image.shape[0] == target_h and image.shape[1] == target_w:
        return image
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _frame_noise_seed(video_path: str, current_ts: float, tag: str) -> int:
    payload = f"{video_path}|{tag}|{current_ts:.6f}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def _apply_frame_noise(
    frames: np.ndarray,
    timestamps: np.ndarray | list[float],
    video_path: str,
    enable_image_noise: bool,
    image_noise_type: str | None,
    image_noise_severity: str,
    enable_environment_noise: bool,
    environment_noise_type: str | None,
    environment_noise_severity: str,
) -> np.ndarray:
    if not (enable_image_noise or enable_environment_noise):
        return frames

    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = frames[None]

    noisy_frames = []
    for frame_idx, (frame, ts) in enumerate(zip(frames, timestamps)):
        img = frame
        current_ts = float(ts)

        if enable_image_noise and image_noise_type is not None:
            frame_seed = _frame_noise_seed(video_path, current_ts, f"image:{image_noise_type}:{frame_idx}")
            if image_noise_type in {
                "gaussian",
                "salt_pepper",
                "blur",
                "image_shift",
                "image_rotation",
                "enhanced_color_jitter",
            }:
                img = apply_robustvla_image_noise_with_severity(
                    image=img,
                    noise_type=image_noise_type,
                    severity=image_noise_severity,
                    seed=frame_seed,
                )
            else:
                parts = image_noise_type.split("_")
                OR_type_category = parts[0]
                OR_type_ptype = parts[1]
                OR_type_variant = parts[2]
                img = apply_image_perturbation(
                    image=img,
                    category=OR_type_category,
                    ptype=OR_type_ptype,
                    variant=OR_type_variant,
                    seed=frame_seed,
                )

        if enable_environment_noise and environment_noise_type is not None:
            frame_seed = _frame_noise_seed(video_path, current_ts, f"environment:{environment_noise_type}:{frame_idx}")
            img = apply_robustvla_environment_noise_with_severity(
                image=img,
                noise_type=environment_noise_type,
                severity=environment_noise_severity,
                seed=frame_seed,
            )

        noisy_frames.append(img)

    return np.asarray(noisy_frames)


def get_frames_by_indices(
    video_path: str,
    indices: list[int] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    if video_backend == "decord":
        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        frames = vr.get_batch(indices)
        return frames.asnumpy()
    elif video_backend == "opencv":
        frames = []
        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Unable to read frame at index {idx}")
            frames.append(frame)
        cap.release()
        frames = np.array(frames)
        return frames
    else:
        raise NotImplementedError


def get_frames_by_timestamps(
    video_path: str,
    timestamps: list[float] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
    enable_image_noise: bool = False,
    image_noise_type: str = None,
    image_noise_severity: str = "medium",
    enable_environment_noise: bool = False,
    environment_noise_type: str = None,
    environment_noise_severity: str = "medium",
) -> np.ndarray:
    """Get frames from a video at specified timestamps.
    Args:
        video_path (str): Path to the video file.
        timestamps (list[int] | np.ndarray): Timestamps to retrieve frames for, in seconds.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
    Returns:
        np.ndarray: Frames at the specified timestamps.
    """
    if video_backend == "decord":
        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        num_frames = len(vr)

        frame_ts: np.ndarray = vr.get_frame_timestamp(range(num_frames))


        indices = np.abs(frame_ts[:, :1] - timestamps).argmin(axis=0)
        frames = vr.get_batch(indices)
        frames = frames.asnumpy()
        return _apply_frame_noise(
            frames,
            timestamps=timestamps,
            video_path=video_path,
            enable_image_noise=enable_image_noise,
            image_noise_type=image_noise_type,
            image_noise_severity=image_noise_severity,
            enable_environment_noise=enable_environment_noise,
            environment_noise_type=environment_noise_type,
            environment_noise_severity=environment_noise_severity,
        )
    elif video_backend == "opencv":

        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_ts = np.arange(num_frames) / fps
        frame_ts = frame_ts[:, np.newaxis]

        indices = np.abs(frame_ts - timestamps).argmin(axis=0)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Unable to read frame at index {idx}")
            frames.append(frame)
        cap.release()
        frames = np.array(frames)
        return _apply_frame_noise(
            frames,
            timestamps=timestamps,
            video_path=video_path,
            enable_image_noise=enable_image_noise,
            image_noise_type=image_noise_type,
            image_noise_severity=image_noise_severity,
            enable_environment_noise=enable_environment_noise,
            environment_noise_type=environment_noise_type,
            environment_noise_severity=environment_noise_severity,
        )
    elif video_backend == "torchvision_av":

        torchvision.set_video_backend("pyav")

        reader = torchvision.io.VideoReader(video_path, "video")


        first_ts = timestamps[0]
        last_ts = timestamps[-1]


        # for details on what `seek` is doing see: https://pyav.basswood-io.com/docs/stable/api/container.html?highlight=inputcontainer#av.container.InputContainer.seek
        reader.seek(first_ts, keyframes_only=True)

        loaded_frames = []
        loaded_ts = []
        for frame in reader:
            current_ts = frame["pts"]
            img = np.array(frame["data"])
            if enable_image_noise or enable_environment_noise:
                img = _resize_frame_for_noise(img)
            loaded_frames.append(img)
            loaded_ts.append(current_ts)
            if current_ts >= last_ts:
                break
            if len(loaded_frames) >= len(timestamps):
                break
        reader.container.close()
        reader = None
        frames = np.array(loaded_frames)
        frames = frames.transpose(0, 2, 3, 1)
        return _apply_frame_noise(
            frames,
            timestamps=loaded_ts,
            video_path=video_path,
            enable_image_noise=enable_image_noise,
            image_noise_type=image_noise_type,
            image_noise_severity=image_noise_severity,
            enable_environment_noise=enable_environment_noise,
            environment_noise_type=environment_noise_type,
            environment_noise_severity=environment_noise_severity,
        )
    else:
        raise NotImplementedError


def get_all_frames(
    video_path: str,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
    resize_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Get all frames from a video.
    Args:
        video_path (str): Path to the video file.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
        video_backend_kwargs (dict, optional): Keyword arguments for the video backend.
        resize_size (tuple[int, int], optional): Resize size for the frames. Defaults to None.
    """
    if video_backend == "decord":
        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        frames = vr.get_batch(range(len(vr))).asnumpy()
    elif video_backend == "pyav":
        container = av.open(video_path)
        frames = []
        for frame in container.decode(video=0):
            frame = frame.to_ndarray(format="rgb24")
            frames.append(frame)
        frames = np.array(frames)
    elif video_backend == "torchvision_av":

        torchvision.set_video_backend("pyav")
        reader = torchvision.io.VideoReader(video_path, "video")
        frames = []
        for frame in reader:
            frames.append(frame["data"])
        frames = np.array(frames)
        frames = frames.transpose(0, 2, 3, 1)
    else:
        raise NotImplementedError(f"Video backend {video_backend} not implemented")

    if resize_size is not None:
        frames = [cv2.resize(frame, resize_size) for frame in frames]
        frames = np.array(frames)
    return frames
