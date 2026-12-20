# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 kandinskylab
# SPDX-FileCopyrightText: Copyright (c) 2026 gen-ai-team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Input colour management and tensor conversion for Kandinsky ImageSR.

Ported from the reference ``kandinsky_image_sr.image_processor`` without file-path inputs: requests carry images,
never paths.
"""

# Adapted from https://github.com/kandinskylab/kandinsky-image-sr (src/kandinsky_image_sr/image_processor.py).
# The original portions carry the following MIT license:
# Copyright (c) 2026 kandinskylab
# Copyright (c) 2026 gen-ai-team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import io

import numpy as np
import torch
from PIL import Image, ImageCms, ImageOps

ICC_RENDERING_INTENT = ImageCms.Intent.RELATIVE_COLORIMETRIC
ICC_GRAY_MODES = ("L", "LA")


def _is_srgb(profile: ImageCms.ImageCmsProfile) -> bool:
    """Treat a profile as sRGB when its description says so."""
    return ImageCms.getProfileDescription(profile).strip().lower().startswith("srgb")


def _apply_icc(image: Image.Image, profile_bytes: bytes) -> Image.Image:
    """Convert an image with an embedded ICC profile to sRGB RGB with relative colorimetric intent."""
    source = ImageCms.getOpenProfile(io.BytesIO(profile_bytes))
    if _is_srgb(source):
        return image.convert("RGB")
    if image.mode in ICC_GRAY_MODES:
        image = image.convert("L")
    elif image.mode not in ("RGB", "CMYK"):
        image = image.convert("RGB")
    return ImageCms.profileToProfile(
        image,
        source,
        ImageCms.createProfile("sRGB"),
        renderingIntent=ICC_RENDERING_INTENT,
        outputMode="RGB",
    )


def to_srgb(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert embedded ICC colours to sRGB; return an RGB image without a profile."""
    image = ImageOps.exif_transpose(image)
    profile_bytes = image.info.get("icc_profile")
    if not profile_bytes:
        return image.convert("RGB")
    image.load()
    try:
        rgb = _apply_icc(image, profile_bytes)
    except ImageCms.PyCMSError:
        rgb = image.convert("RGB")
    rgb.info.pop("icc_profile", None)
    return rgb


def image_to_tensor(image: Image.Image | np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert a PIL image, an RGB array or an RGB tensor to a ``(1, 3, H, W)`` float32 CPU tensor in [0, 1].

    PIL images go through :func:`to_srgb`. Arrays may be HWC or CHW. A flipped axis of length one can have a
    negative stride even in a C-contiguous array. PyTorch rejects negative strides, so only C-contiguous arrays
    with nonnegative strides go directly to ``torch.from_numpy``. uint8 values are divided by 255.

    Raises:
        TypeError: for any other input, including file paths.
        ValueError: for a shape other than one RGB image, or NaN/infinity in the values.
    """
    if isinstance(image, Image.Image):
        array = np.asarray(to_srgb(image), dtype=np.float32) / 255.0
        return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)
    if isinstance(image, np.ndarray):
        if not image.flags.c_contiguous or any(stride < 0 for stride in image.strides):
            image = image.copy(order="C")
        tensor = torch.from_numpy(image)
        if tensor.ndim == 3 and tensor.shape[-1] == 3:
            tensor = tensor.permute(2, 0, 1)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
    elif isinstance(image, torch.Tensor):
        tensor = image.detach()
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
    else:
        raise TypeError(f"unsupported image type: {type(image).__name__}")

    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
        raise ValueError(f"expected one RGB image shaped (3,H,W) or (1,3,H,W), got {tuple(tensor.shape)}")
    tensor = tensor.float().div(255.0) if tensor.dtype == torch.uint8 else tensor.float()
    if not torch.isfinite(tensor).all():
        raise ValueError("image contains NaN or infinity")
    return tensor.clamp(0.0, 1.0).cpu()
