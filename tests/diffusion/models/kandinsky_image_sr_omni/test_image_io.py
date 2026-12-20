# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Input colour management and tensor conversion of the Kandinsky ImageSR port."""

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageCms

from vllm_omni.diffusion.models.kandinsky_image_sr.image_io import image_to_tensor, to_srgb

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _pixels(width: int = 7, height: int = 5) -> np.ndarray:
    """Deterministic uint8 RGB pixels with varied values in every channel."""
    return (np.arange(width * height * 3, dtype=np.int64).reshape(height, width, 3) * 37 % 256).astype(np.uint8)


def _srgb_icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _relabelled_srgb_icc() -> bytes:
    """An sRGB profile whose description no longer starts with "sRGB", so the ICC transform path runs."""
    data = _srgb_icc()
    for old, new in ((b"\x00s\x00R\x00G\x00B", b"\x00x\x00R\x00G\x00B"), (b"sRGB", b"xRGB")):
        data = data.replace(old, new)
    description = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(data)))
    assert not description.strip().lower().startswith("srgb"), description
    return data


def rgb():
    return Image.fromarray(_pixels())


def rgba():
    image = rgb().convert("RGBA")
    image.putalpha(Image.fromarray(_pixels()[..., 0]))
    return image


def palette():
    return rgb().convert("P", palette=Image.Palette.ADAPTIVE, colors=16)


def gray():
    return rgb().convert("L")


def gray_alpha():
    return rgb().convert("LA")


def cmyk():
    return rgb().convert("CMYK")


def i16():
    return Image.fromarray(np.arange(35, dtype=np.uint16).reshape(5, 7) * 1500)


def gray_with_srgb_icc():
    image = gray()
    image.info["icc_profile"] = _srgb_icc()
    return image


def rgb_with_xyz_icc():
    image = rgb()
    image.info["icc_profile"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("XYZ")).tobytes()
    return image


def rgb_with_relabelled_srgb_icc():
    image = rgb()
    image.info["icc_profile"] = _relabelled_srgb_icc()
    return image


def gray_with_relabelled_srgb_icc():
    image = gray()
    image.info["icc_profile"] = _relabelled_srgb_icc()
    return image


def rgb_with_broken_icc():
    image = rgb()
    image.info["icc_profile"] = b"not an icc profile"
    return image


def jpeg_exif_orientation_6():
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    Image.fromarray(_pixels(4, 2)).save(buffer, format="JPEG", exif=exif.tobytes(), quality=95)
    buffer.seek(0)
    return Image.open(buffer)


@pytest.mark.parametrize(
    "make",
    [
        rgb,
        rgba,
        palette,
        gray,
        gray_alpha,
        cmyk,
        i16,
        gray_with_srgb_icc,
        rgb_with_xyz_icc,
        rgb_with_relabelled_srgb_icc,
        gray_with_relabelled_srgb_icc,
        rgb_with_broken_icc,
        jpeg_exif_orientation_6,
    ],
)
def test_image_to_tensor_matches_reference(make):
    ref = pytest.importorskip("kandinsky_image_sr.image_processor")
    ours = image_to_tensor(make())
    assert ours.dtype == torch.float32 and ours.shape[:2] == (1, 3)
    assert torch.equal(ours, ref.image_to_tensor(make()))


def test_exif_orientation_is_applied():
    assert image_to_tensor(jpeg_exif_orientation_6()).shape == (1, 3, 4, 2)


def test_to_srgb_drops_profile_and_returns_rgb():
    converted = to_srgb(rgb_with_relabelled_srgb_icc())
    assert converted.mode == "RGB"
    assert "icc_profile" not in converted.info


def test_rgb_pixels_are_scaled_exactly():
    expected = torch.from_numpy(_pixels()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    result = image_to_tensor(rgb())
    assert torch.equal(result, expected)
    assert result.stride() == expected.stride()


@pytest.mark.parametrize("source", ["a.png", Path("a.png"), b"bytes", 3])
def test_rejects_paths_and_other_types(source):
    with pytest.raises(TypeError):
        image_to_tensor(source)


def test_rejects_nan_and_inf():
    with pytest.raises(ValueError, match="NaN"):
        image_to_tensor(torch.full((3, 4, 4), float("nan")))
    with pytest.raises(ValueError, match="NaN"):
        image_to_tensor(np.full((4, 4, 3), np.inf, dtype=np.float32))


@pytest.mark.parametrize("shape", [(5, 7), (2, 3, 5, 7), (4, 5, 7), (1, 1, 5, 7)])
def test_rejects_wrong_shapes(shape):
    with pytest.raises(ValueError, match="RGB"):
        image_to_tensor(torch.zeros(shape))


def test_accepts_hwc_uint8_and_chw_float():
    pixels = _pixels()
    from_uint8 = image_to_tensor(pixels)
    assert from_uint8.shape == (1, 3, 5, 7)
    assert torch.equal(from_uint8, torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float() / 255.0)
    chw = torch.linspace(-0.5, 1.5, 3 * 5 * 7).reshape(3, 5, 7)
    from_float = image_to_tensor(chw)
    assert from_float.shape == (1, 3, 5, 7)
    assert torch.equal(from_float, chw.clamp(0.0, 1.0).unsqueeze(0))


@pytest.mark.parametrize(
    "view",
    [
        pytest.param(lambda pixels: pixels[:, ::-1], id="flipped_horizontally"),
        pytest.param(lambda pixels: pixels[::-1], id="flipped_vertically"),
        pytest.param(lambda pixels: pixels[..., ::-1], id="bgr_to_rgb"),
        pytest.param(lambda pixels: pixels[:1][::-1], id="single_row"),
        pytest.param(lambda pixels: pixels[:, :1].copy()[:, ::-1], id="single_column"),
    ],
)
def test_negative_stride_array_matches_its_copy(view):
    """A flipped view, such as OpenCV's ``bgr[..., ::-1]``, gives exactly what a copy of its pixels gives."""
    array = view(_pixels())
    assert min(array.strides) < 0
    expected = image_to_tensor(array.copy())
    result = image_to_tensor(array)
    assert torch.equal(result, expected)
    assert result.stride() == expected.stride()
