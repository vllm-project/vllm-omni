# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ImageSR request options and input image normalization."""

from io import BytesIO

from PIL import ExifTags, Image, ImageOps

MODEL_CLASS_NAME = "KandinskyImageSRPipeline"
DEFAULT_UPSCALE_FACTOR = 4


def validate_imagesr_options(upscale_factor: int, creativity: int | None, *, num_inference_steps: int | None) -> None:
    if type(upscale_factor) is not int or upscale_factor not in (1, 2, 4):
        raise ValueError("upscale_factor must be one of 1, 2, or 4")
    if creativity is not None and (type(creativity) is not int or not 0 <= creativity <= 8):
        raise ValueError("creativity must be an integer between 0 and 8")
    if num_inference_steps is not None and (type(num_inference_steps) is not int or num_inference_steps != 1):
        raise ValueError("Kandinsky ImageSR 2.0 requires num_inference_steps=1 when specified")


def normalize_imagesr_input(image: Image.Image) -> Image.Image:
    """Apply orientation and sRGB conversion before transport drops image metadata."""
    if image.getexif().get(ExifTags.Base.Orientation) in (2, 3, 4, 5, 6, 7, 8):
        image = ImageOps.exif_transpose(image)
    profile_bytes = image.info.get("icc_profile")
    if not profile_bytes:
        return image if image.mode == "RGB" else image.convert("RGB")

    from PIL import ImageCms

    rgb = image.convert("RGB")
    try:
        profile = ImageCms.getOpenProfile(BytesIO(profile_bytes))
        if not ImageCms.getProfileDescription(profile).strip().lower().startswith("srgb"):
            if image.mode == "LA":
                image = image.convert("L")
            elif image.mode not in ("L", "RGB", "CMYK"):
                image = rgb
            rgb = ImageCms.profileToProfile(
                image,
                profile,
                ImageCms.createProfile("sRGB"),
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                outputMode="RGB",
            )
    except ImageCms.PyCMSError:
        pass
    rgb.info.pop("icc_profile", None)
    return rgb
