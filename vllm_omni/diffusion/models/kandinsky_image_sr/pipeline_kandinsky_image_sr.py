# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Kandinsky ImageSR 2.0 for vLLM-Omni: one-step flow super-resolution over blended 1024-pixel tiles.

Each request carries one image. The input is cut into low-quality tiles of ``tile_size / upscale_factor`` pixels;
every tile is upsampled bicubically to ``tile_size``, encoded by the FLUX VAE, corrected with one transformer
step ``lq - t * v`` and decoded; the tiles are blended with boundary-aware Hann windows. The steps follow
``KandinskyImageSRPipeline.__call__`` and ``_infer_tiles`` of the reference package line by line, except the blend
normalization for tiles that overlap by only a few pixels (see ``KandinskyImageSRPipeline.upscale``).
"""

import json
import math
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from vllm.model_executor.models.utils import AutoWeightsLoader

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl import DistributedAutoencoderKL
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import SupportImageInput, SupportsComponentDiscovery
from vllm_omni.diffusion.models.kandinsky_image_sr.image_io import image_to_tensor, to_srgb
from vllm_omni.diffusion.models.kandinsky_image_sr.kandinsky_image_sr_transformer import (
    KandinskyImageSRTransformer3DModel,
)
from vllm_omni.diffusion.models.kandinsky_image_sr.request_params import (
    SUPPORTED_UPSCALE_FACTORS,
    KandinskyImageSRBundleConfig,
    KandinskyImageSRParams,
    baked_timestep_index,
    max_output_pixels,
    resolve_params,
)
from vllm_omni.diffusion.models.kandinsky_image_sr.tiling import boundary_aware_window, pad_to_min_tile, tile_positions
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

BUNDLE_PATTERNS = ("model_index.json", "transformer/*", "vae/*")
CONFIG_PATTERNS = ("model_index.json", "transformer/config.json")
DUMMY_IMAGE_SIZE = 512


def resolve_bundle_root(od_config: OmniDiffusionConfig, allow_patterns: Sequence[str]) -> str:
    """Return the local bundle folder: ``od_config.model`` itself, or the Hub snapshot with ``allow_patterns``."""
    if Path(od_config.model).is_dir():
        return od_config.model
    return download_weights_from_hf_specific(
        od_config.model, None, list(allow_patterns), revision=od_config.revision, require_all=True
    )


def _multi_modal_data(request: OmniDiffusionRequest) -> dict[str, Any] | None:
    prompt = request.prompt
    data = prompt.get("multi_modal_data") if isinstance(prompt, dict) else None
    return data if isinstance(data, dict) else None


def _request_image(request: OmniDiffusionRequest) -> Any:
    """Return the request's single image; a list must hold exactly one (the edits endpoint sends a list)."""
    data = _multi_modal_data(request)
    image = None if data is None else data.get("image")
    if isinstance(image, (list, tuple)):
        if len(image) != 1:
            raise OmniClientError(f"Kandinsky ImageSR upscales one image per request, got {len(image)}")
        image = image[0]
    return image


def normalize_request(
    request: OmniDiffusionRequest, config: KandinskyImageSRBundleConfig, max_pixels: int
) -> KandinskyImageSRParams:
    """Validate the request, store its sRGB image and resolved parameters in place, and return the parameters.

    PIL images get EXIF orientation and ICC-to-sRGB conversion; arrays and tensors become ``(1, 3, H, W)`` float
    tensors. The resolved ``upscale_factor``, ``one_step_t`` and ``overlap`` replace ``creativity`` in
    ``extra_args``, so calling this again on the same request gives the same result.

    A warmup request runs at x1 on a black square of at most 512x512 that fits ``max_pixels``, whatever image and
    size it carries (the engine sends 512x512): any x1 input up to one tile is padded to a full tile, the shape every
    request runs, so the warmup compiles the real shapes under any output limit.

    Raises:
        OmniClientError: for a missing, unsupported or invalid image and for any invalid parameter.
    """
    sampling = request.sampling_params
    if request.is_dummy_run():
        side = min(DUMMY_IMAGE_SIZE, math.isqrt(max_pixels))
        image = Image.new("RGB", (side, side))
        sampling.height = sampling.width = None
        sampling.extra_args = {**(sampling.extra_args or {}), "upscale_factor": 1}
    else:
        image = _request_image(request)
    if isinstance(image, Image.Image):
        image = to_srgb(image)
        height, width = image.height, image.width
    elif isinstance(image, (np.ndarray, torch.Tensor)):
        try:
            image = image_to_tensor(image)
        except (TypeError, ValueError) as error:
            raise OmniClientError(f"invalid input image: {error}") from error
        height, width = int(image.shape[-2]), int(image.shape[-1])
    else:
        raise OmniClientError(
            "Kandinsky ImageSR needs one image in multi_modal_data['image']: a PIL image, an RGB array or a tensor"
        )
    data = _multi_modal_data(request)
    if data is None:
        request.prompt = {**(request.prompt if isinstance(request.prompt, dict) else {}), "multi_modal_data": {}}
        data = request.prompt["multi_modal_data"]
    data["image"] = image
    params = resolve_params(sampling, (height, width), config, max_pixels)
    extra = {key: value for key, value in (sampling.extra_args or {}).items() if key != "creativity"}
    extra.update(upscale_factor=params.upscale_factor, one_step_t=params.one_step_t, overlap=params.overlap)
    sampling.extra_args = extra
    return params


def request_pixels(request: OmniDiffusionRequest) -> Tensor:
    """Return the normalized request image as a ``(1, 3, H, W)`` float32 CPU tensor in [0, 1]."""
    return image_to_tensor(_request_image(request))


def get_kandinsky_image_sr_pre_process_func(
    od_config: OmniDiffusionConfig,
) -> Callable[[OmniDiffusionRequest], OmniDiffusionRequest]:
    """Build the request validator; the bundle config and the output pixel limit are read once, here."""
    config = KandinskyImageSRBundleConfig.from_bundle(resolve_bundle_root(od_config, CONFIG_PATTERNS))
    max_pixels = max_output_pixels()

    def pre_process_func(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        normalize_request(request, config, max_pixels)
        return request

    return pre_process_func


def get_kandinsky_image_sr_post_process_func(od_config: OmniDiffusionConfig) -> Callable[..., Any]:
    """Build the output converter: uint8 ``(H, W, 3)`` becomes ``[PIL.Image]``; float stays ``pt`` or becomes ``np``."""

    def post_process_func(
        output: Tensor, *, sampling_params: OmniDiffusionSamplingParams | None = None
    ) -> list[Image.Image] | np.ndarray | Tensor:
        requested = (sampling_params.output_type if sampling_params is not None else None) or "pil"
        if output.dtype == torch.uint8:
            return [Image.fromarray(output.cpu().numpy())]
        if requested == "np":
            return output.permute(0, 2, 3, 1).cpu().numpy()
        return output

    return post_process_func


class KandinskyImageSRPipeline(
    nn.Module, DiffusionPipelineProfilerMixin, SupportsComponentDiscovery, SupportImageInput
):
    """Kandinsky ImageSR 2.0: x1/x2/x4 one-step super-resolution of one image per request."""

    supports_request_batch: ClassVar[bool] = False
    support_image_input: ClassVar[bool] = True
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = []
    _vae_modules: ClassVar[list[str]] = ["vae"]

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        super().__init__()
        self.od_config = od_config
        root = Path(resolve_bundle_root(od_config, BUNDLE_PATTERNS))
        self.config = KandinskyImageSRBundleConfig.from_bundle(root)
        transformer_config = json.loads((root / "transformer" / "config.json").read_text())
        self.transformer = KandinskyImageSRTransformer3DModel.from_config(
            transformer_config, scale_factor=self.config.scale_factor, quant_config=od_config.quantization_config
        )
        self.vae = DistributedAutoencoderKL.from_config(DistributedAutoencoderKL.load_config(str(root / "vae")))
        self.vae_scaling_factor = float(self.vae.config.scaling_factor)
        self._validate_bundle(len(self.vae.config.block_out_channels))
        self.max_pixels = max_output_pixels()
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(root),
                subfolder=component,
                revision=None,
                prefix=f"{component}.",
                fall_back_to_pt=False,
            )
            for component in ("transformer", "vae")
        ]
        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=od_config.enable_diffusion_pipeline_profiler,
            profiler_targets=["upscale", "vae.encode", "vae.decode", "diffuse"],
        )

    def _validate_bundle(self, vae_levels: int) -> None:
        config = self.config
        expected_tile = config.baked_latent_size * 2 ** (vae_levels - 1)
        if config.tile_size != expected_tile:
            raise ValueError(
                f"tile_size {config.tile_size} must equal baked_latent_size x VAE downsampling = {expected_tile}"
            )
        for factor in config.upscale_factors:
            if factor not in SUPPORTED_UPSCALE_FACTORS:
                raise ValueError(f"upscale factor x{factor} is not one of {SUPPORTED_UPSCALE_FACTORS}")
            if config.tile_size % factor:
                raise ValueError(f"tile_size {config.tile_size} is not divisible by x{factor}")
            default = config.one_step_t_by_factor.get(str(factor))
            if default is None:
                raise ValueError(f"no default timestep is configured for x{factor}")
            baked_timestep_index(default, config.baked_timesteps)

    @property
    def execution_device(self) -> torch.device:
        """Device of the transformer weights; the tiles and the blending buffers live there."""
        return self.transformer.visual_embeddings.in_layer.weight.device

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        """Load ``transformer.*`` and ``vae.*`` weights; every persistent transformer buffer must be present."""
        loaded = set(AutoWeightsLoader(self).load_weights(weights))
        parameters = {name for name, _ in self.named_parameters()}
        buffers = {name for name in self.state_dict() if name.startswith("transformer.") and name not in parameters}
        missing = sorted(buffers - loaded)
        if missing:
            raise ValueError(f"the Kandinsky ImageSR checkpoint lacks transformer tensors: {missing}")
        return loaded

    def _autocast(self, device: torch.device) -> AbstractContextManager[Any]:
        dtype = next(self.vae.parameters()).dtype
        if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
            return torch.autocast(device_type=device.type, dtype=dtype)
        return nullcontext()

    def _encode(self, pixels: Tensor) -> Tensor:
        vae_input = (pixels * 2.0 - 1.0).to(device=self.execution_device, dtype=next(self.vae.parameters()).dtype)
        latents = self.vae.encode(vae_input).latent_dist.mode()
        return latents.float() * self.vae_scaling_factor

    def _decode(self, latents: Tensor) -> Tensor:
        scaled = (latents / self.vae_scaling_factor).to(dtype=next(self.vae.parameters()).dtype)
        with self._autocast(latents.device):
            decoded = self.vae.decode(scaled).sample
        return (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5

    def diffuse(self, lq: Tensor, timestep_index: Tensor) -> Tensor:
        """Predict the velocity for VAE latents ``(B, C, h, w)`` in float32 at one baked timestep."""
        latents = lq.permute(0, 2, 3, 1).to(self.od_config.dtype)
        velocity = self.transformer(latents, timestep_index)
        return velocity.permute(0, 3, 1, 2).float()

    def upscale(self, pixels: Tensor, params: KandinskyImageSRParams) -> Tensor:
        """Super-resolve a ``(1, 3, H, W)`` image in [0, 1] to ``(1, 3, H*f, W*f)`` float32 on the device.

        The blend divides by the summed window weight wherever it is positive. The reference divides by that sum
        clamped at 1e-6, which darkens the corners where four tiles meet when they overlap by fewer than about 15
        output pixels. With larger overlaps, the default included, every summed weight is at least 1e-6 and both
        give the same result bit for bit.

        Tiles always overlap by at least one low-quality pixel. Below an overlap of about 1e-16, ``1 - overlap``
        rounds to 1 and the reference's stride equals the tile, which leaves a zero-weight seam between tiles.

        Each tile goes to the VAE through ``torch.cat``, as the reference builds its tile batch. An x1 tile is a view
        of the HWC-ordered image, ``clamp`` alone would keep it channels-last, and cuDNN picks the VAE convolution
        kernels by memory layout.
        """
        factor = params.upscale_factor
        tile = self.config.tile_size
        lq_tile = tile // factor
        stride = max(1, min(lq_tile - 1, int(lq_tile * (1.0 - params.overlap))))
        padded, height, width = pad_to_min_tile(pixels, lq_tile)
        tops = tile_positions(padded.shape[-2], lq_tile, stride)
        lefts = tile_positions(padded.shape[-1], lq_tile, stride)
        device = self.execution_device
        timestep_index = torch.tensor([params.timestep_index], device=device)
        out_height, out_width = padded.shape[-2] * factor, padded.shape[-1] * factor
        accumulator = torch.zeros(1, 3, out_height, out_width, device=device, dtype=torch.float32)
        weights = torch.zeros(1, 1, out_height, out_width, device=device, dtype=torch.float32)
        for row, top in enumerate(tops):
            for col, left in enumerate(lefts):
                lq_pixels = padded[:, :, top : top + lq_tile, left : left + lq_tile]
                if factor != 1:
                    lq_pixels = F.interpolate(lq_pixels, size=(tile, tile), mode="bicubic", align_corners=False)
                lq = self._encode(torch.cat([lq_pixels]).clamp(0.0, 1.0))
                prediction = self._decode(lq - params.one_step_t * self.diffuse(lq, timestep_index))
                window = boundary_aware_window(
                    tile,
                    tile,
                    top=row == 0,
                    bottom=row == len(tops) - 1,
                    left=col == 0,
                    right=col == len(lefts) - 1,
                    device=device,
                )[None, None]
                top_hr, left_hr = top * factor, left * factor
                accumulator[:, :, top_hr : top_hr + tile, left_hr : left_hr + tile] += prediction * window
                weights[:, :, top_hr : top_hr + tile, left_hr : left_hr + tile] += window
        blended = accumulator / weights.masked_fill(weights == 0, 1.0)
        return blended[:, :, : height * factor, : width * factor]

    def forward(self, batch: DiffusionRequestBatch) -> DiffusionOutput:
        """Upscale the single request; ``pil`` gives uint8 ``(H, W, 3)``, other types float32 ``(1, 3, H, W)``."""
        if len(batch.requests) != 1:
            raise ValueError(f"Kandinsky ImageSR runs one request per forward, got {len(batch.requests)}")
        request = batch.requests[0]
        params = normalize_request(request, self.config, self.max_pixels)
        image = self.upscale(request_pixels(request), params)
        if params.output_type == "pil":
            output = image[0].mul(255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).contiguous().cpu()
        else:
            output = image.cpu()
        stage_durations = self.stage_durations if self.enable_diffusion_pipeline_profiler else {}
        return DiffusionOutput(output=output, stage_durations=stage_durations)
