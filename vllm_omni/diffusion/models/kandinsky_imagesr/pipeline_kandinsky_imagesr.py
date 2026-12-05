# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Iterable

import torch
from PIL import Image
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.model_extras.kandinsky_imagesr import DEFAULT_UPSCALE_FACTOR, validate_imagesr_options


class KandinskyImageSRPipeline(nn.Module):
    """Run the official Kandinsky ImageSR 2.0 pipeline on one image at a time."""

    support_image_input = True

    def __init__(self, *, od_config: OmniDiffusionConfig):
        super().__init__()
        if od_config.dtype != torch.bfloat16 or od_config.quantization_config is not None:
            raise ValueError("Kandinsky ImageSR 2.0 requires an unquantized BF16 checkpoint")
        if od_config.parallel_config.world_size != 1:
            raise ValueError("Kandinsky ImageSR 2.0 requires a single device per pipeline")

        try:
            from kandinsky_image_sr import KandinskyImageSRPipeline as OfficialImageSRPipeline
        except ModuleNotFoundError as exc:
            if exc.name != "kandinsky_image_sr":
                raise
            raise ImportError("Install the optional kandinsky-image-sr package to run Kandinsky ImageSR 2.0") from exc

        device = torch.get_default_device()
        with torch.device("cpu"):
            self.pipeline = OfficialImageSRPipeline.from_pretrained(
                od_config.model, dtype=od_config.dtype, revision=od_config.revision
            )
        self.transformer = self.pipeline.transformer
        self.vae = self.pipeline.vae
        self.to(device)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        if next(iter(weights), None) is not None:
            raise ValueError("Kandinsky ImageSR 2.0 loads its weights through the official pipeline")

    def forward(self, req: DiffusionRequestBatch) -> DiffusionOutput:
        if len(req.prompts) != 1 or req.sampling_params.num_outputs_per_prompt != 1:
            raise OmniClientError("Kandinsky ImageSR 2.0 supports one input and output image per request")
        prompt = req.prompts[0]
        media = (prompt.get("multi_modal_data") or {}) if isinstance(prompt, dict) else {}
        image = media.get("image")
        if isinstance(image, list) and len(image) == 1:
            image = image[0]
        if len(media) != 1 or not isinstance(image, Image.Image):
            raise OmniClientError("Kandinsky ImageSR 2.0 requires exactly one PIL input image")

        extra_args = req.sampling_params.extra_args
        upscale_factor = extra_args.get("upscale_factor", DEFAULT_UPSCALE_FACTOR)
        creativity = extra_args.get("creativity")
        num_inference_steps = None if req.is_dummy_run() else req.sampling_params.num_inference_steps
        try:
            validate_imagesr_options(upscale_factor, creativity, num_inference_steps=num_inference_steps)
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc
        result = self.pipeline(image=image, upscale_factor=upscale_factor, creativity=creativity, output_type="pil")
        return DiffusionOutput(output=result.images)
