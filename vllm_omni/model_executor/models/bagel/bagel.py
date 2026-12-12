# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from math import isqrt
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import BatchFeature
from transformers.image_transforms import to_pil_image
from vllm.config import VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.exceptions import VLLMValidationError
from vllm.inputs import ModalityData, MultiModalDataDict
from vllm.model_executor.layers.layernorm import RMSNorm as VllmRMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.bagel import BagelForConditionalGeneration
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer, Qwen3MLP
from vllm.model_executor.models.utils import AutoWeightsLoader, PPMissingLayer, WeightsMapper
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    ImageEmbeddingItems,
    ImageProcessorItems,
    ModalityDataItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdateDetails,
)
from vllm.transformers_utils.processors.bagel import BagelProcessor

from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.bagel.autoencoder import (
    AutoEncoderParams,
    DiagonalGaussian,
    Encoder,
)
from vllm_omni.diffusion.models.bagel.bagel_transformer import (
    PositionEmbedding,
    TimestepEmbedder,
)
from vllm_omni.diffusion.models.bagel.image_transforms import (
    VAE_MAX_SIZE,
    VIT_MAX_SIZE,
    resize_for_vae,
    resize_for_vit,
    to_tensor,
    vae_size,
    vit_size,
)
from vllm_omni.diffusion.models.bagel.pipeline_bagel import default_ae_params
from vllm_omni.model_executor.mm_request_rng import MM_RNG_ITEM_KEY, RandomDrawSpec, RequestRNGProvider

# Request seed for the posterior sample of each img2img source image. Set by
# the serving layer in mm_processor_kwargs, carried per image to the encoder.
VAE_GENERATOR_SEED = "vae_generator_seed"
# (height, width) of each seeded img2img VAE input. Kept on CPU with the seed
# so the worker can plan the draw even when the pixels were already released.
VAE_PIXEL_HW = "vae_pixel_hw_img2img"


class OmniBagelProcessor(BagelProcessor):
    # transformers>=5.0 ProcessorMixin.get_attributes() only scans the leaf
    # class's __dict__ for ``<attribute>_class`` hints; redeclare them here
    # so from_pretrained() correctly sets ``self.image_processor`` and
    # ``self.tokenizer`` on the OmniBagelProcessor instance.
    image_processor_class = "SiglipImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __call__(self, text=None, images=None, **kwargs):
        is_img2img = kwargs.pop("is_img2img", False)
        vae_max_size = kwargs.pop("vae_max_size", VAE_MAX_SIZE)
        vae_stride = kwargs.pop("vae_stride", 16)
        vit_max_size = kwargs.pop("vit_max_size", VIT_MAX_SIZE)
        vit_stride = kwargs.pop("vit_stride", 14)
        if images is None:
            return super().__call__(text, images, **kwargs)

        from vllm.transformers_utils.processors.bagel import BagelProcessorKwargs

        output_kwargs = self._merge_kwargs(
            BagelProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        outputs = dict(self.tokenizer(text, **output_kwargs["text_kwargs"])) if text is not None else {}
        if not isinstance(images, (list, tuple)):
            images = [images]
        vae_images = [
            resize_for_vae(
                to_pil_image(image),
                max_size=vae_max_size,
                stride=vae_stride,
            )
            for image in images
        ]
        vit_pixel_values = [
            to_tensor(resize_for_vit(image, max_size=vit_max_size, stride=vit_stride)) for image in vae_images
        ]
        if is_img2img:
            outputs["pixel_values"] = [to_tensor(image) for image in vae_images]
            outputs["vit_pixel_values"] = vit_pixel_values
        else:
            outputs["pixel_values"] = vit_pixel_values
        return BatchFeature(outputs)


class OmniBagelProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": 1, "img2img": 1}

    def get_hf_processor(self, **kwargs: object):
        # These vary per request and are consumed by __call__; including them
        # in the constructor cache key reloads the same processor for each size.
        for key in ("target_h", "target_w", "modalities", VAE_GENERATOR_SEED):
            kwargs.pop(key, None)
        return self.ctx.get_hf_processor(OmniBagelProcessor, **kwargs)

    def get_image_geometry(self) -> dict[str, int]:
        config = self.get_hf_config()
        vae_stride = int(config.vae_config.get("downsample", 8)) * int(getattr(config, "latent_patch_size", 2))
        vit_stride = int(config.vit_config.patch_size)
        return {
            "vae_max_size": int(getattr(config, "max_latent_size", 32)) * vae_stride,
            "vae_stride": vae_stride,
            "vit_max_size": int(config.vit_max_num_patch_per_side) * vit_stride,
            "vit_stride": vit_stride,
        }

    def get_image_block_sizes(self, width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
        geometry = self.get_image_geometry()
        vae = vae_size(width, height, max_size=geometry["vae_max_size"], stride=geometry["vae_stride"])
        vit = vit_size(*vae, max_size=geometry["vit_max_size"], stride=geometry["vit_stride"])
        return vae, vit

    def get_hf_config(self):
        config = super().get_hf_config()
        if not getattr(self, "_latent_size_patched", False):
            self._latent_size_patched = True
            self._patch_max_latent_size(config)
        return config

    def _patch_max_latent_size(self, config):
        """Infer correct max_latent_size from the model's latent_pos_embed
        weight, since the HF config value may be stale (e.g. 32 vs 64)."""
        import json
        from pathlib import Path

        model_name = self.ctx.model_config.model
        try:
            p = Path(model_name)
            if p.is_dir():
                index_path = p / "model.safetensors.index.json"
            else:
                from vllm_omni.transformers_utils.repo_utils import hf_api

                index_path = Path(hf_api().hf_hub_download(model_name, "model.safetensors.index.json"))

            if not index_path.exists():
                return

            with open(index_path) as f:
                index = json.load(f)

            shard = index.get("weight_map", {}).get("latent_pos_embed.pos_embed")
            if not shard:
                return

            from safetensors import safe_open

            with safe_open(str(index_path.parent / shard), framework="pt") as f:
                if "latent_pos_embed.pos_embed" in f.keys():
                    npos = f.get_slice("latent_pos_embed.pos_embed").get_shape()[0]
                    side = isqrt(npos)
                    if side * side == npos:
                        old = getattr(config, "max_latent_size", 32)
                        if old != side:
                            config.max_latent_size = side
        except Exception:
            pass

    def get_data_parser(self) -> "OmniBagelDataParser":
        return OmniBagelDataParser(
            expected_hidden_size=self._get_expected_hidden_size(),
        )


class OmniBagelDummyInputsBuilder(BaseDummyInputsBuilder[OmniBagelProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        dummy_text = ""
        if "image" in mm_counts:
            dummy_text += "<|image_pad|>" * mm_counts["image"]
        if "img2img" in mm_counts:
            dummy_text += "<|fim_middle|>" * mm_counts["img2img"]
        return dummy_text

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        num_images = mm_counts.get("image", 0)
        hf_config = self.info.get_hf_config()
        vit_config = hf_config.vit_config

        image_size = vit_config.image_size
        image_overrides = mm_options.get("image") if mm_options else None

        return {
            "image": self._get_dummy_images(
                width=image_size,
                height=image_size,
                num_images=num_images,
                overrides=image_overrides,
            ),
            "img2img": self._get_dummy_images(
                width=image_size,
                height=image_size,
                num_images=mm_counts.get("img2img", 0),
                overrides=image_overrides,
            ),
        }


class Img2ImgProcessorItems(ImageProcessorItems):
    def __init__(self, data):
        super().__init__(data)
        self.modality = "img2img"

    def get_processor_data(self):
        return {"pixel_values_img2img": self.get_all()}


class OmniBagelDataParser(MultiModalDataParser):
    def _parse_img2img_data(self, data: ModalityData) -> ModalityDataItems | None:
        items = self._parse_image_data(data)
        if items is None:
            return None
        return Img2ImgProcessorItems(items.data)

    def _get_subparsers(self):
        parsers = super()._get_subparsers()
        parsers["img2img"] = self._parse_img2img_data
        return parsers


class OmniBagelMultiModalProcessor(BaseMultiModalProcessor[OmniBagelProcessingInfo]):
    IMG2IMG_PLACEHOLDER = "<|fim_middle|>"

    @staticmethod
    def _validate_vae_generator_seed(seed: object) -> int:
        # The per-image transport field is torch.long.
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not -(2**63) <= seed < 2**63:
            raise VLLMValidationError("BAGEL vae_generator_seed must be a signed 64-bit integer")
        return int(seed)

    def apply(self, inputs, timing_ctx):
        seed = inputs.hf_processor_mm_kwargs.get(VAE_GENERATOR_SEED)
        if seed is not None:
            self._validate_vae_generator_seed(seed)
        num_img2img = inputs.mm_data_items.get_all_counts().get("img2img", 0)
        if num_img2img:
            token_id = self.info.get_tokenizer().get_vocab().get(self.IMG2IMG_PLACEHOLDER)
            if token_id is not None:
                prompt_ids = list(inputs.prompt)
                missing = num_img2img - prompt_ids.count(token_id)
                if missing > 0:
                    inputs = replace(
                        inputs,
                        prompt=[token_id] * missing + prompt_ids,
                    )
        return super().apply(inputs, timing_ctx)

    @staticmethod
    def _mm_kwargs_for_bagel_img2img_hf(mm_kwargs: Mapping[str, object]) -> dict[str, object]:
        # OpenAI / GLM-style serving may pass target_h/target_w for output grid sizing.
        # BagelProcessor does not accept these in img2img mode; strip here so callers
        # (e.g. serving_chat) can stay model-agnostic.
        return {k: v for k, v in mm_kwargs.items() if k not in ("target_h", "target_w", VAE_GENERATOR_SEED)}

    def _cached_apply_hf_processor(self, inputs, timing_ctx):
        # img2img: prompt text must be modified based on mm data presence,
        # so text and mm data cannot be tokenized separately — bypass cache.
        if inputs.mm_data_items.get_all_counts().get("img2img", 0) > 0:
            return self._apply_hf_processor(inputs, timing_ctx)
        return super()._cached_apply_hf_processor(inputs, timing_ctx)

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        config = {
            "pixel_values": MultiModalFieldConfig.batched("image"),
            "pixel_values_img2img": MultiModalFieldConfig.batched("img2img"),
            "vit_pixel_values_img2img": MultiModalFieldConfig.batched("img2img"),
        }
        for key in (VAE_GENERATOR_SEED, VAE_PIXEL_HW):
            if key in hf_inputs:
                config[key] = MultiModalFieldConfig.batched("img2img", keep_on_cpu=True)
        return config

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        valid_mm_items = mm_items.select({key for key, count in mm_items.get_all_counts().items() if count > 0})
        mm_data: dict[str, object] = {}
        passthrough_data: dict[str, object] = {}
        for items in valid_mm_items.values():
            if not items:
                continue
            mm_data.update(items.get_processor_data())
            passthrough_data.update(items.get_passthrough_data())
        prompt_text = self.dummy_inputs.get_dummy_text(mm_items.get_all_counts())
        processor = self.info.get_hf_processor(**hf_kwargs)

        has_image = "images" in mm_data
        has_img2img = "pixel_values_img2img" in mm_data
        processed_data = BatchFeature()

        if has_image:
            image_kwargs = {
                **{k: v for k, v in hf_kwargs.items() if k != VAE_GENERATOR_SEED},
                **self.info.get_image_geometry(),
                "is_img2img": False,
            }
            image_outputs = self.info.ctx.call_hf_processor(
                processor,
                {"text": prompt_text, "images": mm_data["images"]},
                image_kwargs,
            )
            processed_data.update(image_outputs)

        if has_img2img:
            img2img_kwargs = self._mm_kwargs_for_bagel_img2img_hf(hf_kwargs)
            img2img_kwargs.update(self.info.get_image_geometry(), is_img2img=True)
            img2img_outputs = self.info.ctx.call_hf_processor(
                processor,
                {
                    "text": prompt_text,
                    "images": mm_data["pixel_values_img2img"],
                },
                img2img_kwargs,
            )
            pixel_values = img2img_outputs.pop("pixel_values", None)
            if pixel_values is not None:
                processed_data["pixel_values_img2img"] = pixel_values
            vit_pixel_values = img2img_outputs.pop("vit_pixel_values", None)
            if vit_pixel_values is not None:
                processed_data["vit_pixel_values_img2img"] = vit_pixel_values
            for key, value in img2img_outputs.items():
                processed_data.setdefault(key, value)
            seed = hf_kwargs.get(VAE_GENERATOR_SEED)
            if seed is not None:
                vae_pixels = processed_data["pixel_values_img2img"]
                processed_data[VAE_GENERATOR_SEED] = torch.full((len(vae_pixels),), int(seed), dtype=torch.long)
                processed_data[VAE_PIXEL_HW] = torch.tensor(
                    [tuple(pixels.shape[-2:]) for pixels in vae_pixels], dtype=torch.long
                ).reshape(-1, 2)

        if not has_image and not has_img2img:
            processed_data = BatchFeature(dict(passthrough_data))
        else:
            processed_data.update(passthrough_data)
        return processed_data

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptReplacement]:
        tokenizer = self.info.get_tokenizer()

        replacements: list[PromptReplacement] = []

        image_token_id = tokenizer.get_vocab().get("<|image_pad|>")
        if image_token_id is not None:
            vit_stride = self.info.get_image_geometry()["vit_stride"]

            def get_image_replacement(item_idx: int):
                size = mm_items.get_items("image", ImageProcessorItems).get_image_size(item_idx)
                _, (vit_w, vit_h) = self.info.get_image_block_sizes(size.width, size.height)
                return [image_token_id] * ((vit_h // vit_stride) * (vit_w // vit_stride) + 2)

            replacements.append(
                PromptReplacement(
                    modality="image",
                    target=[image_token_id],
                    replacement=get_image_replacement,
                )
            )

        img2img_token_id = tokenizer.get_vocab().get("<|fim_middle|>")
        if img2img_token_id is not None:
            geometry = self.info.get_image_geometry()

            def get_img2img_replacement(item_idx: int):
                size = mm_items.get_items("img2img", (Img2ImgProcessorItems, ImageEmbeddingItems)).get_image_size(
                    item_idx
                )
                (vae_w, vae_h), (vit_w, vit_h) = self.info.get_image_block_sizes(size.width, size.height)
                num_vae_total = (vae_h // geometry["vae_stride"]) * (vae_w // geometry["vae_stride"]) + 2
                num_vit_total = (vit_h // geometry["vit_stride"]) * (vit_w // geometry["vit_stride"]) + 2
                # +1 separator between VAE and ViT blocks so that
                # extract_embeds_range() produces two distinct mm_prefix_range
                # entries, preventing VAE tokens from attending to ViT.
                total = num_vae_total + 1 + num_vit_total
                tokens = [img2img_token_id] * total

                embed_mask = [True] * num_vae_total + [False] + [True] * num_vit_total
                return PromptUpdateDetails(
                    full=tokens,
                    # vLLM 0.29 calls is_embed with just the full token list.
                    is_embed=lambda _full, _m=embed_mask: torch.tensor(_m, dtype=torch.bool),
                )

            replacements.append(
                PromptReplacement(
                    modality="img2img",
                    target=[img2img_token_id],
                    replacement=get_img2img_replacement,
                )
            )

        return replacements


class VAEEncoder(nn.Module):
    """Lightweight VAE encoder (no decoder) for embedding images in the AR stage."""

    def __init__(self, params: AutoEncoderParams):
        super().__init__()
        self.encoder = Encoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=params.ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )
        self.reg = DiagonalGaussian()
        self.scale_factor = params.scale_factor
        self.shift_factor = params.shift_factor

    def encode(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.sample_latent(self.encoder(x), generator=generator)

    def sample_latent(self, moments: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample the posterior given the encoder's mean/log-variance moments."""
        z = self.reg(moments, generator=generator)
        return self.scale_factor * (z - self.shift_factor)


def _image_tensors(pixel_values: object) -> list[torch.Tensor]:
    if isinstance(pixel_values, torch.Tensor):
        if pixel_values.ndim == 5:
            pixel_values = pixel_values.flatten(0, 1)
        return [pixel_values] if pixel_values.ndim == 3 else list(pixel_values.unbind(0))
    return [tensor for item in pixel_values for tensor in _image_tensors(item)]


@MULTIMODAL_REGISTRY.register_processor(
    OmniBagelMultiModalProcessor,
    info=OmniBagelProcessingInfo,
    dummy_inputs=OmniBagelDummyInputsBuilder,
)
class OmniBagelForConditionalGeneration(BagelForConditionalGeneration):
    """
    Omni version of BagelForConditionalGeneration.

    Extends the base model with a VAE encoder so that img2img can embed
    both VAE latents and ViT features within the AR stage, producing a
    combined KV cache that is then transferred to the DiT stage.

    Position IDs are adjusted so that:
      - VAE tokens all share position 0
      - ViT tokens all share position 1
      - Text tokens use sequential positions starting from 2
    This matches the position scheme used by the single-stage DiT pipeline,
    ensuring the transferred KV cache + ropes are directly compatible with
    the DiT's denoising loop.
    """

    # LoRA packed→sublayer mapping for both standard Qwen2 projections
    # and the MoE generation-mode projections added by _install_mot_modules().
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "qkv_proj_moe_gen": [
            "q_proj_moe_gen",
            "k_proj_moe_gen",
            "v_proj_moe_gen",
        ],
        "mlp_moe_gen.gate_up_proj": [
            "mlp_moe_gen.gate_proj",
            "mlp_moe_gen.up_proj",
        ],
    }

    # The posterior sample of each img2img source image is drawn from a
    # per-request generator seeded with the request seed (MRv2 request RNG),
    # so it does not depend on the worker's global RNG or on earlier requests.
    supports_mm_request_rng = True
    mm_rng_seed_field = VAE_GENERATOR_SEED
    _mm_rng_provider: RequestRNGProvider | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        self.latent_patch_size = getattr(config, "latent_patch_size", 2)
        self.downsample = config.vae_config.get("downsample")
        self.latent_downsample = self.downsample * self.latent_patch_size
        self.max_latent_size = getattr(config, "max_latent_size", 32)
        self.latent_channel = config.vae_config.get("z_channels")

        hidden_size = config.llm_config.hidden_size
        patch_latent_dim = self.latent_patch_size**2 * self.latent_channel
        self.vae = VAEEncoder(default_ae_params())
        self.vae2llm = nn.Linear(patch_latent_dim, hidden_size)
        self.latent_pos_embed = PositionEmbedding(self.max_latent_size, hidden_size)
        self.time_embedder = TimestepEmbedder(hidden_size)

        self._ropes_pending: list[dict[str, Any]] = []
        self._ropes_metadata: dict[str, dict[str, Any]] = {}

        from transformers import AutoTokenizer

        tok_name = getattr(vllm_config.model_config, "tokenizer", None) or vllm_config.model_config.model
        _tok = AutoTokenizer.from_pretrained(tok_name, trust_remote_code=True)
        for t in ["<|vision_start|>", "<|vision_end|>"]:
            if t not in _tok.get_vocab():
                _tok.add_tokens([t])
        self._start_of_image_id = int(_tok.convert_tokens_to_ids("<|vision_start|>"))
        self._end_of_image_id = int(_tok.convert_tokens_to_ids("<|vision_end|>"))
        self._img2img_token_id = int(_tok.convert_tokens_to_ids("<|fim_middle|>"))
        self._image_token_id = int(_tok.convert_tokens_to_ids("<|image_pad|>"))
        self._vae_token_mask: torch.Tensor | None = None
        # Whether the current request packs any VAE / non-VAE tokens, refreshed
        # in _adjust_positions_for_img2img. Cached as plain bools so the per-layer
        # MoT routing can branch without calling .any() (which forces a device sync).
        self._has_vae_tokens: bool = False
        self._has_non_vae_tokens: bool = True
        self.device = get_local_device()
        self._install_mot_modules(config)

    def _install_mot_modules(self, config):
        """Add generation-mode (MoT) weight modules to each decoder layer.

        The single-stage DiT routes VAE latent tokens through separate
        ``qkv_proj_moe_gen / o_proj_moe_gen / mlp_moe_gen`` weight matrices
        (``mode="gen"``).  We replicate that structure here so the AR stage
        produces the same KV cache values.

        The language model is upstream's ``Qwen3ForCausalLM`` built from the
        Qwen2 child config, so attention dimensions are read from each layer's
        ``Qwen3Attention`` rather than re-derived from the config.
        """
        llm_cfg = config.llm_config
        intermediate_size = llm_cfg.intermediate_size
        rms_eps = llm_cfg.rms_norm_eps

        qwen_model = self.language_model.model  # Qwen3Model

        qwen_model.norm_moe_gen = VllmRMSNorm(llm_cfg.hidden_size, eps=rms_eps)

        for layer_idx, layer in enumerate(qwen_model.layers):
            if isinstance(layer, PPMissingLayer):
                continue
            # Validated once here; _mot_forward only needs the PPMissingLayer
            # check. Any other type would leave the MoT modules uninstalled.
            if not isinstance(layer, Qwen3DecoderLayer):
                raise TypeError(
                    f"BAGEL MoT expects Qwen3DecoderLayer at language_model.model.layers[{layer_idx}], "
                    f"got {type(layer).__module__}.{type(layer).__qualname__}"
                )
            attn = layer.self_attn
            hidden_size = attn.hidden_size
            head_dim = attn.head_dim
            num_heads = attn.total_num_heads
            num_kv_heads = attn.total_num_kv_heads

            attn.qkv_proj_moe_gen = QKVParallelLinear(
                hidden_size,
                head_dim,
                num_heads,
                num_kv_heads,
                bias=True,
            )
            attn.o_proj_moe_gen = RowParallelLinear(
                num_heads * head_dim,
                hidden_size,
                bias=False,
            )
            attn.q_norm_moe_gen = VllmRMSNorm(head_dim, eps=rms_eps)
            attn.k_norm_moe_gen = VllmRMSNorm(head_dim, eps=rms_eps)

            layer.mlp_moe_gen = Qwen3MLP(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=llm_cfg.hidden_act,
            )
            layer.input_layernorm_moe_gen = VllmRMSNorm(hidden_size, eps=rms_eps)
            layer.post_attention_layernorm_moe_gen = VllmRMSNorm(hidden_size, eps=rms_eps)

    def _clear_warmup_state(self):
        """Clear stale state accumulated during warmup/profiling runs."""
        self._ropes_pending.clear()
        self._ropes_metadata.clear()
        self._vae_token_mask = None

    def get_kv_transfer_metadata(
        self,
        req_id: str,
        *,
        num_computed_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        # NOTE: num_computed_tokens will not include async placeholders
        meta = self._ropes_metadata.pop(req_id, None)
        if meta is None:
            return None
        if num_computed_tokens is not None and "image_shape" in meta:
            prefill_rope = meta["ropes"][0] if meta.get("ropes") else 0
            prefill_position_count = meta.get("prefill_position_count")
            if prefill_position_count is not None:
                num_decoded = num_computed_tokens - prefill_position_count
                if num_decoded > 0:
                    meta["ropes"] = [prefill_rope + num_decoded]
            elif num_computed_tokens > prefill_rope:
                meta["ropes"] = [num_computed_tokens]
        return meta

    def create_omni_model_state(self, vllm_config, encoder_cache, device):
        from .model_state import BagelModelState

        return BagelModelState(vllm_config, self, encoder_cache, device)

    def get_mrope_input_positions(self, input_tokens: list[int], mm_features: list) -> tuple[torch.Tensor, int]:
        """Build one position per understanding-image block, including markers.

        Compute from the complete prompt on request admission. MRv2's RopeState
        then selects prefill slices and applies the decode delta, including
        prefix-cache hits and recomputation after preemption.
        """
        tokens = torch.tensor(input_tokens, dtype=torch.long)
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        is_image = tokens == self._image_token_id
        merged = is_image[1:] & is_image[:-1]
        positions[1:] -= merged.cumsum(0)
        delta = int(positions[-1]) + 1 - len(input_tokens) if input_tokens else 0
        return positions.unsqueeze(0), delta

    def flush_pending_metadata(self, req_ids: Sequence[str]) -> None:
        """Map pending metadata (batch order) to req_ids after forward().

        Guard: if a request already has metadata with ``image_shape``
        (written during img2img prefill), don't overwrite it with
        decode-step metadata that lacks ``image_shape``.
        """
        pending = self._ropes_pending
        self._ropes_pending = []
        for i, meta in enumerate(pending):
            if i < len(req_ids):
                rid = req_ids[i]
                existing = self._ropes_metadata.get(rid)
                if existing and "image_shape" in existing and "image_shape" not in meta:
                    continue
                ropes = meta.get("ropes")
                if ropes:
                    meta["ropes"] = [int(r.item()) if isinstance(r, torch.Tensor) else r for r in ropes]
                self._ropes_metadata[rid] = meta

    def bind_mm_rng_provider(self, provider: RequestRNGProvider) -> None:
        self._mm_rng_provider = provider

    def _vae_draw_spec(self, height: int, width: int) -> RandomDrawSpec:
        """Shape, dtype and device of the posterior noise for one source image."""
        weight = self.vae.encoder.conv_out.weight
        if height % self.downsample or width % self.downsample:
            raise ValueError("img2img source dimensions must align with the VAE downsample factor")
        shape = (1, self.latent_channel, height // self.downsample, width // self.downsample)
        return RandomDrawSpec(shape, weight.dtype, weight.device)

    def get_mm_rng_specs(self, features: list[MultiModalFeatureSpec], seed: int) -> dict[int, RandomDrawSpec]:
        specs = {}
        for index, feature in enumerate(features):
            if feature.modality != "img2img":
                continue
            data = feature.data
            if data is None or VAE_GENERATOR_SEED not in data or VAE_PIXEL_HW not in data:
                raise ValueError("Seeded BAGEL requests require VAE metadata for every img2img image")
            if int(data[VAE_GENERATOR_SEED].data.item()) != seed:
                raise ValueError("VAE image seed does not match the request seed")
            height, width = data[VAE_PIXEL_HW].data.tolist()
            specs[index] = self._vae_draw_spec(height, width)
        return specs

    @staticmethod
    def advance_mm_rng(generator: torch.Generator, spec: RandomDrawSpec) -> None:
        # Consume exactly what DiagonalGaussian draws for this image.
        torch.randn(spec.shape, generator=generator, dtype=spec.dtype, device=spec.device)

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict:
        mm_input_by_modality = {}
        if kwargs.get("pixel_values") is not None:
            mm_input_by_modality["img2text"] = {"pixel_values": kwargs["pixel_values"]}
        if kwargs.get("pixel_values_img2img") is not None:
            mm_input_by_modality["img2img"] = {
                "pixel_values": kwargs["pixel_values_img2img"],
                "vit_pixel_values": kwargs["vit_pixel_values_img2img"],
                VAE_GENERATOR_SEED: kwargs.get(VAE_GENERATOR_SEED),
                MM_RNG_ITEM_KEY: kwargs.get(MM_RNG_ITEM_KEY),
            }
        return mm_input_by_modality

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not mm_input_by_modality:
            return None
        multimodal_embeddings: tuple[torch.Tensor, ...] = ()

        for modality in mm_input_by_modality:
            multimodal_input = mm_input_by_modality[modality]
            if modality == "img2text":
                image_embeddings = self._process_img2text_input(multimodal_input)
                multimodal_embeddings += tuple(image_embeddings)
            if modality == "img2img":
                img2img_embeddings = self._process_img2img_input(multimodal_input)
                multimodal_embeddings += tuple(img2img_embeddings)
        return multimodal_embeddings

    def get_flattened_position_ids(self, img_h, img_w, patch_size, max_num_patches_per_side):
        num_patches_h, num_patches_w = img_h // patch_size, img_w // patch_size
        coords_h = torch.arange(0, num_patches_h)
        coords_w = torch.arange(0, num_patches_w)
        pos_ids = (coords_h[:, None] * max_num_patches_per_side + coords_w).flatten()
        return pos_ids

    def _encode_vit(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vision = self.vit_model.vision_model
        embeddings = vision.embeddings
        weight = embeddings.patch_embedding.weight
        patches = embeddings.patch_embedding(pixel_values.to(device=weight.device, dtype=weight.dtype).unsqueeze(0))
        grid_h, grid_w = patches.shape[-2:]
        side = self.config.vit_max_num_patch_per_side
        position_ids = (
            torch.arange(grid_h, device=weight.device)[:, None] * side + torch.arange(grid_w, device=weight.device)
        ).flatten()
        hidden = patches.flatten(2).transpose(1, 2) + embeddings.position_embedding(position_ids)
        hidden = vision.post_layernorm(vision.encoder(inputs_embeds=hidden, return_all_hidden_states=False))
        features = self.connector(hidden[0])
        return features + self.vit_pos_embed(position_ids).to(device=features.device, dtype=features.dtype)

    def _image_markers(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        marker_ids = torch.tensor(
            [self._start_of_image_id, self._end_of_image_id], device=self.device, dtype=torch.long
        )
        marker_embeds = self.language_model.model.embed_tokens(marker_ids).to(dtype)
        return marker_embeds[0:1], marker_embeds[1:2]

    def _process_img2text_input(self, multimodal_input):
        results = []
        for pixel_values in _image_tensors(multimodal_input["pixel_values"]):
            vit_emb = self._encode_vit(pixel_values)
            start, end = self._image_markers(vit_emb.dtype)
            results.append(torch.cat([start, vit_emb, end], dim=0))
        return tuple(results)

    def _img2img_rng_items(self, multimodal_input, num_images: int) -> list[tuple[int, int]] | None:
        """Return the request RNG item of each image, or None for unseeded input."""
        seeds = multimodal_input.get(VAE_GENERATOR_SEED)
        rng_items = multimodal_input.get(MM_RNG_ITEM_KEY)
        if seeds is None:
            if rng_items is not None:
                raise ValueError("VAE RNG context requires an explicit processor seed")
            return None
        if not isinstance(seeds, torch.Tensor) or seeds.numel() != num_images:
            raise ValueError("VAE seeds must align with the img2img images")
        if not isinstance(rng_items, torch.Tensor) or rng_items.shape != (num_images, 2):
            raise ValueError("Seeded VAE sampling requires aligned request RNG context from the Omni Runner")
        if self._mm_rng_provider is None:
            raise ValueError("Seeded VAE sampling requires a Runner RNG provider")
        return [tuple(item) for item in rng_items.tolist()]

    def _encode_vae(self, pixel_values: torch.Tensor, rng_item: tuple[int, int] | None) -> torch.Tensor:
        if rng_item is None:
            return self.vae.encode(pixel_values)
        moments = self.vae.encoder(pixel_values)
        mean = moments.chunk(2, dim=self.vae.reg.chunk_dim)[0]
        # The provider checks the actual posterior against the admission plan.
        spec = RandomDrawSpec(tuple(mean.shape), mean.dtype, mean.device)
        with self._mm_rng_provider.sample(*rng_item, spec) as generator:
            return self.vae.sample_latent(moments, generator=generator)

    def _process_img2img_input(self, multimodal_input):
        vae_pixel_values = _image_tensors(multimodal_input["pixel_values"])
        vit_pixel_values = _image_tensors(multimodal_input["vit_pixel_values"])
        rng_items = self._img2img_rng_items(multimodal_input, len(vae_pixel_values))
        p = self.latent_patch_size
        timestep = 0

        results = []

        for index, (vae_pv, vit_pv) in enumerate(zip(vae_pixel_values, vit_pixel_values)):
            single_pv = vae_pv.unsqueeze(0)
            H, W = single_pv.shape[2:]

            padded_latent = self._encode_vae(single_pv, rng_items[index] if rng_items is not None else None)
            h = H // self.latent_downsample
            w = W // self.latent_downsample

            latent = padded_latent[0][:, : h * p, : w * p]
            latent = latent.reshape(self.latent_channel, h, p, w, p)
            latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel)

            vae_position_ids = self.get_flattened_position_ids(
                H,
                W,
                self.latent_downsample,
                max_num_patches_per_side=self.max_latent_size,
            )
            pos_embed = self.latent_pos_embed([vae_position_ids])
            packed_timesteps = torch.tensor([timestep], device=padded_latent.device)
            with torch.amp.autocast(self.device.type, dtype=torch.bfloat16):
                timestep_embeds = self.time_embedder(packed_timesteps.to(padded_latent))
            vae_embeds = self.vae2llm(latent) + timestep_embeds + pos_embed

            vit_emb = self._encode_vit(vit_pv)

            se, ee = self._image_markers(vae_embeds.dtype)
            combined = torch.cat([se, vae_embeds, ee, se, vit_emb.to(vae_embeds.dtype), ee], dim=0)
            results.append(combined)

        return tuple(results)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        *,
        img2img_layouts: Sequence[tuple[int, int, int, int] | None] = (),
        **kwargs: object,
    ) -> torch.Tensor:
        if any(layout is not None for layout in img2img_layouts):
            positions = self._adjust_positions_for_img2img(
                positions, input_ids, kwargs["seq_token_counts"], img2img_layouts
            )
            if self._has_vae_tokens:
                return self._mot_forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    def _adjust_positions_for_img2img(
        self,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        seq_token_counts: Sequence[int],
        layouts: Sequence[tuple[int, int, int, int] | None],
    ) -> torch.Tensor:
        """Rewrite position IDs for img2img.

        Supports an optional ``pre_text_len`` prefix (thinking-mode) detected
        via the ``<|fim_middle|>`` token in *input_ids*:

            pre_text -> 0 .. M-1
            VAE      -> M       (all share)
            separator-> M
            ViT      -> M+1     (all share)
            post_text-> M+2, M+3, ...

        When M=0 (standard img2img) this reduces to VAE->0, ViT->1, text->2..
        """
        boundaries = [0]
        for count in seq_token_counts:
            boundaries.append(boundaries[-1] + int(count))

        num_requests = len(boundaries) - 1
        new_positions = positions.clone()
        vae_mask = torch.zeros(len(positions), dtype=torch.bool, device=positions.device)

        for req_idx in range(num_requests):
            start = boundaries[req_idx]
            end = boundaries[req_idx + 1]
            req_len = end - start

            cur_info = layouts[req_idx]

            if cur_info is not None:
                num_vae, num_vit, img_H, img_W = cur_info
                num_img2img = num_vae + 1 + num_vit  # +1 separator

                indices = None
                if input_ids is not None:
                    indices = (input_ids[start:end] == self._img2img_token_id).nonzero(as_tuple=True)[0]
                pre_text_len = int(indices[0].item()) if indices is not None and indices.numel() else 0
                if req_len >= pre_text_len + num_img2img and indices is not None and indices.numel() > 0:
                    M = pre_text_len
                    img_start = start + M
                    post_text_start = img_start + num_img2img

                    if M > 0:
                        new_positions[start:img_start] = torch.arange(
                            0, M, device=positions.device, dtype=positions.dtype
                        )

                    new_positions[img_start : img_start + num_vae] = M
                    new_positions[img_start + num_vae] = M  # separator
                    vit_start = img_start + num_vae + 1
                    new_positions[vit_start : vit_start + num_vit] = M + 1

                    num_post_text = end - post_text_start
                    if num_post_text > 0:
                        new_positions[post_text_start:end] = torch.arange(
                            M + 2,
                            M + 2 + num_post_text,
                            device=positions.device,
                            dtype=positions.dtype,
                        )

                    vae_patches_start = img_start + 1
                    vae_patches_end = img_start + num_vae - 1
                    if vae_patches_end > vae_patches_start:
                        vae_mask[vae_patches_start:vae_patches_end] = True

                    rope = M + 2 + num_post_text
                    self._ropes_pending.append(
                        {
                            "ropes": [rope],
                            "image_shape": [img_H, img_W],
                            "prefill_position_count": req_len,
                        }
                    )
                    continue

            rope = int(new_positions[end - 1].item()) + 1
            self._ropes_pending.append({"ropes": [rope]})

        # Resolve mask occupancy once here (the only .any() syncs on this path)
        # and cache it; the per-layer routing reads these flags instead of
        # re-checking the mask on every decoder layer.
        has_vae = bool(vae_mask.any())
        self._vae_token_mask = vae_mask if has_vae else None
        self._has_vae_tokens = has_vae
        self._has_non_vae_tokens = bool((~vae_mask).any()) if has_vae else True
        return new_positions

    # ------------------------------------------------------------------
    # MoT (Mixture-of-Transformers) forward path
    # ------------------------------------------------------------------

    def _mot_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors,
        inputs_embeds: torch.Tensor | None,
        **kwargs,
    ) -> torch.Tensor:
        """Full forward pass with MoT routing for img2img requests.

        VAE latent patches are routed through ``*_moe_gen`` weight matrices
        while all other tokens (markers, ViT, separator, text) use the
        standard understanding-mode weights.
        """
        qwen_model = self.language_model.model  # Qwen3Model

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = qwen_model.embed_input_ids(input_ids)

        residual = None
        vae_mask = self._vae_token_mask
        self._vae_token_mask = None  # consumed

        for layer in qwen_model.layers:
            if isinstance(layer, PPMissingLayer):
                continue  # pipeline parallelism placeholder
            hidden_states, residual = self._mot_layer_forward(
                layer,
                positions,
                hidden_states,
                residual,
                vae_mask,
            )

        # Final norm with MoT routing
        if residual is not None:
            hidden_states = hidden_states + residual
        if vae_mask is not None and self._has_vae_tokens:
            out = torch.empty_like(hidden_states)
            non_vae = ~vae_mask
            if self._has_non_vae_tokens:
                out[non_vae] = qwen_model.norm(hidden_states[non_vae])
            out[vae_mask] = qwen_model.norm_moe_gen(hidden_states[vae_mask])
            hidden_states = out
        else:
            hidden_states = qwen_model.norm(hidden_states)

        return hidden_states

    def _mot_layer_forward(
        self,
        layer: Qwen3DecoderLayer,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        vae_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single decoder-layer forward with MoT routing."""
        if vae_mask is None or not self._has_vae_tokens:
            return layer(positions, hidden_states, residual)

        non_vae = ~vae_mask

        # ---- input layernorm (split) ----
        if residual is not None:
            hidden_states = hidden_states + residual
        residual = hidden_states
        normed = torch.empty_like(hidden_states)
        if self._has_non_vae_tokens:
            normed[non_vae] = layer.input_layernorm(hidden_states[non_vae])
        normed[vae_mask] = layer.input_layernorm_moe_gen(hidden_states[vae_mask])
        hidden_states = normed

        # ---- attention (split QKV / O projections) ----
        hidden_states = self._mot_attn_forward(layer.self_attn, positions, hidden_states, vae_mask)

        # ---- post-attention layernorm (split) ----
        hidden_states = hidden_states + residual
        residual = hidden_states
        normed = torch.empty_like(hidden_states)
        if self._has_non_vae_tokens:
            normed[non_vae] = layer.post_attention_layernorm(hidden_states[non_vae])
        normed[vae_mask] = layer.post_attention_layernorm_moe_gen(hidden_states[vae_mask])
        hidden_states = normed

        # ---- MLP (split) ----
        mlp_out = torch.empty_like(hidden_states)
        if self._has_non_vae_tokens:
            mlp_out[non_vae] = layer.mlp(hidden_states[non_vae])
        mlp_out[vae_mask] = layer.mlp_moe_gen(hidden_states[vae_mask])
        hidden_states = mlp_out

        return hidden_states, residual

    def _mot_attn_forward(
        self,
        attn,  # Qwen3Attention
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        vae_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attention forward with MoT routing for QKV and O projections."""
        non_vae = ~vae_mask
        qkv_dim = attn.q_size + 2 * attn.kv_size

        # ---- QKV projection (split) ----
        qkv = torch.empty(
            hidden_states.shape[0],
            qkv_dim,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        if self._has_non_vae_tokens:
            qkv_und, _ = attn.qkv_proj(hidden_states[non_vae])
            qkv[non_vae] = qkv_und
        qkv_gen, _ = attn.qkv_proj_moe_gen(hidden_states[vae_mask])
        qkv[vae_mask] = qkv_gen

        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)

        # ---- QK normalization (split) ----
        if attn.qk_norm:
            n_tok = q.shape[0]
            q = q.view(n_tok, attn.num_heads, attn.head_dim)
            k = k.view(n_tok, attn.num_kv_heads, attn.head_dim)

            q_out = torch.empty_like(q)
            k_out = torch.empty_like(k)
            if self._has_non_vae_tokens:
                q_out[non_vae] = attn.q_norm(q[non_vae])
                k_out[non_vae] = attn.k_norm(k[non_vae])
            q_out[vae_mask] = attn.q_norm_moe_gen(q[vae_mask])
            k_out[vae_mask] = attn.k_norm_moe_gen(k[vae_mask])

            q = q_out.reshape(n_tok, attn.q_size)
            k = k_out.reshape(n_tok, attn.kv_size)

        # ---- RoPE + attention (same for all tokens) ----
        q, k = attn.rotary_emb(positions, q, k)
        attn_output = attn.attn(q, k, v)

        # ---- O projection (split) ----
        output = torch.empty(
            hidden_states.shape[0],
            attn.hidden_size,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        if self._has_non_vae_tokens:
            o_und, _ = attn.o_proj(attn_output[non_vae])
            output[non_vae] = o_und
        o_gen, _ = attn.o_proj_moe_gen(attn_output[vae_mask])
        output[vae_mask] = o_gen

        return output

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        generation_keywords_to_skip = [
            "llm2vae",
            "decoder.",
        ]

        def _map_vae_weight_name(name: str) -> str:
            if name.startswith("encoder."):
                return "vae." + name
            if name.startswith("reg."):
                return "vae." + name
            return name

        moe_gen_weights: list[tuple[str, torch.Tensor]] = []
        filtered_weights = []

        for name, tensor in weights:
            if any(skip in name for skip in generation_keywords_to_skip):
                continue

            mapped_name = _map_vae_weight_name(name)

            if "moe_gen" in mapped_name:
                moe_gen_weights.append((mapped_name, tensor))
                continue

            if "patch_embedding.weight" in mapped_name and tensor.ndim == 2:
                out_channels = tensor.shape[0]
                in_features = tensor.shape[1]
                patch_size = self.config.vit_config.patch_size
                in_channels = self.config.vit_config.num_channels
                if in_features == in_channels * patch_size * patch_size:
                    tensor = tensor.reshape(out_channels, patch_size, patch_size, in_channels)
                    tensor = tensor.permute(0, 3, 1, 2).contiguous()

            if "latent_pos_embed.pos_embed" in mapped_name and tensor.ndim == 2:
                npos, hdim = tensor.shape
                current_param = self.latent_pos_embed.pos_embed
                if current_param.shape != tensor.shape:
                    side = isqrt(int(npos))
                    if side * side == int(npos) and hdim == current_param.shape[1]:
                        current_param.data = current_param.data.new_empty((npos, hdim))
                        self.max_latent_size = int(side)
                        setattr(self.config, "max_latent_size", int(side))
                        if hasattr(self.latent_pos_embed, "max_num_patch_per_side"):
                            self.latent_pos_embed.max_num_patch_per_side = int(side)

            filtered_weights.append((mapped_name, tensor))

        loader = AutoWeightsLoader(
            self, ignore_unexpected_prefixes=["vae.", "latent_pos_embed.", "time_embedder.", "vae2llm."]
        )
        loaded = loader.load_weights(
            filtered_weights,
            mapper=(self.hf_to_vllm_mapper) | WeightsMapper(orig_to_new_prefix={"vit_pos_embed.pos_embed": None}),
        )

        loaded |= self._load_moe_gen_weights(moe_gen_weights)

        return loaded

    def _load_moe_gen_weights(self, weights: list[tuple[str, torch.Tensor]]) -> set[str]:
        """Load generation-mode MoT weights with proper stacked-param mapping."""
        stacked_params = [
            ("qkv_proj_moe_gen", "q_proj_moe_gen", "q"),
            ("qkv_proj_moe_gen", "k_proj_moe_gen", "k"),
            ("qkv_proj_moe_gen", "v_proj_moe_gen", "v"),
            ("mlp_moe_gen.gate_up_proj", "mlp_moe_gen.gate_proj", 0),
            ("mlp_moe_gen.gate_up_proj", "mlp_moe_gen.up_proj", 1),
        ]

        mapper = self.hf_to_vllm_mapper
        prefix_map = getattr(mapper, "orig_to_new_prefix", {})

        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()

        for name, tensor in weights:
            mapped = name
            for orig, new in prefix_map.items():
                if mapped.startswith(orig):
                    mapped = new + mapped[len(orig) :]
                    break

            found_stacked = False
            for param_name, weight_name, shard_id in stacked_params:
                if weight_name not in mapped:
                    continue
                mapped = mapped.replace(weight_name, param_name)
                if mapped in params_dict:
                    param = params_dict[mapped]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, tensor, shard_id)
                    loaded.add(mapped)
                found_stacked = True
                break

            if not found_stacked:
                if mapped in params_dict:
                    param = params_dict[mapped]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, tensor)
                    loaded.add(mapped)

        return loaded
