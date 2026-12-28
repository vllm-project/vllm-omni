# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Model-specific extractors for TeaCache.

This module provides a registry of extractor functions that know how to extract
modulated inputs from different transformer architectures. Adding support for
a new model requires only adding a new extractor function to the registry.

With Option B enhancement, extractors now return a CacheContext object containing
all model-specific information needed for generic caching, including preprocessing,
transformer execution, and postprocessing logic.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from einops import rearrange
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.parallel_state import model_parallel_is_initialized
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MultiviewLayout

logger = init_logger(__name__)


@dataclass
class CacheContext:
    """
    Context object containing all model-specific information for caching.

    This allows the TeaCacheHook to remain completely generic - all model-specific
    logic is encapsulated in the extractor that returns this context.

    Attributes:
        modulated_input: Tensor used for cache decision (similarity comparison).
            Must be a torch.Tensor extracted from the first transformer block,
            typically after applying normalization and modulation.

        hidden_states: Current hidden states (will be modified by caching).
            Must be a torch.Tensor representing the main image/latent states
            after preprocessing but before transformer blocks.

        encoder_hidden_states: Optional encoder states (for dual-stream models).
            Set to None for single-stream models (e.g., Flux).
            For dual-stream models (e.g., Qwen), contains text encoder outputs.

        temb: Timestep embedding tensor.
            Must be a torch.Tensor containing the timestep conditioning.

        run_transformer_blocks: Callable that executes model-specific transformer blocks.
            Signature: () -> tuple[torch.Tensor, ...]

            Returns:
                tuple containing:
                - [0]: processed hidden_states (required)
                - [1]: processed encoder_hidden_states (optional, only for dual-stream)

            Example for single-stream:
                def run_blocks():
                    h = hidden_states
                    for block in module.transformer_blocks:
                        h = block(h, temb=temb)
                    return (h,)

            Example for dual-stream:
                def run_blocks():
                    h, e = hidden_states, encoder_hidden_states
                    for block in module.transformer_blocks:
                        e, h = block(h, e, temb=temb)
                    return (h, e)

        postprocess: Callable that does model-specific output postprocessing.
            Signature: (torch.Tensor) -> Union[torch.Tensor, Transformer2DModelOutput, tuple]

            Takes the processed hidden_states and applies final transformations
            (normalization, projection) to produce the model output.

            Example:
                def postprocess(h):
                    h = module.norm_out(h, temb)
                    output = module.proj_out(h)
                    return Transformer2DModelOutput(sample=output)

        extra_states: Optional dict for additional model-specific state.
            Use this for models that need to pass additional context beyond
            the standard fields.
    """

    modulated_input: torch.Tensor
    hidden_states: torch.Tensor
    encoder_hidden_states: torch.Tensor | None
    temb: torch.Tensor
    run_transformer_blocks: Callable[[], tuple[torch.Tensor, ...]]
    postprocess: Callable[[torch.Tensor], Any]
    extra_states: dict[str, Any] | None = None

    def validate(self) -> None:
        """
        Validate that the CacheContext contains valid data.

        Raises:
            TypeError: If fields have wrong types
            ValueError: If tensors have invalid properties
            RuntimeError: If callables fail basic invocation tests

        This method should be called after creating a CacheContext to catch
        common developer errors early with clear error messages.
        """
        # Validate tensor fields
        if not isinstance(self.modulated_input, torch.Tensor):
            raise TypeError(f"modulated_input must be torch.Tensor, got {type(self.modulated_input)}")

        if not isinstance(self.hidden_states, torch.Tensor):
            raise TypeError(f"hidden_states must be torch.Tensor, got {type(self.hidden_states)}")

        if self.encoder_hidden_states is not None and not isinstance(self.encoder_hidden_states, torch.Tensor):
            raise TypeError(
                f"encoder_hidden_states must be torch.Tensor or None, got {type(self.encoder_hidden_states)}"
            )

        if not isinstance(self.temb, torch.Tensor):
            raise TypeError(f"temb must be torch.Tensor, got {type(self.temb)}")

        # Validate callables
        if not callable(self.run_transformer_blocks):
            raise TypeError(f"run_transformer_blocks must be callable, got {type(self.run_transformer_blocks)}")

        if not callable(self.postprocess):
            raise TypeError(f"postprocess must be callable, got {type(self.postprocess)}")

        # Validate tensor shapes are compatible
        if self.modulated_input.shape[0] != self.hidden_states.shape[0]:
            raise ValueError(
                f"Batch size mismatch: modulated_input has batch size "
                f"{self.modulated_input.shape[0]}, but hidden_states has "
                f"{self.hidden_states.shape[0]}"
            )

        # Validate devices match
        if self.modulated_input.device != self.hidden_states.device:
            raise ValueError(
                f"Device mismatch: modulated_input on {self.modulated_input.device}, "
                f"hidden_states on {self.hidden_states.device}"
            )


def extract_qwen_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_mask: torch.Tensor,
    timestep: torch.Tensor | float | int,
    img_shapes: torch.Tensor,
    txt_seq_lens: torch.Tensor,
    guidance: torch.Tensor | None = None,
    additional_t_cond: torch.Tensor | None = None,
    attention_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CacheContext:
    """
    Extract cache context for QwenImageTransformer2DModel.

    This is the ONLY Qwen-specific code needed for TeaCache support.
    It encapsulates preprocessing, modulated input extraction, transformer execution,
    and postprocessing logic.

    Args:
        module: QwenImageTransformer2DModel instance
        hidden_states: Input hidden states tensor
        encoder_hidden_states: Text encoder outputs
        encoder_hidden_states_mask: Mask for text encoder
        timestep: Current diffusion timestep
        img_shapes: Image shapes for position embedding
        txt_seq_lens: Text sequence lengths
        guidance: Optional guidance scale for CFG
        additional_t_cond: Optional additional timestep conditioning
        attention_kwargs: Additional attention arguments
        **kwargs: Additional keyword arguments ignored by this extractor

    Returns:
        CacheContext with all information needed for generic caching
    """
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    if not hasattr(module, "transformer_blocks") or len(module.transformer_blocks) == 0:
        raise ValueError("Module must have transformer_blocks")

    # ============================================================================
    # PREPROCESSING (Qwen-specific)
    # ============================================================================
    # Call image_rope_prepare instead of img_in + pos_embed directly.
    # This ensures the SequenceParallelSplitHook registered on image_rope_prepare
    # fires when SP is enabled, correctly sharding hidden_states and vid_freqs.
    hidden_states, vid_freqs, txt_freqs = module.image_rope_prepare(hidden_states, img_shapes, txt_seq_lens)
    image_rotary_emb = (vid_freqs, txt_freqs)

    timestep = torch.as_tensor(timestep, device=hidden_states.device, dtype=hidden_states.dtype)

    # Call modulate_index_prepare instead of handling timestep directly.
    # For zero_cond_t=False: timestep unchanged, modulate_index=None.
    # For zero_cond_t=True: timestep is doubled, modulate_index is created and
    # sharded by the SequenceParallelSplitHook on modulate_index_prepare so that
    # its sequence dimension matches the already-sharded hidden_states.
    timestep, modulate_index = module.modulate_index_prepare(timestep, img_shapes)

    encoder_hidden_states = module.txt_norm(encoder_hidden_states)
    encoder_hidden_states = module.txt_in(encoder_hidden_states)

    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000

    temb = (
        module.time_text_embed(timestep, hidden_states, additional_t_cond)
        if guidance is None
        else module.time_text_embed(timestep, guidance, hidden_states, additional_t_cond)
    )

    # ============================================================================
    # EXTRACT MODULATED INPUT (for cache decision)
    # ============================================================================
    block = module.transformer_blocks[0]
    img_mod_params = block.img_mod(temb)
    img_mod1, _ = img_mod_params.chunk(2, dim=-1)
    img_scale1, img_shift1, _ = block._modulate(img_mod1)
    img_modulated = block.img_norm1(hidden_states, img_scale1, img_shift1)

    # ============================================================================
    # DEFINE TRANSFORMER EXECUTION (Qwen-specific)
    # ============================================================================
    def run_transformer_blocks():
        """Execute all Qwen transformer blocks."""
        h = hidden_states
        e = encoder_hidden_states
        encoder_mask = encoder_hidden_states_mask
        hidden_states_mask = None  # default
        if module.parallel_config is not None and module.parallel_config.sequence_parallel_size > 1:
            ctx = get_forward_context()
            if ctx.sp_original_seq_len is not None and ctx.sp_padding_size > 0:
                # Create mask for the full (padded) sequence
                # valid positions = True, padding positions = False
                batch_size = hidden_states.shape[0]
                padded_seq_len = ctx.sp_original_seq_len + ctx.sp_padding_size
                hidden_states_mask = torch.ones(
                    batch_size,
                    padded_seq_len,
                    dtype=torch.bool,
                    device=hidden_states.device,
                )
                hidden_states_mask[:, ctx.sp_original_seq_len :] = False

        # if mask is all true, set it to None
        if hidden_states_mask is not None and hidden_states_mask.all():
            hidden_states_mask = None
        if encoder_mask is not None and encoder_mask.all():
            encoder_mask = None
        for block in module.transformer_blocks:
            e, h = block(
                hidden_states=h,
                encoder_hidden_states=e,
                encoder_hidden_states_mask=encoder_mask,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=attention_kwargs,
                modulate_index=modulate_index,
                hidden_states_mask=hidden_states_mask,
            )
        return (h, e)

    # ============================================================================
    # DEFINE POSTPROCESSING (Qwen-specific)
    # ============================================================================
    return_dict = kwargs.get("return_dict", True)

    def postprocess(h):
        """Apply Qwen-specific output postprocessing."""
        if getattr(module, "zero_cond_t", False):
            h = module.norm_out(h, temb.chunk(2, dim=0)[0])
        else:
            h = module.norm_out(h, temb)
        output = module.proj_out(h)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    # ============================================================================
    # RETURN CONTEXT
    # ============================================================================
    return CacheContext(
        modulated_input=img_modulated,
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        temb=temb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def extract_bagel_context(
    module: nn.Module,
    x_t: torch.Tensor,
    timestep: torch.Tensor | float | int,
    packed_vae_token_indexes: torch.LongTensor,
    packed_vae_position_ids: torch.LongTensor,
    packed_text_ids: torch.LongTensor,
    packed_text_indexes: torch.LongTensor,
    packed_position_ids: torch.LongTensor,
    packed_seqlens: torch.IntTensor,
    past_key_values: Any,
    **kwargs: Any,
) -> CacheContext:
    """
    Extract cache context for Bagel model.

    Args:
        module: Bagel instance
        x_t: Latent image input
        timestep: Current timestep
        packed_vae_token_indexes: Indexes for VAE tokens in packed sequence
        packed_vae_position_ids: Position IDs for VAE tokens
        packed_text_ids: Text token IDs
        packed_text_indexes: Indexes for text tokens in packed sequence
        packed_position_ids: Global position IDs
        packed_seqlens: Sequence lengths
        past_key_values: KV cache
        **kwargs: Additional keyword arguments

    Returns:
        CacheContext with all information needed for generic caching
    """

    # 1. Embed text
    packed_text_embedding = module.language_model.model.embed_tokens(packed_text_ids)
    packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), module.hidden_size))
    packed_sequence[packed_text_indexes] = packed_text_embedding

    # 2. Embed timestep
    if not isinstance(timestep, torch.Tensor):
        timestep = torch.tensor([timestep], device=x_t.device)
    if timestep.dim() == 0:
        timestep = timestep.unsqueeze(0)

    # 3. Embed image (x_t)
    packed_pos_embed = module.latent_pos_embed(packed_vae_position_ids)
    packed_timestep_embeds = module.time_embedder(timestep)

    x_t_emb = module.vae2llm(x_t) + packed_timestep_embeds + packed_pos_embed
    if x_t_emb.dtype != packed_sequence.dtype:
        x_t_emb = x_t_emb.to(packed_sequence.dtype)

    packed_sequence[packed_vae_token_indexes] = x_t_emb

    # Use the full packed sequence as modulated input to match hidden_states size
    modulated_input = packed_sequence

    def run_transformer_blocks():
        extra_inputs = {}
        if module.use_moe:
            extra_inputs = {
                "mode": "gen",
                "packed_vae_token_indexes": packed_vae_token_indexes,
                "packed_text_indexes": packed_text_indexes,
            }

        output = module.language_model.forward(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            past_key_values=past_key_values,
            update_past_key_values=False,
            is_causal=False,
            **extra_inputs,
        )
        return (output.packed_query_sequence,)

    def postprocess(h):
        v_t = module.llm2vae(h)
        v_t = v_t[packed_vae_token_indexes]
        return v_t

    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=packed_sequence,  # Use full packed sequence
        encoder_hidden_states=None,
        temb=packed_timestep_embeds,  # Approximate
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def extract_zimage_context(
    module: nn.Module,
    x: list[torch.Tensor],
    t: torch.Tensor,
    cap_feats: list[torch.Tensor],
    patch_size: int = 2,
    f_patch_size: int = 1,
    **kwargs: Any,
) -> CacheContext:
    """
    Extract cache context for ZImageTransformer2DModel.

    This is the ONLY Z-Image-specific code needed for TeaCache support.
    It encapsulates preprocessing, modulated input extraction, transformer execution,
    and postprocessing logic.

    Args:
        module: ZImageTransformer2DModel instance
        x: List of image tensors per batch item
        t: Timestep tensor
        cap_feats: List of caption feature tensors per batch item
        patch_size: Patch size for patchification (default: 2)
        f_patch_size: Frame patch size (default: 1)
        **kwargs: Additional keyword arguments ignored by this extractor

    Returns:
        CacheContext with all information needed for generic caching
    """
    from torch.nn.utils.rnn import pad_sequence

    if not hasattr(module, "layers") or len(module.layers) == 0:
        raise ValueError("Module must have main transformer layers")

    bsz = len(x)
    device = x[0].device

    # ============================================================================
    # PREPROCESSING (Z-Image specific)
    # ============================================================================
    # Scale timestep and create timestep embedding
    t_scaled = t * module.t_scale
    adaln_input = module.t_embedder(t_scaled)

    # Patchify and embed inputs
    (
        x_patches,
        cap_feats_processed,
        x_size,
        x_pos_ids,
        cap_pos_ids,
        x_inner_pad_mask,
        cap_inner_pad_mask,
        _cap_feats_2,
    ) = module.patchify_and_embed(x, cap_feats, patch_size, f_patch_size)

    # Process image patches through embedder and noise refiner
    x_item_seqlens = [len(_) for _ in x_patches]
    x_max_item_seqlen = max(x_item_seqlens)

    x_embedded = torch.cat(x_patches, dim=0)
    x_embedded = module.all_x_embedder[f"{patch_size}-{f_patch_size}"](x_embedded)

    # Match adaln_input dtype to x_embedded
    adaln_input = adaln_input.type_as(x_embedded)

    # Apply pad token
    x_embedded[torch.cat(x_inner_pad_mask)] = module.x_pad_token
    x_list = list(x_embedded.split(x_item_seqlens, dim=0))

    # Compute rope embeddings for image patches
    x_cos, x_sin = module.rope_embedder(torch.cat(x_pos_ids, dim=0))
    x_cos = list(x_cos.split(x_item_seqlens, dim=0))
    x_sin = list(x_sin.split(x_item_seqlens, dim=0))

    # Pad sequences for batch processing
    x_batched = pad_sequence(x_list, batch_first=True, padding_value=0.0)
    x_cos_batched = pad_sequence(x_cos, batch_first=True, padding_value=0.0)
    x_sin_batched = pad_sequence(x_sin, batch_first=True, padding_value=0.0)
    x_attn_mask = torch.zeros((bsz, x_max_item_seqlen), dtype=torch.bool, device=device)
    for i, seq_len in enumerate(x_item_seqlens):
        x_attn_mask[i, :seq_len] = 1

    # Run noise refiner blocks
    for layer in module.noise_refiner:
        x_batched = layer(x_batched, x_attn_mask, x_cos_batched, x_sin_batched, adaln_input)

    # Process caption features through embedder and context refiner
    cap_item_seqlens = [len(_) for _ in cap_feats_processed]
    cap_max_item_seqlen = max(cap_item_seqlens)

    cap_embedded = torch.cat(cap_feats_processed, dim=0)
    cap_embedded = module.cap_embedder(cap_embedded)
    cap_embedded[torch.cat(cap_inner_pad_mask)] = module.cap_pad_token
    cap_list = list(cap_embedded.split(cap_item_seqlens, dim=0))

    # Compute rope embeddings for caption
    cap_cos, cap_sin = module.rope_embedder(torch.cat(cap_pos_ids, dim=0))
    cap_cos = list(cap_cos.split(cap_item_seqlens, dim=0))
    cap_sin = list(cap_sin.split(cap_item_seqlens, dim=0))

    # Pad sequences for batch processing
    cap_batched = pad_sequence(cap_list, batch_first=True, padding_value=0.0)
    cap_cos_batched = pad_sequence(cap_cos, batch_first=True, padding_value=0.0)
    cap_sin_batched = pad_sequence(cap_sin, batch_first=True, padding_value=0.0)
    cap_attn_mask = torch.zeros((bsz, cap_max_item_seqlen), dtype=torch.bool, device=device)
    for i, seq_len in enumerate(cap_item_seqlens):
        cap_attn_mask[i, :seq_len] = 1

    # Run context refiner blocks
    for layer in module.context_refiner:
        cap_batched = layer(cap_batched, cap_attn_mask, cap_cos_batched, cap_sin_batched)

    # Create unified sequence (image + caption)
    unified_list = []
    unified_cos_list = []
    unified_sin_list = []
    for i in range(bsz):
        x_len = x_item_seqlens[i]
        cap_len = cap_item_seqlens[i]
        unified_list.append(torch.cat([x_batched[i][:x_len], cap_batched[i][:cap_len]]))
        unified_cos_list.append(torch.cat([x_cos_batched[i][:x_len], cap_cos_batched[i][:cap_len]]))
        unified_sin_list.append(torch.cat([x_sin_batched[i][:x_len], cap_sin_batched[i][:cap_len]]))

    unified_item_seqlens = [a + b for a, b in zip(cap_item_seqlens, x_item_seqlens)]
    unified_max_item_seqlen = max(unified_item_seqlens)

    unified = pad_sequence(unified_list, batch_first=True, padding_value=0.0)
    unified_cos = pad_sequence(unified_cos_list, batch_first=True, padding_value=0.0)
    unified_sin = pad_sequence(unified_sin_list, batch_first=True, padding_value=0.0)
    unified_attn_mask = torch.zeros((bsz, unified_max_item_seqlen), dtype=torch.bool, device=device)
    for i, seq_len in enumerate(unified_item_seqlens):
        unified_attn_mask[i, :seq_len] = 1

    # ============================================================================
    # EXTRACT MODULATED INPUT (for cache decision)
    # ============================================================================
    # Use the first main transformer block's modulation
    # The main layers have modulation=True and process the unified sequence
    block = module.layers[0]
    # Get modulation parameters: scale_msa, gate_msa, scale_mlp, gate_mlp
    mod_params = block.adaLN_modulation(adaln_input).unsqueeze(1).chunk(4, dim=2)
    scale_msa = 1.0 + mod_params[0]
    # Extract modulated input: normalized hidden states scaled by modulation
    modulated_input = block.attention_norm1(unified) * scale_msa

    # ============================================================================
    # DEFINE TRANSFORMER EXECUTION (Z-Image specific)
    # ============================================================================
    def run_transformer_blocks():
        """Execute all Z-Image main transformer blocks."""
        h = unified
        for layer in module.layers:
            h = layer(h, unified_attn_mask, unified_cos, unified_sin, adaln_input)
        return (h,)

    # ============================================================================
    # DEFINE POSTPROCESSING (Z-Image specific)
    # ============================================================================
    def postprocess(h):
        """Apply Z-Image specific output postprocessing."""
        h = module.all_final_layer[f"{patch_size}-{f_patch_size}"](h, adaln_input)
        h = list(h.unbind(dim=0))
        output = module.unpatchify(h, x_size, patch_size, f_patch_size)
        return output, {}

    # ============================================================================
    # RETURN CONTEXT
    # ============================================================================
    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=unified,
        encoder_hidden_states=None,  # Z-Image uses unified sequence, no separate encoder states
        temb=adaln_input,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
        extra_states={
            "unified_attn_mask": unified_attn_mask,
            "unified_cos": unified_cos,
            "unified_sin": unified_sin,
            "x_size": x_size,
            "x_item_seqlens": x_item_seqlens,
            "patch_size": patch_size,
            "f_patch_size": f_patch_size,
        },
    )


def extract_ming_image_context(
    module: nn.Module,
    x: list[torch.Tensor],
    t: torch.Tensor,
    cap_feats: list[torch.Tensor],
    patch_size: int = 2,
    f_patch_size: int = 1,
) -> CacheContext:
    """Mirror Ming's forward around the cacheable main stack.

    Ming adds reference latents, direct conditioning, variant-specific padding,
    and generated-frame cropping to Z-Image, so its extractor cannot reuse the
    Z-Image extractor without changing the dense forward contract.
    """
    from torch.nn.utils.rnn import pad_sequence

    generated_frames = [item.shape[1] for item in x]
    device = x[0].device
    ref_x = None
    cap_feats_2 = None
    if is_forward_context_available():
        context = get_forward_context()
        if context.ref_latent is not None:
            ref_x = [item.to(device=device, dtype=x[0].dtype) for item in context.ref_latent.unbind(dim=0)]
        if context.direct_condition is not None:
            cap_feats_2 = [item.to(device=device, dtype=x[0].dtype) for item in context.direct_condition.unbind(dim=0)]

    bsz = len(x)
    adaln_input = module.t_embedder(t * module.t_scale)
    (
        x_patches,
        cap_feats_processed,
        x_size,
        x_pos_ids,
        cap_pos_ids,
        x_inner_pad_mask,
        cap_inner_pad_mask,
        cap_feats_2_processed,
    ) = module.patchify_and_embed(x, cap_feats, patch_size, f_patch_size, ref_x, cap_feats_2)

    x_item_seqlens = [len(item) for item in x_patches]
    x_embedded = module.all_x_embedder[f"{patch_size}-{f_patch_size}"](torch.cat(x_patches, dim=0))
    adaln_input = adaln_input.type_as(x_embedded)
    x_pad_mask = torch.cat(x_inner_pad_mask)
    x_padding = (
        module.x_pad_token.expand(x_embedded.shape[0], -1)
        if module.alignment_padding_mode == "learned"
        else torch.zeros_like(x_embedded)
    )
    x_embedded = torch.where(x_pad_mask.unsqueeze(1).expand_as(x_embedded), x_padding, x_embedded)
    x_items = list(x_embedded.split(x_item_seqlens, dim=0))
    x_cos, x_sin = module.rope_embedder(torch.cat(x_pos_ids, dim=0))
    x_cos = list(x_cos.split(x_item_seqlens, dim=0))
    x_sin = list(x_sin.split(x_item_seqlens, dim=0))
    x_batched = pad_sequence(x_items, batch_first=True, padding_value=0.0)
    x_cos_batched = pad_sequence(x_cos, batch_first=True, padding_value=0.0)
    x_sin_batched = pad_sequence(x_sin, batch_first=True, padding_value=0.0)
    x_attn_mask = torch.zeros((bsz, max(x_item_seqlens)), dtype=torch.bool, device=device)
    for i, seq_len in enumerate(x_item_seqlens):
        x_attn_mask[i, :seq_len] = 1
        if module.alignment_padding_mode == "zero_masked":
            x_attn_mask[i, :seq_len].masked_fill_(x_inner_pad_mask[i], False)
    for layer in module.noise_refiner:
        x_batched = layer(x_batched, x_attn_mask, x_cos_batched, x_sin_batched, adaln_input)

    cap_item_seqlens = [len(item) for item in cap_feats_processed]
    cap_embedded = module.cap_embedder(torch.cat(cap_feats_processed, dim=0))
    if cap_feats_2_processed:
        cap_items = list(cap_embedded.split(cap_item_seqlens, dim=0))
        if len(cap_items) != len(cap_feats_2_processed):
            raise ValueError("Primary and direct caption conditions must have equal batch size.")
        cap_items = [torch.cat([primary, direct], dim=0) for primary, direct in zip(cap_items, cap_feats_2_processed)]
        cap_item_seqlens = [len(item) for item in cap_items]
        cap_embedded = torch.cat(cap_items, dim=0)
    cap_pad_mask = torch.cat(cap_inner_pad_mask)
    cap_padding = (
        module.cap_pad_token.expand(cap_embedded.shape[0], -1)
        if module.alignment_padding_mode == "learned"
        else torch.zeros_like(cap_embedded)
    )
    cap_embedded = torch.where(cap_pad_mask.unsqueeze(1).expand_as(cap_embedded), cap_padding, cap_embedded)
    cap_items = list(cap_embedded.split(cap_item_seqlens, dim=0))
    cap_cos, cap_sin = module.rope_embedder(torch.cat(cap_pos_ids, dim=0))
    cap_cos = list(cap_cos.split(cap_item_seqlens, dim=0))
    cap_sin = list(cap_sin.split(cap_item_seqlens, dim=0))
    cap_batched = pad_sequence(cap_items, batch_first=True, padding_value=0.0)
    cap_cos_batched = pad_sequence(cap_cos, batch_first=True, padding_value=0.0)
    cap_sin_batched = pad_sequence(cap_sin, batch_first=True, padding_value=0.0)
    cap_attn_mask = torch.zeros((bsz, max(cap_item_seqlens)), dtype=torch.bool, device=device)
    for i, seq_len in enumerate(cap_item_seqlens):
        cap_attn_mask[i, :seq_len] = 1
        if module.alignment_padding_mode == "zero_masked":
            cap_attn_mask[i, :seq_len].masked_fill_(cap_inner_pad_mask[i], False)
    for layer in module.context_refiner:
        cap_batched = layer(cap_batched, cap_attn_mask, cap_cos_batched, cap_sin_batched)

    unified, unified_cos, unified_sin, unified_attn_mask = module.unified_prepare(
        x_batched,
        x_cos_batched,
        x_sin_batched,
        cap_batched,
        cap_cos_batched,
        cap_sin_batched,
        x_item_seqlens,
        cap_item_seqlens,
        x_attn_mask,
        cap_attn_mask,
    )
    block = module.layers[0]
    scale_msa = 1.0 + block.adaLN_modulation(adaln_input).unsqueeze(1).chunk(4, dim=2)[0]
    modulated_input = block.attention_norm1(unified) * scale_msa

    def run_transformer_blocks() -> tuple[torch.Tensor]:
        hidden = unified
        for layer in module.layers:
            hidden = layer(hidden, unified_attn_mask, unified_cos, unified_sin, adaln_input)
        return (hidden,)

    def postprocess(hidden: torch.Tensor) -> tuple[list[torch.Tensor], dict]:
        hidden = module.all_final_layer[f"{patch_size}-{f_patch_size}"](hidden, adaln_input)
        output = module.unpatchify(list(hidden.unbind(dim=0)), x_size, patch_size, f_patch_size)
        return [item[:, :frames] for item, frames in zip(output, generated_frames)], {}

    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=unified,
        encoder_hidden_states=None,
        temb=adaln_input,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def extract_flux2_klein_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None = None,
    timestep: torch.LongTensor = None,
    img_ids: torch.Tensor = None,
    txt_ids: torch.Tensor = None,
    guidance: torch.Tensor | None = None,
    joint_attention_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CacheContext:
    """
    Extract cache context for Flux2Klein model.

    Caches the full transformer output (including single_transformer_blocks).
    When cache is reused, single_transformer_blocks is skipped to achieve maximum speedup.

    Args:
        module: Flux2Transformer2DModel instance
        hidden_states: Input image hidden states tensor
        encoder_hidden_states: Input text hidden states tensor
        timestep: Current diffusion timestep
        img_ids: Image position IDs for RoPE
        txt_ids: Text position IDs for RoPE
        guidance: Optional guidance scale for CFG
        joint_attention_kwargs: Additional attention kwargs

    Returns:
        CacheContext with all information needed for generic caching
    """
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    if not hasattr(module, "transformer_blocks") or len(module.transformer_blocks) == 0:
        raise ValueError("Module must have transformer_blocks")

    # ============================================================================
    # PREPROCESSING (Flux2-specific)
    # ============================================================================
    dtype = hidden_states.dtype

    if encoder_hidden_states is None:
        raise ValueError("Flux2Klein requires encoder_hidden_states")
    num_txt_tokens = encoder_hidden_states.shape[1]

    timestep = timestep.to(dtype=dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(dtype=dtype) * 1000

    temb = module.time_guidance_embed(timestep, guidance)

    double_stream_mod_img = module.double_stream_modulation_img(temb)
    double_stream_mod_txt = module.double_stream_modulation_txt(temb)
    single_stream_mod = module.single_stream_modulation(temb)[0]

    hidden_states = module.x_embedder(hidden_states)
    encoder_hidden_states = module.context_embedder(encoder_hidden_states)

    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]

    image_rotary_emb = module.pos_embed(img_ids)
    text_rotary_emb = module.pos_embed(txt_ids)
    concat_rotary_emb = (
        torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
        torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
    )

    # ============================================================================
    # EXTRACT MODULATED INPUT (for cache decision)
    # ============================================================================
    block = module.transformer_blocks[0]

    norm_hidden_states = block.norm1(hidden_states)
    norm_hidden_states = (1 + double_stream_mod_img[0][1]) * norm_hidden_states + double_stream_mod_img[0][0]

    modulated_input = norm_hidden_states

    # ============================================================================
    # DEFINE TRANSFORMER EXECUTION (Flux2-specific)
    # ============================================================================
    def run_flux2_transformer_blocks():
        h = hidden_states
        c = encoder_hidden_states
        for block in module.transformer_blocks:
            c, h = block(
                hidden_states=h,
                encoder_hidden_states=c,
                temb_mod_params_img=double_stream_mod_img,
                temb_mod_params_txt=double_stream_mod_txt,
                image_rotary_emb=concat_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )
        return (h, c)

    def run_flux2_full_transformer_with_single(ori_h, ori_c):
        h = ori_h
        c = ori_c
        for block in module.transformer_blocks:
            c, h = block(
                hidden_states=h,
                encoder_hidden_states=c,
                temb_mod_params_img=double_stream_mod_img,
                temb_mod_params_txt=double_stream_mod_txt,
                image_rotary_emb=concat_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )
        h_concat = torch.cat([c, h], dim=1)
        for block in module.single_transformer_blocks:
            h_concat = block(
                hidden_states=h_concat,
                encoder_hidden_states=None,
                temb_mod_params=single_stream_mod,
                image_rotary_emb=concat_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )
        final_hidden_states = h_concat[:, num_txt_tokens:, ...]
        return final_hidden_states, c

    # ============================================================================
    # DEFINE POSTPROCESSING (Flux2-specific)
    # ============================================================================
    return_dict = kwargs.get("return_dict", True)

    def postprocess(h):
        h = module.norm_out(h, temb)
        h = module.proj_out(h)
        if not return_dict:
            return (h,)
        return Transformer2DModelOutput(sample=h)

    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        temb=temb,
        run_transformer_blocks=run_flux2_transformer_blocks,
        postprocess=postprocess,
        extra_states={
            "run_flux2_full_transformer_with_single": run_flux2_full_transformer_with_single,
        },
    )


def extract_longcat_context(
    module: nn.Module,  # LongCatImageTransformer2DModel
    hidden_states,
    encoder_hidden_states=None,
    timestep=None,
    img_ids=None,
    txt_ids=None,
    guidance=None,
    **kwargs,
) -> CacheContext:
    """Extract the cache context for LongCat Image.

    Similar to other extractors, this is currently the only code needed
    for TeaCache support for LongCat image, and encapsulates preprocessing,
    modulated input extraction, transformer execution, and postprocessing
    logic.

    Args & kawrgs are identical to the inputs to LongCat Image's forward.

    Returns:
        CacheContext with all information needed for generic caching
    """
    # TODO (Alex) - Refactor TeaCache extractors to more tightly integrate with .forward
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    # 1. Model specific preprocessing
    fwd_context = get_forward_context()
    sp_size = module.parallel_config.sequence_parallel_size
    if sp_size is not None and sp_size > 1:
        # NOTE: For now, we set this to False on the forward context
        # to be consistent with LongCat Image's current behavior when
        # TeaCache is enabled. We do not need to reset it in post process
        # since we should never split text embed in sp for this model.
        fwd_context.split_text_embed_in_sp = False

    hidden_states = module.x_embedder(hidden_states)

    timestep = timestep.to(hidden_states.dtype) * 1000

    temb = module.time_embed(timestep, hidden_states.dtype)
    encoder_hidden_states = module.context_embedder(encoder_hidden_states)

    # Compute RoPE embeddings via rope_preparer module
    # _sp_plan will automatically shard img_cos/img_sin (outputs 2, 3)
    # txt_cos/txt_sin (outputs 0, 1) remain replicated for dual-stream attention
    txt_cos, txt_sin, img_cos, img_sin = module.rope_preparer(txt_ids, img_ids)

    # Reconstruct image_rotary_emb with chunked values
    # Final shape: (txt_seq_len + img_seq_len // SP, head_dim)
    image_rotary_emb = (
        torch.cat([txt_cos, img_cos], dim=0),
        torch.cat([txt_sin, img_sin], dim=0),
    )

    # 2. Extract the modulated output from the first mm-DiT block
    first_block = module.transformer_blocks[0]
    img_modulated = first_block.norm1(hidden_states, emb=temb)[0]

    # 3. Define the transformer execution
    def run_transformer_blocks():
        """Execute all Longcat transformer blocks."""
        h = hidden_states
        e = encoder_hidden_states
        for block in module.transformer_blocks:
            e, h = block(
                hidden_states=h,
                encoder_hidden_states=e,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
            )

        for block in module.single_transformer_blocks:
            e, h = block(
                hidden_states=h,
                encoder_hidden_states=e,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
            )
        # Hook expects hidden states to be first
        return (h, e)

    # 4. Postprocessing
    def postprocess(h):
        """Apply Longcat-specific output postprocessing."""
        h = module.norm_out(h, temb)
        output = module.proj_out(h)
        return Transformer2DModelOutput(sample=output)

    # 5. Return the CacheContext
    return CacheContext(
        modulated_input=img_modulated,
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        temb=temb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def extract_mammoth_moda2_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    text_hidden_states: torch.Tensor,
    freqs_cis: torch.Tensor,
    text_attention_mask: torch.Tensor,
    ref_image_hidden_states: list[list[torch.Tensor]] | None = None,
    ar_image_hidden_states: torch.Tensor | None = None,
    ar_image_attention_mask: torch.Tensor | None = None,
    return_dict: bool = False,
    teacache_branch: str | None = None,
) -> CacheContext:
    """Extract cache context for MammothModa2's Lumina-style DiT."""
    if not hasattr(module, "layers") or len(module.layers) == 0:
        raise ValueError("Module must have layers")

    batch_size, height, width = module._validate_inputs(
        hidden_states,
        text_hidden_states,
        text_attention_mask,
        ref_image_hidden_states,
        return_dict,
    )

    (
        temb,
        text_hidden_states,
        text_attention_mask,
        img_tokens,
        img_mask,
        img_len,
        context_rotary_emb,
        noise_rotary_emb,
        rotary_emb,
        encoder_seq_lengths,
        seq_lengths,
    ) = module._prepare_embeddings(
        hidden_states,
        timestep,
        text_hidden_states,
        text_attention_mask,
        freqs_cis,
        batch_size,
        height,
        width,
        ar_image_hidden_states,
        ar_image_attention_mask,
    )

    text_hidden_states, img_tokens = module._apply_refiners(
        text_hidden_states,
        text_attention_mask,
        context_rotary_emb,
        img_tokens,
        img_mask,
        noise_rotary_emb,
        temb,
    )

    max_seq_len = max(seq_lengths)
    attention_mask = img_tokens.new_zeros(batch_size, max_seq_len, dtype=torch.bool)
    joint_hidden_states = img_tokens.new_zeros(batch_size, max_seq_len, module.config.hidden_size)
    for i, (encoder_seq_len, seq_len) in enumerate(zip(encoder_seq_lengths, seq_lengths)):
        attention_mask[i, :seq_len] = True
        joint_hidden_states[i, :encoder_seq_len] = text_hidden_states[i, :encoder_seq_len]
        joint_hidden_states[i, encoder_seq_len : encoder_seq_len + img_len] = img_tokens[i, :img_len]

    modulated_input = module.layers[0].norm1(joint_hidden_states, temb)[0]

    def run_transformer_blocks() -> tuple[torch.Tensor]:
        h = module._apply_transformer_layers(joint_hidden_states, attention_mask, rotary_emb, temb)
        return (h,)

    def postprocess(h: torch.Tensor) -> torch.Tensor:
        h = module.norm_out(h, temb)
        p = module.config.patch_size
        img_hidden_states = torch.stack(
            [
                h[i, encoder_seq_len : encoder_seq_len + img_len]
                for i, encoder_seq_len in enumerate(encoder_seq_lengths)
            ],
            dim=0,
        )
        return rearrange(
            img_hidden_states,
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=height // p,
            w=width // p,
            p1=p,
            p2=p,
        )

    extra_states = {}
    if teacache_branch is not None:
        extra_states["teacache_branch"] = teacache_branch

    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=joint_hidden_states,
        encoder_hidden_states=None,
        temb=temb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
        extra_states=extra_states,
    )


def extract_stable_audio_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    global_hidden_states: torch.Tensor | None = None,
    rotary_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_dict: bool = True,
    attention_mask: torch.Tensor | None = None,
    encoder_attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> CacheContext:
    """
    Extract cache context for Stable Audio DiT model.

    Architecture Notes:
        - Stable Audio uses standard LayerNorm
        - Timestep conditioning via global_hidden_states prepended to sequence
        - Single-stream model (cross-attention handled separately)
        - Input: [B, C, L] (C=in_channels) -> transpose -> [B, L, C] -> project -> [B, L, inner_dim]
        - Global states prepended: [B, 1+L, inner_dim]
    """
    if not hasattr(module, "transformer_blocks") or len(module.transformer_blocks) == 0:
        raise ValueError("Module must have transformer_blocks attribute with at least one block")

    # Cast inputs to match model weights dtype
    hidden_states = hidden_states.to(module.dtype)
    encoder_hidden_states = encoder_hidden_states.to(module.dtype)
    if global_hidden_states is not None:
        global_hidden_states = global_hidden_states.to(module.dtype)

    cross_attention_hidden_states = module.cross_attention_proj(encoder_hidden_states)
    global_hidden_states = module.global_proj(global_hidden_states)
    time_hidden_states = module.timestep_proj(module.time_proj(timestep.to(module.dtype)))

    # Combine global and time embeddings → [B, 1, inner_dim]
    temb = global_hidden_states + time_hidden_states.unsqueeze(1)

    hidden_states = module.preprocess_conv(hidden_states) + hidden_states
    hidden_states = hidden_states.transpose(1, 2)

    # Capture the original sequence length for safe post-processing slicing
    original_seq_len = hidden_states.shape[1]

    hidden_states = module.proj_in(hidden_states)
    hidden_states = torch.cat([temb, hidden_states], dim=1)

    # attention_mask is not used in the standard Stable Audio Open inference path.
    assert attention_mask is None, (
        "attention_mask is not supported in extract_stable_audio_context; expected None for Stable Audio Open."
    )

    # Stable Audio prepends the combined global+time embedding (`temb`) to the sequence.
    # Therefore, the standard LayerNorm applied here still captures the timestep signal
    # within the first token of the output, giving the cache discriminator the info it needs.
    first_block = module.transformer_blocks[0]
    modulated_input = first_block.norm1(hidden_states)

    def run_transformer_blocks() -> tuple[torch.Tensor]:
        """
        Execute all Stable Audio transformer blocks.

        Returns:
            Tuple containing only hidden_states (single-stream model).
            Format: (hidden_states,)
        """
        h = hidden_states
        for block in module.transformer_blocks:
            h = block(
                hidden_states=h,
                encoder_hidden_states=cross_attention_hidden_states,
                rotary_embedding=rotary_embedding,
                attention_mask=attention_mask,
                encoder_attention_mask=encoder_attention_mask,
            )
        return (h,)

    def postprocess(h: torch.Tensor) -> Any:
        """
        Apply Stable Audio-specific output postprocessing.

        Args:
            h: Hidden states from transformer blocks [B, 1+L, inner_dim]

        Returns:
            Transformer2DModelOutput or tuple based on return_dict
        """
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        h = module.proj_out(h)
        h = h.transpose(1, 2)[:, :, -original_seq_len:]
        output = module.postprocess_conv(h) + h
        if return_dict:
            return Transformer2DModelOutput(sample=output)
        return (output,)

    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=hidden_states,
        encoder_hidden_states=None,
        temb=temb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def extract_flux2_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    timestep: torch.LongTensor = None,
    img_ids: torch.Tensor = None,
    txt_ids: torch.Tensor = None,
    guidance: torch.Tensor | None = None,
    joint_attention_kwargs: dict[str, Any] | None = None,
    return_dict: bool = True,
    **kwargs: Any,
) -> CacheContext:
    """
    Extract cache context for Flux2Transformer2DModel.

    This is the ONLY Flux2-specific code needed for TeaCache support.
    It encapsulates preprocessing, modulated input extraction, transformer execution,
    and postprocessing logic.

    Args:
        module: Flux2Transformer2DModel instance
        hidden_states: Input hidden states tensor
        encoder_hidden_states: Text encoder outputs
        timestep: Current diffusion timestep
        img_ids: Image inputs for position embedding
        txt_ids: Text inputs for position embedding
        guidance: Optional guidance scale for CFG
        joint_attention_kwargs: Additional attention arguments
        return_dict: Whether to return a Transformer2DModelOutput instead of a plain tensor
        **kwargs: Additional keyword arguments ignored by this extractor

    Returns:
        CacheContext with all information needed for generic caching
    """

    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    if not hasattr(module, "transformer_blocks") or len(module.transformer_blocks) == 0:
        raise ValueError("Module must have transformer_blocks")

    # ============================================================================
    # PREPROCESSING (Flux2-specific)
    # ============================================================================
    num_txt_tokens = encoder_hidden_states.shape[1]

    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000

    temb = module.time_guidance_embed(timestep, guidance)

    double_stream_mod_img = module.double_stream_modulation_img(temb)
    double_stream_mod_txt = module.double_stream_modulation_txt(temb)
    single_stream_mod = module.single_stream_modulation(temb)[0]

    hidden_states = module.x_embedder(hidden_states)
    encoder_hidden_states = module.context_embedder(encoder_hidden_states)

    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]

    if current_omni_platform.is_npu():
        freqs_cos_image, freqs_sin_image = module.pos_embed(img_ids.cpu())
        image_rotary_emb = (freqs_cos_image.npu(), freqs_sin_image.npu())
        freqs_cos_text, freqs_sin_text = module.pos_embed(txt_ids.cpu())
        text_rotary_emb = (freqs_cos_text.npu(), freqs_sin_text.npu())
    else:
        image_rotary_emb = module.pos_embed(img_ids)
        text_rotary_emb = module.pos_embed(txt_ids)
    concat_rotary_emb = (
        torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
        torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
    )

    # ============================================================================
    # EXTRACT MODULATED INPUT (for cache decision)
    # ============================================================================
    block = module.transformer_blocks[0]
    (shift_msa, scale_msa, gate_msa), _ = double_stream_mod_img
    modulated_input = block.norm1(hidden_states)
    modulated_input = (1 + scale_msa) * modulated_input + shift_msa

    # ============================================================================
    # DEFINE TRANSFORMER EXECUTION (Flux2-specific)
    # ============================================================================
    def run_transformer_blocks():
        """Execute all Flux2 transformer blocks."""
        h = hidden_states
        e = encoder_hidden_states

        for transformer_block in module.transformer_blocks:
            e, h = transformer_block(
                hidden_states=h,
                encoder_hidden_states=e,
                temb_mod_params_img=double_stream_mod_img,
                temb_mod_params_txt=double_stream_mod_txt,
                image_rotary_emb=concat_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )
        h = torch.cat([e, h], dim=1)

        for single_transformer_block in module.single_transformer_blocks:
            h = single_transformer_block(
                hidden_states=h,
                encoder_hidden_states=None,
                temb_mod_params=single_stream_mod,
                image_rotary_emb=concat_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        h = h[:, num_txt_tokens:, ...]
        return (h,)

    # ============================================================================
    # DEFINE POSTPROCESSING
    # ============================================================================
    def postprocess(h):
        h = module.norm_out(h, temb)
        output = module.proj_out(h)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    # ============================================================================
    # RETURN CONTEXT
    # ============================================================================
    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        temb=temb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def extract_flux_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    pooled_projections: torch.Tensor,
    timestep: torch.LongTensor,
    img_ids: torch.Tensor,
    txt_ids: torch.Tensor,
    guidance: torch.Tensor | None = None,
    joint_attention_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CacheContext:
    """
    Extract cache context for FluxTransformer2DModel.

    This mirrors the standard FLUX.1 transformer forward path while exposing
    the first modulated image stream tensor as TeaCache's similarity signal.

    Args:
        module: FluxTransformer2DModel instance
        hidden_states: Input image hidden states tensor
        encoder_hidden_states: Text encoder outputs
        pooled_projections: Pooled text conditioning
        timestep: Current diffusion timestep
        img_ids: Image position IDs for RoPE
        txt_ids: Text position IDs for RoPE
        guidance: Optional guidance scale for guidance-distilled variants
        joint_attention_kwargs: Additional attention kwargs
        **kwargs: Additional keyword arguments

    Returns:
        CacheContext with all information needed for generic caching
    """
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    if not hasattr(module, "transformer_blocks") or len(module.transformer_blocks) == 0:
        raise ValueError("Module must have transformer_blocks")

    # ============================================================================
    # PREPROCESSING (Flux1-specific)
    # ============================================================================
    hidden_states = module.x_embedder(hidden_states)
    timestep = timestep.to(device=hidden_states.device, dtype=hidden_states.dtype) * 1000

    if guidance is not None:
        guidance = guidance.to(device=hidden_states.device, dtype=hidden_states.dtype) * 1000

    temb = (
        module.time_text_embed(timestep, pooled_projections)
        if guidance is None
        else module.time_text_embed(timestep, guidance, pooled_projections)
    )
    encoder_hidden_states = module.context_embedder(encoder_hidden_states)

    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    if img_ids.ndim == 3:
        img_ids = img_ids[0]

    ids = torch.cat((txt_ids, img_ids), dim=0)
    if current_omni_platform.is_npu():
        freqs_cos, freqs_sin = module.pos_embed(ids.cpu())
        image_rotary_emb = (freqs_cos.npu(), freqs_sin.npu())
    else:
        image_rotary_emb = module.pos_embed(ids)

    # ============================================================================
    # EXTRACT MODULATED INPUT (for cache decision)
    # ============================================================================
    first_block = module.transformer_blocks[0]
    modulated_input, *_ = first_block.norm1(hidden_states, emb=temb)

    # ============================================================================
    # DEFINE TRANSFORMER EXECUTION (Flux1-specific)
    # ============================================================================
    def run_transformer_blocks() -> tuple[torch.Tensor, torch.Tensor]:
        h = hidden_states
        e = encoder_hidden_states

        for block in module.transformer_blocks:
            e, h = block(
                hidden_states=h,
                encoder_hidden_states=e,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        for block in module.single_transformer_blocks:
            e, h = block(
                hidden_states=h,
                encoder_hidden_states=e,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        return (h, e)

    return_dict = kwargs.get("return_dict", True)

    # ============================================================================
    # DEFINE POSTPROCESSING
    # ============================================================================
    def postprocess(h: torch.Tensor) -> Any:
        h = module.norm_out(h, temb)
        output = module.proj_out(h)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    # ============================================================================
    # RETURN CONTEXT
    # ============================================================================
    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        temb=temb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def extract_sensenova_u1_context(
    module: nn.Module,
    input_ids: torch.Tensor | None = None,
    indexes: torch.Tensor | None = None,
    attention_mask: dict[str, torch.Tensor] | torch.Tensor | None = None,
    past_key_values: Any | None = None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    embed_only: bool = False,
    compute_logits: bool = True,
    exist_und: bool | None = None,
    exist_gen: bool | None = None,
    **kwargs: Any,
) -> CacheContext:
    """Extract cache context for SenseNovaU1ForCausalLM denoising forwards."""
    from vllm_omni.diffusion.models.sensenova_u1.sensenova_u1_transformer import (
        SenseNovaU1CausalLMOutput,
    )

    layer_kwargs = dict(kwargs)
    layer_kwargs.pop("cache_dit_skip", None)
    image_gen_indicators = layer_kwargs.pop("image_gen_indicators", None)
    if exist_und is None or exist_gen is None:
        exist_und = (~image_gen_indicators).any().item()
        exist_gen = image_gen_indicators.any().item()
    causal_mask_mapping = attention_mask

    first_layer = module.model.layers[0]
    modulated_input = first_layer.input_layernorm_mot_gen(inputs_embeds)

    def run_transformer_blocks():
        assert indexes is not None
        h = inputs_embeds
        position_embeddings = (
            module.model.rotary_emb(h, indexes[0].unsqueeze(0)),
            module.model.rotary_emb_hw(h, indexes[1].unsqueeze(0)),
            module.model.rotary_emb_hw(h, indexes[2].unsqueeze(0)),
        )
        for layer in module.model.layers:
            h = layer(
                h,
                image_gen_indicators=image_gen_indicators,
                exist_und=exist_und,
                exist_gen=exist_gen,
                indexes=indexes,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping,
                past_key_values=past_key_values,
                **layer_kwargs,
            )
        return (h,)

    def postprocess(h: torch.Tensor) -> SenseNovaU1CausalLMOutput:
        h = module.model.norm_mot_gen(h)

        logits = module.logits_processor(module.lm_head, h) if compute_logits else None
        return SenseNovaU1CausalLMOutput(
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=h,
        )

    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=inputs_embeds,
        encoder_hidden_states=None,
        temb=modulated_input,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def extract_minimax_h3_context(
    module: nn.Module,
    **kwargs: Any,
) -> CacheContext:
    """Extract cache context for MiniMaxH3DiTModel.

    Mirrors the packed multimodal forward in ``MiniMaxH3DiTModel.forward``:
    preprocessing via ``_embed``, cacheable ``blocks`` loop, and
    ``final_layer`` postprocessing with row selection and update masks.
    """
    from vllm_omni.diffusion.layers.indexed_modulation import indexed_scale_shift_
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        _FORWARD_SUPPORTED_KWARGS,
        MINIMAX_H3_ADALN_MODALITY_NUM,
        _required_kwarg,
    )

    if not hasattr(module, "blocks") or len(module.blocks) == 0:
        raise ValueError("Module must have blocks")

    unexpected = sorted(set(kwargs) - _FORWARD_SUPPORTED_KWARGS)
    if unexpected:
        raise TypeError(
            "MiniMaxH3DiTModel.forward received unexpected kwargs: "
            f"{unexpected}; supported kwargs: "
            f"{sorted(_FORWARD_SUPPORTED_KWARGS)}"
        )

    x = _required_kwarg(kwargs, "x")
    audio_x = _required_kwarg(kwargs, "audio_x")
    img_position_ids = _required_kwarg(kwargs, "img_position_ids")
    unique_timesteps = _required_kwarg(kwargs, "unique_timesteps")
    inverse_indices = _required_kwarg(kwargs, "inverse_indices").view(-1).to(torch.long)
    update_mask = _required_kwarg(kwargs, "update_mask")
    token_tags = _required_kwarg(kwargs, "token_tags").view(-1).to(torch.long)
    skip_mask_out_condition = bool(kwargs.get("skip_mask_out_condition", False))
    update_audio_mask = kwargs.get("update_audio_mask")

    text_selected = _required_kwarg(kwargs, "prompt_embeds")

    img_pos = module._pos_ids(_required_kwarg(kwargs, "img_pos_info"), "img_pos_info")
    audio_pos = module._pos_ids(_required_kwarg(kwargs, "audio_pos_info"), "audio_pos_info")
    text_pos = module._pos_ids(
        _required_kwarg(kwargs, "text_pos_info"),
        "text_pos_info",
    )
    infer_out_pos = module._pos_ids(
        _required_kwarg(kwargs, "img_pos_for_infer_output_info"),
        "img_pos_for_infer_output_info",
    )

    psp = _required_kwarg(kwargs, "packed_seq_params")
    cu_seqlens = module._psp_field(psp, "packed_seq_params", "cu_seqlens_q").to(torch.int32)
    max_seqlen = int(module._psp_field(psp, "packed_seq_params", "max_seqlen_q"))
    # Mirror forward()'s host-side scalar so the refiner sees the number of
    # packed requests without reading cu_seqlens off-device.
    num_requests = int(module._psp_optional(psp, "num_requests", 1))
    refiner_psp = _required_kwarg(kwargs, "refiner_packed_seq_params")
    refiner_cu = module._psp_field(refiner_psp, "refiner_packed_seq_params", "cu_seqlens_q").to(torch.int32)
    refiner_max = int(module._psp_field(refiner_psp, "refiner_packed_seq_params", "max_seqlen_q"))
    video_layout = kwargs.get("video_token_layout")

    if x.dim() != 3 or x.shape[0] != 1:
        raise ValueError(f"x must be [1, S, C], got {list(x.shape)}")
    seq_len = int(x.shape[1])
    if token_tags.shape[0] != seq_len:
        raise ValueError(f"token_tags must cover the full packed sequence ({seq_len}), got {token_tags.shape[0]}.")
    if inverse_indices.shape[0] != seq_len:
        raise ValueError(f"inverse_indices must be [{seq_len}], got {list(inverse_indices.shape)}")
    device = x.device
    local_span = module._rope_local_span(seq_len)
    local_start, local_len = local_span
    rope_table = kwargs.get("rope_table")
    if rope_table is None:
        rope_table = module.prepare_rope_table(
            img_position_ids,
            seq_len=seq_len,
        )
    else:
        module._validate_prepared_rope_table(
            rope_table,
            local_len=local_len,
            device=device,
        )

    decoder_input, t_emb = module._embed(
        x=x,
        audio_x=audio_x,
        text_embeddings_selected=text_selected,
        unique_timesteps=unique_timesteps.view(-1).to(device),
        img_pos=img_pos.to(device),
        audio_pos=audio_pos.to(device),
        text_pos=text_pos.to(device),
        refiner_cu_seqlens=refiner_cu.to(device),
        refiner_max_seqlen=refiner_max,
        num_requests=num_requests,
        seq_len=seq_len,
        device=device,
        local_span=local_span,
    )

    combined_indices = (inverse_indices * MINIMAX_H3_ADALN_MODALITY_NUM + token_tags.clamp(min=0)).to(device)
    inverse_indices = inverse_indices.to(device)
    cu_seqlens = cu_seqlens.to(device)

    # In strict SP, _embed already returns this rank's packed rows while
    # combined_indices still describes the full packed sequence. TeaCache uses
    # the first block's modulation as part of its rank-local cache state, so
    # the modulation indices must be sliced to the same local layout. Keep the
    # full indices below: local_sp_prepare owns the global-to-local conversion
    # for transformer-block inputs.
    state_combined_indices = combined_indices.narrow(0, local_start, local_len)
    if local_len == seq_len:
        state_combined_indices = combined_indices

    shift_msa, scale_msa, *_ = module.blocks[0].adaln_proj(t_emb)
    modulated_input = module.blocks[0].norm1(decoder_input)
    modulated_input = indexed_scale_shift_(
        modulated_input,
        shift_msa,
        scale_msa,
        state_combined_indices,
    )

    def synchronize_cache_decision(local_should_compute: bool) -> bool:
        if local_len == seq_len:
            return local_should_compute

        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        decision = torch.tensor(
            int(local_should_compute),
            dtype=torch.int32,
            device=device,
        )
        get_sp_group().all_reduce(decision, op=torch.distributed.ReduceOp.MAX)
        return bool(decision.item())

    def run_transformer_blocks() -> tuple[torch.Tensor, ...]:
        if local_len == seq_len:
            hidden, block_rope, block_combined = module.sp_prepare(
                decoder_input,
                rope_table,
                combined_indices,
            )
        else:
            hidden, block_rope, block_combined = module.local_sp_prepare(
                decoder_input,
                rope_table,
                combined_indices,
            )
        for block in module.blocks:
            hidden = block(
                hidden,
                t_emb=t_emb,
                combined_indices=block_combined,
                rope_table=block_rope,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                packed_total=seq_len,
                video_layout=video_layout,
            )
        # TeaCache stores residuals as block_output - decoder_input. Strict SP
        # must keep both tensors rank-local until postprocess projects local
        # rows to compact logits and gathers them exactly once.
        if local_len == seq_len:
            hidden = module.sp_gather(hidden)
        return (hidden,)

    def postprocess(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if local_len == seq_len:
            video_logits, audio_logits = module.final_layer(
                hidden,
                t_emb=t_emb,
                inverse_indices=inverse_indices,
            )
        else:
            local_inverse_indices = inverse_indices.narrow(
                0,
                local_start,
                local_len,
            )
            video_logits, audio_logits = module.final_layer(
                hidden,
                t_emb=t_emb,
                inverse_indices=local_inverse_indices,
            )
            compact_logits = torch.cat((video_logits, audio_logits), dim=-1)
            compact_logits = module.sp_gather(compact_logits)
            video_width = module.arch.latents_dim * math.prod(module.arch.patch_size)
            video_logits = compact_logits[..., :video_width]
            audio_logits = compact_logits[..., video_width:]
        video_logits = video_logits.index_select(0, infer_out_pos.to(device))
        audio_logits = audio_logits.index_select(0, audio_pos.to(device))
        if not skip_mask_out_condition:
            mask = update_mask.view(-1).to(device)
            if mask.shape[0] != video_logits.shape[0]:
                raise ValueError(f"update_mask length mismatch: {mask.shape[0]} != {video_logits.shape[0]}")
            video_logits = video_logits * mask.unsqueeze(-1)
            if update_audio_mask is not None:
                audio_logits = audio_logits * update_audio_mask.view(-1).unsqueeze(-1)
        return video_logits, audio_logits

    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=decoder_input,
        encoder_hidden_states=None,
        temb=t_emb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
        extra_states={
            "synchronize_cache_decision": synchronize_cache_decision,
        },
    )


def extract_cosmos3_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    text_ids: torch.Tensor,
    text_mask: torch.Tensor,
    video_shape: tuple[int, int, int],
    fps: float | None = None,
    action_latents: torch.Tensor | None = None,
    action_domain_ids: torch.Tensor | None = None,
    action_noisy_mask: torch.Tensor | None = None,
    action_start_frame_offset: int = 1,
    action_fps: float | None = None,
    sound_latents: torch.Tensor | None = None,
    noisy_frame_mask: torch.Tensor | None = None,
    control_latents: list[torch.Tensor] | tuple[torch.Tensor, ...] | torch.Tensor | None = None,
    control_weights: list[float] | tuple[float, ...] | torch.Tensor | None = None,
    transfer_share_vision_temporal_positions: bool = True,
    **kwargs: Any,
) -> CacheContext:
    """Build the shared cache execution context for Cosmos3's GEN pathway."""
    if "intermediate_tensors" in kwargs:
        # Only the pipeline-parallel driver passes this; the pipeline rejects
        # cache backends under PP at init, so this is a defensive backstop.
        raise NotImplementedError(
            "Cosmos3 TeaCache/SeaCache is not supported together with pipeline parallelism; disable one of them."
        )
    if kwargs:
        raise TypeError(f"Unexpected Cosmos3 transformer kwargs: {sorted(kwargs)}")

    prep = module._gen_preprocess(
        hidden_states,
        timestep,
        text_ids,
        text_mask,
        video_shape,
        fps=fps,
        action_latents=action_latents,
        action_domain_ids=action_domain_ids,
        action_noisy_mask=action_noisy_mask,
        action_start_frame_offset=action_start_frame_offset,
        action_fps=action_fps,
        sound_latents=sound_latents,
        noisy_frame_mask=noisy_frame_mask,
        control_latents=control_latents,
        control_weights=control_weights,
        transfer_share_vision_temporal_positions=transfer_share_vision_temporal_positions,
    )
    # Cache residuals stay rank-local: shard before the context and its
    # closures retain prep; postprocess gathers on both misses and hits.
    prep = module._shard_gen_prep(prep, defer_gather=True)

    def run_transformer_blocks() -> tuple[torch.Tensor, ...]:
        return (module._run_gen_stack(prep),)

    def postprocess(hidden: torch.Tensor) -> Any:
        return module._gen_postprocess(hidden, prep)

    return CacheContext(
        # SeaCache uses the separate inputs in extra_states for its decision.
        modulated_input=prep.hidden_gen,
        hidden_states=prep.hidden_gen,
        encoder_hidden_states=None,
        temb=prep.time_embed,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
        extra_states={
            # Controls are fully conditioned, separate vision items. They still
            # enter _gen_preprocess above, but not the SEA change indicator.
            # The target stays whole, including any clean I2V/V2V prefix frames.
            "sea_cache_latents": [hidden_states],
            "sea_cache_noisy_frame_mask": noisy_frame_mask,
        },
    )


def extract_cosmos3_multiview_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    text_ids: torch.Tensor,
    multiview_layout: "MultiviewLayout",
    packed_shapes: tuple[tuple[int, ...], ...],
    caption_lengths: tuple[int, ...],
    control_latents: list[torch.Tensor] | None = None,
    lidar_control_latents: torch.Tensor | None = None,
    noisy_frame_mask: torch.Tensor | None = None,
    rig_view_ids: torch.Tensor | None = None,
    lidar_condition_frames: int = 0,
) -> CacheContext:
    """Build the cache context for Cosmos3 multiview's packed camera/LiDAR pathway."""
    prep = module._packed_preprocess(
        hidden_states,
        timestep,
        text_ids,
        multiview_layout,
        packed_shapes,
        caption_lengths,
        control_latents=control_latents,
        lidar_control_latents=lidar_control_latents,
        noisy_frame_mask=noisy_frame_mask,
        rig_view_ids=rig_view_ids,
        lidar_condition_frames=lidar_condition_frames,
    )
    hidden, freqs_gen = module._packed_gen_inputs(prep)

    def run_transformer_blocks() -> tuple[torch.Tensor, ...]:
        return (module._run_packed_gen_layers(prep, hidden, freqs_gen, gather_output=False),)

    def postprocess(output: torch.Tensor) -> torch.Tensor:
        return module._packed_postprocess(output, prep, gather=True)

    camera_target = [
        latent
        for item, latent in zip(prep.items, prep.streams, strict=True)
        if not item.is_lidar and not item.is_control
    ]
    return CacheContext(
        modulated_input=hidden,
        hidden_states=hidden,
        encoder_hidden_states=None,
        temb=hidden,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
        extra_states={
            "sea_cache_latents": camera_target,
            "sea_cache_noisy_frame_mask": noisy_frame_mask,
        },
    )


# Registry for model-specific extractors
# Key: Transformer class name
# Value: extractor function with signature (module, *args, **kwargs) -> CacheContext
#
# Note: Use the transformer class name as specified in pipelines as TeaCache hooks operate
# on the transformer module and multiple pipelines can share the same transformer.
def extract_helios_context(
    module: nn.Module,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    indices_hidden_states: torch.Tensor | None = None,
    indices_latents_history_short: torch.Tensor | None = None,
    indices_latents_history_mid: torch.Tensor | None = None,
    indices_latents_history_long: torch.Tensor | None = None,
    latents_history_short: torch.Tensor | None = None,
    latents_history_mid: torch.Tensor | None = None,
    latents_history_long: torch.Tensor | None = None,
    return_dict: bool = True,
    attention_kwargs: dict[str, Any] | None = None,
    conditioning_cache: Any | None = None,
    conditioning_branch: str = "positive",
    **kwargs: Any,
) -> CacheContext:
    """Extract cache context for HeliosTransformer3DModel.

    Helios bundles several sequences into one forward: the long/mid/short
    history components plus the current chunk, and under Ulysses the local
    shard length depends on the split mode. The transformer therefore exposes
    ``prepare_forward_inputs`` / ``run_blocks`` / ``finalize_output`` and this
    extractor only wires them into the generic hook; no layout logic is
    duplicated here.
    """
    prep = module.prepare_forward_inputs(
        hidden_states=hidden_states,
        timestep=timestep,
        encoder_hidden_states=encoder_hidden_states,
        indices_hidden_states=indices_hidden_states,
        indices_latents_history_short=indices_latents_history_short,
        indices_latents_history_mid=indices_latents_history_mid,
        indices_latents_history_long=indices_latents_history_long,
        latents_history_short=latents_history_short,
        latents_history_mid=latents_history_mid,
        latents_history_long=latents_history_long,
        conditioning_cache=conditioning_cache,
        conditioning_branch=conditioning_branch,
    )

    # TeaCache compares the input block 0 actually sees, i.e. after the adaLN
    # modulation, not the raw latents.
    modulated_input = module.teacache_modulated_input(prep)
    device = modulated_input.device

    # A cached residual is only valid for the exact token layout it was
    # produced on. Helios changes that layout between chunks (history grows)
    # and between pyramid stages (spatial size shrinks), so a layout change
    # forces a full forward even when the L1 distance alone would skip.
    signature = (tuple(prep.hidden_states.shape), prep.original_context_length)
    previous_signature = getattr(module, "_teacache_layout_signature", None)
    layout_changed = previous_signature is not None and previous_signature != signature
    module._teacache_layout_signature = signature

    def synchronize_cache_decision(local_should_compute: bool) -> bool:
        force_compute = bool(local_should_compute) or layout_changed
        if not model_parallel_is_initialized():
            return force_compute
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        if get_sp_group().world_size <= 1:
            return force_compute
        # Any rank needing compute means every rank must run the blocks, or
        # the Ulysses collectives inside them deadlock.
        decision = torch.tensor(int(force_compute), dtype=torch.int32, device=device)
        get_sp_group().all_reduce(decision, op=torch.distributed.ReduceOp.MAX)
        return bool(decision.item())

    def run_transformer_blocks() -> tuple[torch.Tensor, ...]:
        return (module.run_blocks(prep),)

    def postprocess(hidden: torch.Tensor) -> Any:
        # Mirror the native forward return contract. finalize_output returns a
        # bare tensor, but callers index [0] (return_dict=False) or .sample
        # (return_dict=True); a bare tensor makes [0] return only the first
        # batch element (wrong for batch>1) and .sample raise. Wrap per
        # return_dict, on both cache hits and misses, exactly as a full forward.
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        out = module.finalize_output(prep, hidden)
        if return_dict:
            return Transformer2DModelOutput(sample=out)
        return (out,)

    return CacheContext(
        modulated_input=modulated_input,
        hidden_states=prep.hidden_states,
        encoder_hidden_states=None,
        temb=prep.temb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
        extra_states={
            "synchronize_cache_decision": synchronize_cache_decision,
            # Helios runs its unconditional pass outside CFGParallelMixin on the
            # zero-star and pyramid-stage-2 paths, so the branch name cannot be
            # read from ``module.cfg_branch`` there.
            "teacache_branch": conditioning_branch,
            # True when this call's token layout differs from the previous one.
            # The hook reads this before its modulated-input subtraction so a
            # layout change forces a full forward instead of subtracting
            # mismatched-shape tensors (e.g. history grown 12 -> 18 tokens).
            "layout_changed": layout_changed,
        },
    )


EXTRACTOR_REGISTRY: dict[str, Callable] = {
    "QwenImageTransformer2DModel": extract_qwen_context,
    "Bagel": extract_bagel_context,
    "Cosmos3EdgeVFMTransformer": extract_cosmos3_context,
    "Cosmos3VFMTransformer": extract_cosmos3_context,
    "Cosmos3MultiviewVFMTransformer": extract_cosmos3_multiview_context,
    "ZImageTransformer2DModel": extract_zimage_context,
    "MingImageTransformer2DModel": extract_ming_image_context,
    "Flux2Klein": extract_flux2_klein_context,
    "StableAudioDiTModel": extract_stable_audio_context,
    "Flux2Transformer2DModel": extract_flux2_context,
    "LongCatImageTransformer2DModel": extract_longcat_context,
    "MammothModa2Transformer2DModel": extract_mammoth_moda2_context,
    "FluxTransformer2DModel": extract_flux_context,
    "SenseNovaU1ForCausalLM": extract_sensenova_u1_context,
    "MiniMaxH3DiTModel": extract_minimax_h3_context,
    "HeliosTransformer3DModel": extract_helios_context,
    # Future models:
    # "CogVideoXTransformer3DModel": extract_cogvideox_context,
}


def register_extractor(transformer_cls_name: str, extractor_fn: Callable) -> None:
    """
    Register a new extractor function for a model type.

    This allows extending TeaCache support to new models without modifying
    the core TeaCache code.

    Args:
        transformer_cls_name: Transformer model type identifier (class name or type string)
        extractor_fn: Function with signature (module, *args, **kwargs) -> CacheContext

    Example:
        >>> def extract_flux_context(module, hidden_states, timestep, guidance=None, **kwargs):
        ...     # Preprocessing
        ...     temb = module.time_text_embed(timestep, guidance)
        ...     # Extract modulated input
        ...     modulated = module.transformer_blocks[0].norm1(hidden_states, emb=temb)
        ...     # Define execution
        ...     def run_blocks():
        ...         h = hidden_states
        ...         for block in module.transformer_blocks:
        ...             h = block(h, temb=temb)
        ...         return (h,)
        ...     # Define postprocessing
        ...     def postprocess(h):
        ...         return module.proj_out(module.norm_out(h, temb))
        ...     # Return context
        ...     return CacheContext(modulated, hidden_states, None, temb, run_blocks, postprocess)
        >>> register_extractor("FluxTransformer2DModel", extract_flux_context)
    """
    EXTRACTOR_REGISTRY[transformer_cls_name] = extractor_fn


def get_extractor(transformer_type: str | type) -> Callable:
    """
    Get extractor function for given transformer class.

    String lookups match an exact registered name. Type lookups also check base
    classes so runtime wrappers such as FSDP retain the underlying model extractor.

    Args:
        transformer_type: Transformer class name or runtime type.

    Returns:
        Extractor function with signature (module, *args, **kwargs) -> CacheContext

    Raises:
        ValueError: If model type not found in registry

    Example:
        >>> # Get extractor for QwenImageTransformer2DModel
        >>> extractor = get_extractor("QwenImageTransformer2DModel")
        >>> ctx = extractor(transformer, hidden_states, encoder_hidden_states, timestep, ...)
    """
    candidate_names: tuple[str, ...]
    if isinstance(transformer_type, str):
        candidate_names = (transformer_type,)
    else:
        candidate_names = tuple(candidate.__name__ for candidate in transformer_type.__mro__)
    for candidate_name in candidate_names:
        if candidate_name in EXTRACTOR_REGISTRY:
            return EXTRACTOR_REGISTRY[candidate_name]

    available_types = list(EXTRACTOR_REGISTRY.keys())
    raise ValueError(
        f"Unknown model type: '{transformer_type}'. "
        f"Available types: {available_types}\n"
        f"To add support for a new model, use register_extractor() or add to EXTRACTOR_REGISTRY."
    )
