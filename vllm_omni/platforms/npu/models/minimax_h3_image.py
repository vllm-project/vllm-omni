# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU H3 image VAE graphs, eager tile batching, and native pure-BF16 ViT ops."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from itertools import groupby
from types import MethodType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn
from vllm.logger import init_logger

from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch


logger = init_logger(__name__)

_ACL_FORMAT_FRACTAL_NZ = 29
_MAX_ROPE_CACHE_ENTRIES = 16
_VALID_DECODER_TILE_BATCHES = (1, 2, 4, 8, 16, 32, 64)
_VALID_ENCODER_TILE_BATCHES = (1, 2, 4, 8, 16)


@contextmanager
def _npu_runtime_settings(*, disable_internal_format: bool, disable_jit_compile: bool) -> Iterator[None]:
    """Restore effective process settings after forward, including setup failures.

    TorchNPU's internal-format property is write-only. Its native option getter
    returns an empty value for the default (enabled). JIT's public getter resolves
    the effective device-dependent default. Avoid redundant JIT writes, which
    synchronize the device even when the mode is unchanged.
    """
    with ExitStack() as restore:
        if disable_internal_format:
            import torch_npu

            previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
            if previous:
                restore.callback(setattr, torch.npu.config, "allow_internal_format", previous)
                torch.npu.config.allow_internal_format = False
        if disable_jit_compile and not torch.npu.is_jit_compile_false():
            restore.callback(torch.npu.set_compile_mode, jit_compile=True)
            torch.npu.set_compile_mode(jit_compile=False)
        yield


def _is_npu_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu"


def _has_forward_hooks(*modules: nn.Module | None) -> bool:
    """Whether calling any module would run local or global forward hooks."""
    if nn.modules.module._global_forward_pre_hooks or nn.modules.module._global_forward_hooks:
        return True
    return any(m is not None and (m._forward_pre_hooks or m._forward_hooks) for m in modules)


def _run_batched_tiles(
    tiles: list[torch.Tensor],
    batch_size: int,
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
) -> list[torch.Tensor]:
    """Batch contiguous same-shape single-image tiles while preserving order.

    Grouping by ``(shape, dtype, device)`` ensures non-uniform edge tiles never
    force interior tiles back to single-tile execution.
    """
    if not tiles:
        return []
    outputs: list[torch.Tensor] = []
    for _, group in groupby(tiles, key=lambda tile: (tile.shape, tile.dtype, tile.device)):
        run = list(group)
        if run[0].shape[0] != 1 or not _is_npu_tensor(run[0]) or len(run) == 1:
            outputs.extend(decode_fn(tile) for tile in run)
            continue
        for start in range(0, len(run), batch_size):
            chunk = run[start : start + batch_size]
            if len(chunk) == 1:
                outputs.append(decode_fn(chunk[0]))
            else:
                packed = torch.cat(chunk, dim=0)
                outputs.extend(decode_fn(packed).split(1, dim=0))
    return outputs


def _npu_fp32_rms_norm(norm: nn.RMSNorm, x: torch.Tensor) -> torch.Tensor:
    """Run ViT RMSNorm in FP32 via Ascend native ``npu_rms_norm``."""
    if not _is_npu_tensor(x) or _has_forward_hooks(norm):
        return norm(x.float()).to(x.dtype)
    import torch_npu

    eps = float(norm.eps) if norm.eps is not None else float(torch.finfo(torch.float32).eps)
    with torch.autocast(device_type=x.device.type, enabled=False):
        weight = norm.weight
        if weight is None:
            weight = getattr(norm, "_h3_npu_unit_gamma", None)
            if weight is None or weight.device != x.device or weight.numel() != x.shape[-1]:
                weight = torch.ones(x.shape[-1], device=x.device, dtype=torch.float32)
                norm._h3_npu_unit_gamma = weight
        return torch_npu.npu_rms_norm(x.float().contiguous(), weight.float(), epsilon=eps)[0].to(x.dtype)


def _npu_apply_rope_2d(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split 2D RoPE prefix via ``try_rotary_npu`` with native fallback."""
    from vllm_omni.diffusion.models.minimax_h3.image_vae import _apply_rope
    from vllm_omni.diffusion.models.minimax_h3.ops.vae.qk_norm_rope import try_rotary_npu

    rotated = try_rotary_npu(t, (cos, sin))
    if rotated is not None:
        return rotated
    return _apply_rope(t, cos, sin)


def _npu_vit_attention_forward(
    self: nn.Module,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Native pure-BF16/FP16 BSND attention + fused Q/K RMSNorm & RoPE on NPU."""
    if not _is_npu_tensor(x):
        return type(self).forward(self, x, rope)
    batch, seq, _ = x.shape
    qkv = self.to_qkv(x).view(batch, seq, self.heads, 3 * self.dim_head)
    q, k, v = torch.chunk(qkv, 3, dim=-1)
    q = _npu_apply_rope_2d(_npu_fp32_rms_norm(self.norm_q, q), *rope)
    k = _npu_apply_rope_2d(_npu_fp32_rms_norm(self.norm_k, k), *rope)

    out: torch.Tensor | None = None
    if q.dtype in (torch.bfloat16, torch.float16) and not getattr(self, "_h3_npu_fa_disabled", False):
        import torch_npu

        fusion_attn = getattr(torch_npu, "npu_fusion_attention", None)
        if callable(fusion_attn):
            capturing = NPUExactGraphRunner._stream_is_capturing()
            try:
                out = fusion_attn(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    self.heads,
                    "BSND",
                    scale=float(self.dim_head**-0.5),
                    pre_tockens=2147483647,
                    next_tockens=2147483647,
                )[0]
            except torch.OutOfMemoryError:
                raise
            except (AttributeError, TypeError, NotImplementedError, RuntimeError, ValueError) as exc:
                if capturing or "out of memory" in str(exc).lower():
                    raise
                logger.warning(
                    "MiniMax H3 image VAE NPU fusion attention failed (%s); falling back to SDPA",
                    exc,
                )
                self._h3_npu_fa_disabled = True
                out = None

    if out is None:
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    return self.to_out(out.reshape(batch, seq, -1))


def _npu_vit_ff_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Use Ascend native ``torch_npu.npu_swiglu`` on packed gate/up projections."""
    if not _is_npu_tensor(x):
        return type(self).forward(self, x)
    import torch_npu

    swiglu = getattr(torch_npu, "npu_swiglu", None)
    if callable(swiglu):
        return self.w2(swiglu(self.w1(x), dim=-1))
    return type(self).forward(self, x)


def _npu_vit_block_forward(
    self: nn.Module,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    if not _is_npu_tensor(x):
        return type(self).forward(self, x, rope)
    x = x + self.attn(_npu_fp32_rms_norm(self.norm1, x), rope) * self.scale1
    return x + self.ff(_npu_fp32_rms_norm(self.norm2, x)) * self.scale2


def _run_npu_decoder_tokens(
    decoder: nn.Module,
    tokens: torch.Tensor,
    *,
    batch: int,
    height: int,
    width: int,
    x_device: torch.device,
    x_dtype: torch.dtype,
) -> torch.Tensor:
    from vllm_omni.diffusion.models.minimax_h3.image_vae import _token_ids_2d

    hidden = decoder._linear_no_autocast(decoder.x_embedder, tokens, tokens.dtype)
    num_patches = hidden.shape[1]
    suffix = [decoder.register_tokens.expand(batch, -1, -1), torch.zeros_like(hidden[:, :1])]
    hidden = torch.cat([hidden, *suffix], dim=1)
    rope_dtype = torch.get_autocast_dtype(x_device.type) if torch.is_autocast_enabled(x_device.type) else hidden.dtype
    inv_freq = decoder.pos_embed.inv_freq
    rope_key = (
        height,
        width,
        x_device,
        x_dtype,
        rope_dtype,
        hidden.shape[1] - num_patches,
        inv_freq.data_ptr(),
        None if inv_freq.is_inference() else inv_freq._version,
    )
    cache = getattr(decoder, "_h3_npu_rope_cache", None)
    if cache is None:
        cache = {}
        decoder._h3_npu_rope_cache = cache
    cached = cache.get(rope_key)
    if cached is not None and cached[0] is inv_freq and not _has_forward_hooks(decoder.pos_embed):
        rope = cached[1]
    else:
        ids = _token_ids_2d(height, width, x_device, x_dtype)
        ids = torch.cat([ids, ids.new_zeros(1, hidden.shape[1] - num_patches, 2)], dim=1)
        cos, sin = decoder.pos_embed(ids)
        rope = (cos.to(rope_dtype), sin.to(rope_dtype))
        if not NPUExactGraphRunner._stream_is_capturing() and len(cache) < _MAX_ROPE_CACHE_ENTRIES:
            cache[rope_key] = (inv_freq, rope)
    for block in decoder.transformer_blocks:
        hidden = block(hidden, rope)
    hidden = decoder.norm_out(hidden)
    out = decoder._linear_no_autocast(decoder.proj_out, hidden, hidden.dtype)[:, :num_patches]
    patch = decoder.patch_size
    out = out.view(batch, height, width, -1, patch, patch).permute(0, 3, 1, 4, 2, 5)
    return out.reshape(batch, -1, height * patch, width * patch)


def _make_npu_decoder_forward(original_forward):
    def forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if not _is_npu_tensor(x):
            return original_forward(x)
        batch, _, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        return _run_npu_decoder_tokens(
            self,
            tokens,
            batch=batch,
            height=height,
            width=width,
            x_device=x.device,
            x_dtype=x.dtype,
        )

    return forward


def _is_pointwise_conv2d(module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Conv2d)
        and module.kernel_size == (1, 1)
        and module.stride == (1, 1)
        and module.padding == (0, 0)
        and module.dilation == (1, 1)
        and module.groups == 1
    )


def _install_npu_vae_fused_ops(vae: nn.Module) -> bool:
    """Install instance-scoped pure-BF16 Ascend NPU operators on a 2D ViT VAE."""
    if getattr(vae, "_h3_npu_fused_ops_installed", False):
        return True
    from vllm_omni.diffusion.models.minimax_h3.image_vae import _ViT2dDecoder

    decoder = getattr(vae, "decoder", None)
    if not isinstance(decoder, _ViT2dDecoder):
        return False
    blocks = decoder.transformer_blocks
    if not blocks:
        return False

    for block in blocks:
        block.attn.forward = MethodType(_npu_vit_attention_forward, block.attn)
        block.ff.forward = MethodType(_npu_vit_ff_forward, block.ff)
        block.forward = MethodType(_npu_vit_block_forward, block)
    decoder.forward = MethodType(_make_npu_decoder_forward(decoder.forward), decoder)
    decoder._h3_npu_rope_cache = {}
    vae._h3_npu_fused_ops_installed = True
    return True


def _make_fused_decode_tile(vae: nn.Module, original_tile):
    """Replace 1x1 ``post_quant_conv`` Conv2d with exact ``F.linear`` on NHWC."""

    def fused_decode_tile(z: torch.Tensor) -> torch.Tensor:
        conv = getattr(vae, "post_quant_conv", None)
        decoder = getattr(vae, "decoder", None)
        if (
            not _is_npu_tensor(z)
            or not _is_pointwise_conv2d(conv)
            or decoder is None
            or _has_forward_hooks(conv, decoder)
        ):
            return original_tile(z)
        x = z.squeeze(2)
        weight = conv.weight
        bias = conv.bias
        x_nhwc = x.permute(0, 2, 3, 1)
        if x_nhwc.dtype != weight.dtype:
            x_nhwc = x_nhwc.to(weight.dtype)
        bias_cast = None if bias is None else (bias if bias.dtype == weight.dtype else bias.to(weight.dtype))
        y_nhwc = F.linear(x_nhwc, weight[:, :, 0, 0], bias_cast)
        batch, height, width, _ = y_nhwc.shape
        return _run_npu_decoder_tokens(
            decoder,
            y_nhwc.reshape(batch, height * width, -1),
            batch=batch,
            height=height,
            width=width,
            x_device=y_nhwc.device,
            x_dtype=y_nhwc.dtype,
        ).unsqueeze(2)

    return fused_decode_tile


def _maybe_convert_decoder_weights_nz(vae: nn.Module) -> int:
    """Convert eligible BF16 ViT decoder linear weights to lossless FRACTAL_NZ."""
    decoder = getattr(vae, "decoder", None)
    blocks = getattr(decoder, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList) or not blocks:
        return 0
    weights: list[torch.Tensor] = []
    for block in blocks:
        attn = getattr(block, "attn", None)
        ff = getattr(block, "ff", None)
        for layer in (
            getattr(attn, "to_qkv", None),
            getattr(attn, "to_out", None),
            getattr(ff, "w1", None),
            getattr(ff, "w2", None),
        ):
            if (
                isinstance(layer, nn.Linear)
                and layer.weight is not None
                and _is_npu_tensor(layer.weight)
                and layer.weight.dtype == torch.bfloat16
                and layer.weight.ndim == 2
            ):
                weights.append(layer.weight)
    if not weights:
        return 0
    import torch_npu

    c_mod = getattr(torch_npu, "_C", None)
    get_opt = getattr(c_mod, "_npu_getOption", None)
    if callable(get_opt) and get_opt("ALLOW_INTERNAL_FORMAT") == b"disable":
        logger.warning(
            "MiniMax H3 image VAE NZ weights requested, but ALLOW_INTERNAL_FORMAT is disabled; skipping conversion"
        )
        return 0
    converted = 0
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    with torch.no_grad():
        for weight in weights:
            if callable(get_fmt) and get_fmt(weight) == _ACL_FORMAT_FRACTAL_NZ:
                continue
            weight.data = torch_npu.npu_format_cast(weight.detach(), _ACL_FORMAT_FRACTAL_NZ)
            converted += 1
    if converted:
        logger.info("MiniMax H3 image VAE NZ weights: converted %d BF16 linear weights", converted)
    return converted


def apply_minimax_h3_image_graphs(model: nn.Module, od_config: OmniDiffusionConfig) -> None:
    """Validate H3 NPU VAE acceleration and install scoped runtime controls.

    Implicit graphs fall back to eager VAE when the runtime is incompatible;
    explicit graph enablement fails before model or process state is modified.
    Eager tile batching (``npu_vae_tile_batch > 1``) and pure-BF16 Ascend NPU
    2D-ViT operators (``npu_vae_fused_ops=True``) work independently of graph
    capture, including under ``--enforce-eager`` and ``TASK_QUEUE_ENABLE=2``.
    Approximate precision, batching, fused ops, and lossless FRACTAL_NZ layout
    are opt-in. Other pipelines are unchanged.
    """
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

    if not isinstance(model, MiniMaxH3ImagePipeline):
        return
    additional = od_config.additional_config or {}
    deterministic = additional.get("npu_deterministic", True)
    if type(deterministic) is not bool:
        raise ValueError("npu_deterministic must be a bool")
    enabled = additional.get("npu_vae_tile_graph", True)
    if type(enabled) is not bool:
        raise ValueError("npu_vae_tile_graph must be a bool")
    disable_internal_format = additional.get("npu_disable_internal_format", False)
    if type(disable_internal_format) is not bool:
        raise ValueError("npu_disable_internal_format must be a bool")
    disable_jit_compile = additional.get("npu_disable_jit_compile", False)
    if type(disable_jit_compile) is not bool:
        raise ValueError("npu_disable_jit_compile must be a bool")
    fused_ops = additional.get("npu_vae_fused_ops", False)
    if type(fused_ops) is not bool:
        raise ValueError("npu_vae_fused_ops must be a bool")
    bf16_nz = additional.get("npu_vae_bf16_nz", False)
    if type(bf16_nz) is not bool:
        raise ValueError("npu_vae_bf16_nz must be a bool")

    enabled = enabled and not od_config.enforce_eager and od_config.enable_cuda_graph_decode
    if enabled:
        reason = None
        if os.environ.get("TASK_QUEUE_ENABLE") == "2":
            reason = "TASK_QUEUE_ENABLE=2; set TASK_QUEUE_ENABLE=1 or 0 before starting the worker"
        elif os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
            reason = "ASCEND_LAUNCH_BLOCKING=1; unset it or set it to 0 before starting the worker"
        elif not NPUExactGraphRunner.is_supported():
            reason = "missing NPUGraph support"
        if reason is not None:
            if additional.get("npu_vae_tile_graph") is True:
                raise ValueError(f"npu_vae_tile_graph cannot be enabled: {reason}; or set npu_vae_tile_graph=false")
            logger.warning("MiniMax H3 image VAE graphs disabled: %s. Falling back to eager VAE execution.", reason)
            enabled = False

    # Finish validation before installing any wrapper or changing runtime state.
    encoder_precision = additional.get("npu_vae_encoder_precision", "fp32")
    encoder_batch = additional.get("npu_vae_encoder_batch", 1)
    stream_count = additional.get("npu_vae_tile_streams", 1)
    batch_size = additional.get("npu_vae_tile_batch", 1)
    if type(batch_size) is not int or batch_size not in _VALID_DECODER_TILE_BATCHES:
        raise ValueError("npu_vae_tile_batch must be 1, 2, 4, 8, 16, 32, or 64")
    if type(stream_count) is not int or not 1 <= stream_count <= 8:
        raise ValueError("npu_vae_tile_streams must be an integer in [1, 8]")
    if batch_size > 1 and stream_count > 1:
        raise ValueError("VAE tile batching and multiple streams must be evaluated independently")
    if enabled:
        if encoder_precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("npu_vae_encoder_precision must be fp32, fp16, or bf16")
        if type(encoder_batch) is not int or encoder_batch not in _VALID_ENCODER_TILE_BATCHES:
            raise ValueError("npu_vae_encoder_batch must be 1, 2, 4, 8, or 16")
        if encoder_batch > 1 and encoder_precision == "fp32":
            raise ValueError("Batched VAE encoder currently requires reduced precision")
    if bf16_nz and (enabled or disable_internal_format):
        raise ValueError(
            "npu_vae_bf16_nz requires internal format enabled; disable npu_vae_tile_graph and "
            "npu_disable_internal_format before enabling npu_vae_bf16_nz"
        )

    if deterministic or enabled or disable_internal_format or disable_jit_compile:
        original_forward = model.forward

        def runtime_forward(module: nn.Module, request: DiffusionRequestBatch) -> DiffusionOutput:
            # Inline engines share the caller's process. Setup never changes
            # global settings, and forward restores them even on exceptions.
            with ExitStack() as restore:
                if deterministic:
                    previous = torch.are_deterministic_algorithms_enabled()
                    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
                    restore.callback(torch.use_deterministic_algorithms, previous, warn_only=warn_only)
                    torch.use_deterministic_algorithms(True)
                with _npu_runtime_settings(
                    disable_internal_format=enabled or disable_internal_format,
                    disable_jit_compile=enabled or disable_jit_compile,
                ):
                    return original_forward(request)

        model.forward = MethodType(runtime_forward, model)

    vae = model.vae
    if not (enabled or batch_size > 1 or fused_ops or bf16_nz):
        return

    if getattr(vae, "_h3_npu_tile_graph_installed", False):
        return

    original_tile = vae._decode_tile
    original_prepare = vae.prepare_decoder_weights
    if fused_ops:
        if _install_npu_vae_fused_ops(vae):
            tile_compute = _make_fused_decode_tile(vae, original_tile)
        else:
            logger.warning("MiniMax H3 image VAE fused ops requested, but decoder is incompatible; using native VAE")
            tile_compute = original_tile
    else:
        tile_compute = original_tile

    if not enabled:
        if bf16_nz:

            def prepare_eager(module, dtype=torch.bfloat16):
                original_prepare(dtype)
                if dtype == torch.bfloat16:
                    _maybe_convert_decoder_weights_nz(module)

            vae.prepare_decoder_weights = MethodType(prepare_eager, vae)

        if batch_size > 1 or tile_compute is not original_tile:

            def decode_tile_eager(module, z):
                return tile_compute(z)

            if batch_size > 1:

                def map_tiles_eager(tiles):
                    return _run_batched_tiles(tiles, batch_size, tile_compute)

                setattr(decode_tile_eager, "map", map_tiles_eager)
            vae._decode_tile = MethodType(decode_tile_eager, vae)
        vae._h3_npu_tile_graph_installed = True
        return

    if encoder_precision != "fp32":
        encoder_dtype = torch.float16 if encoder_precision == "fp16" else torch.bfloat16
        encoder_runner = None
        encoder_signature = None
        original_encode = vae._encode_moments

        def encode_moments(module, pixels):
            nonlocal encoder_runner, encoder_signature
            if not _is_npu_tensor(pixels):
                return original_encode(pixels)
            signature = tuple(
                (value.data_ptr(), value.dtype, value.device)
                for component in (module.encoder, module.quant_conv)
                for value in (*component.parameters(), *component.buffers())
            )
            if signature != encoder_signature:
                encoder_runner = NPUExactGraphRunner(max_graphs=8, component_name="MiniMax H3 image VAE encoder")
                encoder_signature = signature
            assert encoder_runner is not None
            # Weight casts must be graph-owned, not borrowed from an autocast
            # cache whose lifetime ends when this call returns.
            with torch.autocast(device_type="npu", dtype=encoder_dtype, cache_enabled=False):
                return encoder_runner.run("encode", (pixels,), (), lambda value: (original_encode(value),))[0]

        def map_encode_tiles(tiles):
            if not tiles:
                return []
            if any(tile.shape[0] != 1 or tile.shape[1:] != tiles[0].shape[1:] for tile in tiles):
                return [encode_moments(vae, tile) for tile in tiles]
            outputs = []
            for start in range(0, len(tiles), encoder_batch):
                packed = torch.cat(tiles[start : start + encoder_batch], dim=0)
                outputs.extend(encode_moments(vae, packed).split(1, dim=0))
            return outputs

        if encoder_batch > 1:
            setattr(encode_moments, "map", map_encode_tiles)
        vae._encode_moments = MethodType(encode_moments, vae)

    runner = None
    streams_runner = None
    weight_signature = None

    def prepare(module, dtype=torch.bfloat16):
        nonlocal runner, streams_runner, weight_signature
        original_prepare(dtype)
        # Casting or moving weights invalidates the addresses captured by a graph.
        signature = tuple(
            (value.data_ptr(), value.dtype, value.device)
            for component in (module.post_quant_conv, module.decoder)
            for value in (*component.parameters(), *component.buffers())
        )
        if signature != weight_signature:
            runner = None
            streams_runner = None
            rope_cache = getattr(module.decoder, "_h3_npu_rope_cache", None)
            if isinstance(rope_cache, dict):
                rope_cache.clear()
            weight_signature = signature

    def decode_tile(module, z):
        nonlocal runner
        if not _is_npu_tensor(z):
            return tile_compute(z)
        if runner is None:
            runner = NPUExactGraphRunner(
                max_graphs=4,
                component_name="MiniMax H3 image VAE tile",
                disable_config_hint="set npu_vae_tile_graph=false",
            )
        return runner.run("decode", (z,), (), lambda value: (tile_compute(value),))[0]

    def map_tiles(tiles):
        nonlocal streams_runner, runner
        if not tiles:
            return []
        if not _is_npu_tensor(tiles[0]):
            return [tile_compute(tile) for tile in tiles]
        if batch_size > 1:
            if runner is None:
                runner = NPUExactGraphRunner(
                    max_graphs=8,
                    component_name="MiniMax H3 batched VAE tiles",
                    disable_config_hint="set npu_vae_tile_batch=1",
                )

            def run_graph_batch(batch_tensor: torch.Tensor) -> torch.Tensor:
                return runner.run("decode_batch", (batch_tensor,), (), lambda value: (tile_compute(value),))[0]

            return _run_batched_tiles(tiles, batch_size, run_graph_batch)
        if streams_runner is None:
            streams_runner = _NPUTileGraphs(tile_compute, autocast_dtype=torch.bfloat16)
            streams_runner.replicas = stream_count
        return streams_runner.map(tiles)

    if stream_count > 1 or batch_size > 1:
        setattr(decode_tile, "map", map_tiles)
    vae.prepare_decoder_weights = MethodType(prepare, vae)
    vae._decode_tile = MethodType(decode_tile, vae)
    vae._h3_npu_tile_graph_installed = True


class _NPUTileGraphs:
    """NPU graphs of ``fn`` per tile input shape, replayed on parallel streams.

    Each graph replays ``fn``'s eager single-tile kernels. One tile leaves most
    of the NPU idle, so ``map`` spreads tiles round-robin over ``replicas``
    independent graphs (own buffers and stream); every tile still runs the
    same kernels, so the outputs are unchanged.
    """

    max_shapes = 4
    replicas = 4

    def __init__(self, fn, *, autocast_dtype: torch.dtype) -> None:
        self.failed = False
        self.fn = fn
        self.autocast_dtype = autocast_dtype
        self.entries: dict[tuple, list[tuple[torch.npu.NPUGraph, torch.Tensor, torch.Tensor, torch.npu.Stream]]] = {}

    def _capture(self, z: torch.Tensor):
        static_in = z.clone()
        stream = torch.npu.Stream(device=z.device)
        stream.wait_stream(torch.npu.current_stream(z.device))
        with torch.npu.stream(stream), torch.autocast(z.device.type, dtype=self.autocast_dtype):
            # Warm up outside the graph (lazy allocations, kernel selection).
            for _ in range(2):
                self.fn(static_in)
        torch.npu.current_stream(z.device).wait_stream(stream)
        graph = torch.npu.NPUGraph()
        # Each replica owns its capture stream, workspace and static buffers.
        with torch.npu.graph(graph, stream=stream), torch.autocast(z.device.type, dtype=self.autocast_dtype):
            static_out = self.fn(static_in)
        return graph, static_in, static_out, stream

    def _replicas(self, z: torch.Tensor, count: int):
        key = (tuple(z.shape), z.dtype, z.device)
        entries = self.entries.get(key)
        if entries is None:
            if len(self.entries) >= self.max_shapes:
                return None
            entries = self.entries[key] = []
        while len(entries) < count:
            try:
                entries.append(self._capture(z))
            except Exception:
                self.failed = True
                raise
        return entries

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        return self.map([z])[0]

    def map(self, tiles: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.failed:
            raise RuntimeError("NPU tile capture failed; restart the stage process")
        if not tiles:
            return []
        if any(tile.shape != tiles[0].shape for tile in tiles):
            return [self.map([tile])[0] for tile in tiles]
        entries = self._replicas(tiles[0], min(self.replicas, len(tiles)))
        if entries is None:
            return [self.fn(tile) for tile in tiles]
        current = torch.npu.current_stream(tiles[0].device)
        for *_, stream in entries:
            stream.wait_stream(current)
        outputs = []
        for index, tile in enumerate(tiles):
            graph, static_in, static_out, stream = entries[index % len(entries)]
            with torch.npu.stream(stream):
                # Stage input and clone output before this replica is reused.
                static_in.copy_(tile)
                graph.replay()
                output = static_out.clone()
            # The consumer stream reads the output after the replica's stream.
            output.record_stream(current)
            outputs.append(output)
        for *_, stream in entries:
            current.wait_stream(stream)
        return outputs
