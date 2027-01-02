# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight placement and checkpoint policy for the MAGI-2 DiT.

The head axis is private to each SP (and TP) rank. The corresponding banks
must never be combined by a second weight exchange over that group.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.component_staging import execution_offload_facts
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.component_staging import OffloadPlan
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.lora.capability import MergedLoRASpec
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig

    from .configuration import Magi2Config
    from .modeling import Magi2Transformer

logger = init_logger(__name__)

MX_DESCRIPTION = "quant_model_description.json"
MX_INDEX = "quant_model_weights.safetensors.index.json"
_MX_TYPES = {4: "W4A4_MXFP4", 8: "W8A8_MXFP8"}


def _flashinfer_quantization(config: object | None) -> str | None:
    """Match vLLM online MoE specs, leaving the existing diffusion FP8 path unchanged."""
    if config is None:
        return None
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

    from vllm_omni.quantization.fp8_config import DiffusionFp8Config

    if not isinstance(config, OnlineQuantizationConfig) or isinstance(config, DiffusionFp8Config):
        return None
    # Compare the full specification so linear, targets, ignore and activation
    # overrides cannot silently change scope or be dropped by the packer.
    for scheme, precision in (("fp8_per_channel", "fp8"), ("mxfp8", "mxfp8"), ("nvfp4_per_token", "nvfp4")):
        if config.args == QuantizationConfigArgs(moe=scheme):
            return precision
    raise ValueError("MAGI-2 online quantization requires only moe=fp8_per_channel, mxfp8 or nvfp4_per_token")


def _resolve_npu_mixed_mx(config: ComponentQuantizationConfig) -> str:
    """Only routed weights use MXFP4. Shared and modality experts and both projections stay MXFP8."""
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    parts = config.component_configs
    routed = parts.get("transformer")
    shared = parts["transformer.shared_experts"]
    if (
        config.default_config is not None
        or set(parts) != {"transformer", "transformer.shared_experts"}
        or not isinstance(routed, DiffusionMXFP4Config)
        or not isinstance(shared, DiffusionMXFP8Config)
        or routed.is_checkpoint_mxfp4_serialized
        or shared.is_checkpoint_mxfp8_serialized
        or routed.ignored_layers
        or shared.ignored_layers
        or routed.mxfp4_recipe != "default"
        or routed.mxfp4_scale_alg
        or routed.w4a8_fallback_steps
        or routed.w4a8_fallback_layers
    ):
        raise ValueError("MAGI-2 mixed MX requires online routed mxfp4 and shared mxfp8 with default settings")
    return "mxfp4_mxfp8"


def _online_experts(config: object | None) -> str | None:
    """Resolve online quantization from a BF16 checkpoint."""
    if config is None:
        return None
    precision = _flashinfer_quantization(config)
    if precision is not None:
        return precision
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig
    from vllm_omni.quantization.fp8_config import DiffusionFp8Config
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    if isinstance(config, ComponentQuantizationConfig):
        if "transformer.shared_experts" in config.component_configs and current_omni_platform.is_npu():
            return _resolve_npu_mixed_mx(config)
        if config.default_config is not None or any(
            name.startswith("transformer.") or (value is not None and name != "transformer")
            for name, value in config.component_configs.items()
        ):
            raise ValueError("MAGI-2 quantization only targets transformer routed experts")
        config = config.resolve("transformer")
    if isinstance(config, DiffusionMXFP8Config):
        if not (current_omni_platform.is_xpu() or current_omni_platform.is_npu()):
            raise ValueError("MAGI-2 online mxfp8 requires XPU or NPU; use online fp8 on other platforms")
        if config.is_checkpoint_mxfp8_serialized or config.ignored_layers:
            raise ValueError("MAGI-2 online mxfp8 requires the original BF16 checkpoint and no ignored layers")
        return "mxfp8"
    if not isinstance(config, DiffusionFp8Config) or config.online_block_size or config.ignored_layers:
        raise ValueError(
            "MAGI-2 quantization requires online fp8 with the original BF16 checkpoint "
            "and no ignored layers or block size"
        )
    return "fp8"


def offline_fp8_block128_enabled(config: object | None) -> bool:
    """Whether the MUSA-only serialized E4M3 block-128 contract is configured."""
    if config is None or not current_omni_platform.is_musa():
        return False
    from .layers.musa.offline_fp8 import offline_fp8_block128_enabled as enabled

    return enabled(config)


def _offline_experts(config: object | None) -> str | None:
    """Resolve the MUSA-only serialized offline contract."""
    if not offline_fp8_block128_enabled(config):
        return None
    return "fp8"


def _quantization_mode(config: object | None) -> tuple[str | None, str | None]:
    """Resolve online first, then the MUSA-only serialized offline contract."""
    try:
        return _online_experts(config), None
    except ValueError:
        offline = _offline_experts(config)
        if offline is None:
            raise
        return None, offline


def flashinfer_precision(od_config: OmniDiffusionConfig) -> str | None:
    """Use FlashInfer for vLLM online MoE specs and explicit CuTe DSL BF16."""
    backend = getattr(od_config, "moe_backend", "auto")
    config = od_config.quantization_config
    precision = _flashinfer_quantization(config)
    if precision is not None:
        if backend not in ("auto", "flashinfer_cutedsl"):
            raise ValueError("MAGI-2 online MoE requires FlashInfer")
        return precision
    if backend == "flashinfer_cutedsl":
        if config is not None:
            raise ValueError("Use a vLLM online MoE spec with FlashInfer")
        return "bf16"
    return None


def validate_base_weights(od_config: OmniDiffusionConfig) -> None:
    """Validate model-level ownership in addition to the framework checks."""
    parallel = od_config.parallel_config
    hsdp = bool(getattr(parallel, "use_hsdp", False))
    sp = int(getattr(parallel, "sequence_parallel_size", 1) or 1)
    tp = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
    placement = execution_offload_facts(od_config)
    root = Path(str(getattr(od_config, "model", ""))).expanduser()
    mx_dit = (root / "base" / MX_DESCRIPTION).is_file()
    mx_text = (root / "text_encoder" / MX_DESCRIPTION).is_file()
    if mx_dit or mx_text:
        if not current_omni_platform.is_npu() or hsdp or tp != 1:
            raise ValueError("MAGI-2 offline MX requires NPU and TP1 without HSDP")
        if mx_text and (getattr(parallel, "text_encoder_tp_size", 1) or 1) != 1:
            raise ValueError("MAGI-2 offline MX text encoder requires text encoder TP1")
        if getattr(od_config, "enable_broadcast_weight_load", False):
            raise ValueError("MAGI-2 offline MX requires rank-local loading without weight broadcast")
    if mx_text and not mx_dit:
        from vllm_omni.quantization.component_config import ComponentQuantizationConfig

        if isinstance(od_config.quantization_config, ComponentQuantizationConfig):
            _validate_mx_components(od_config.quantization_config, mx_text=True)
    online, offline = (None, "mx") if mx_dit else _quantization_mode(od_config.quantization_config)
    quantized = online or offline or mx_text
    use_npu_mx = mx_dit or (online in ("mxfp8", "mxfp4_mxfp8") and current_omni_platform.is_npu())
    if use_npu_mx:
        if tp != 1 or parallel.ulysses_degree != sp or hsdp:
            raise ValueError("MAGI-2 NPU MX requires TP1, Ulysses equal to SP and no HSDP")
        if not (placement.distributed_layerwise and placement.pin_memory and placement.dit_only):
            raise ValueError("MAGI-2 NPU MX requires pinned rank-local DiT DLO")
        if (
            od_config.dtype != torch.bfloat16
            or placement.host_runtime
            or getattr(od_config, "weight_transfer_config", None) is not None
            or getattr(od_config, "enable_broadcast_weight_load", False)
        ):
            raise ValueError(
                "MAGI-2 NPU MX requires immutable local weights and BF16 activations without HWR or weight updates"
            )
    if offline == "fp8":
        from .layers.musa.offline_fp8 import validate_offline_fp8_tp

        validate_offline_fp8_tp(tp)
    lora = getattr(od_config, "lora_application", "runtime")
    if getattr(od_config, "enable_moe_lora", False):
        raise ValueError("MAGI-2 does not support adapters on routed expert banks")
    if lora == "startup-merge" or (getattr(od_config, "lora_path", None) and lora != "merged"):
        raise ValueError("MAGI-2 accepts dense PEFT adapters only with lora_application=merged")
    if lora == "merged" and (quantized or hsdp or placement.enabled):
        raise ValueError("MAGI-2 merged LoRA requires resident, unquantized weights without HSDP")
    if hsdp:
        if tp != 1 or placement.enabled:
            raise ValueError("MAGI-2 HSDP requires TP1 without offload")
        if getattr(od_config, "enable_broadcast_weight_load", False):
            raise ValueError("MAGI-2 HSDP cannot broadcast worker-local expert and codec weights")
        pre_sharded = getattr(od_config, "hsdp_weight_load_strategy", "full") == "pre_sharded"
        if quantized and pre_sharded:
            raise ValueError("MAGI-2 pre_sharded HSDP needs unquantized checkpoints in runtime layout")
        if sp > 1 and pre_sharded:
            raise ValueError("Pre-sharded MAGI-2 HSDP needs SP1; distributed MoE banks require the full loader")
        if sp == 1 and not pre_sharded:
            raise ValueError("Use --hsdp-weight-load-strategy pre_sharded for MAGI-2 SP1 to avoid full host replicas")
    if not placement.enabled:
        return
    if quantized == "mxfp8" and not use_npu_mx and flashinfer_precision(od_config) is None:
        raise ValueError("MAGI-2 online mxfp8 does not support offload yet")
    if not placement.layerwise:
        raise ValueError("MAGI-2 offload supports layerwise DiT blocks only; auxiliaries are staged separately")
    if not placement.dit_only:
        raise ValueError("MAGI-2 offload requires the DiT alone; the encoder already uses model-owned staging")
    if not placement.distributed_layerwise and sp * tp > 1:
        raise ValueError("Multi-rank MAGI-2 requires distributed layerwise offload with --dlo-no-use-allgather")
    if placement.distributed_layerwise and placement.weight_collectives:
        raise ValueError(
            "MAGI-2 DLO ranks own different expert banks. Use --dlo-no-use-allgather for rank-local offload."
        )


def validate_flashinfer_moe(od_config: OmniDiffusionConfig, precision: str = "bf16") -> None:
    from .layers.cuda.flashinfer_moe import require_flashinfer

    parallel = od_config.parallel_config
    if not current_omni_platform.is_cuda() or not od_config.enforce_eager:
        raise ValueError("FlashInfer MAGI-2 requires CUDA with enforce_eager")
    if (
        parallel.ulysses_degree != 8
        or parallel.sequence_parallel_size != 8
        or parallel.tensor_parallel_size != 1
        or parallel.use_hsdp
    ):
        raise ValueError("FlashInfer MAGI-2 requires Ulysses 8, TP1 and no HSDP")
    if (
        od_config.dtype != torch.bfloat16
        or od_config.weight_transfer_config is not None
        or od_config.lora_application != "runtime"
        or od_config.lora_path
        or od_config.enable_sleep_mode
        or od_config.enable_broadcast_weight_load
        or execution_offload_facts(od_config).host_runtime
    ):
        raise ValueError("FlashInfer MAGI-2 requires immutable BF16 source weights on every rank")
    if precision not in ("bf16", "fp8", "mxfp8", "nvfp4"):
        raise ValueError("FlashInfer expert precision must be bf16, fp8, mxfp8 or nvfp4")
    capability = current_omni_platform.get_device_capability()
    sm = (capability.major, capability.minor) if capability else None
    if precision == "nvfp4" and sm not in ((10, 0), (10, 3), (12, 0)):
        raise ValueError("FlashInfer MAGI-2 nvfp4 requires SM100, SM103 or SM120")
    if precision == "nvfp4" and os.getenv("MAGI2_NVFP4_PROTECT_NONVIDEO") == "1" and sm not in ((10, 0), (10, 3)):
        raise ValueError(
            "MAGI-2 W4A16 requires SM100 or SM103. Unset MAGI2_NVFP4_PROTECT_NONVIDEO for all-token NVFP4."
        )
    if precision in ("fp8", "mxfp8") and sm not in ((9, 0), (10, 0), (10, 3), (12, 0)):
        raise ValueError(f"FlashInfer MAGI-2 {precision} requires SM90, SM100, SM103 or SM120")
    require_flashinfer()


@torch.inference_mode()
def prepare_flashinfer_moe(
    model: torch.nn.Module, precision: str = "bf16", *, device: torch.device | None = None
) -> None:
    from .layers.cuda.flashinfer_moe import FlashInferExperts
    from .modeling import Magi2MultiHeadMoE

    for bank in model.modules():
        if isinstance(bank, Magi2MultiHeadMoE):
            if bank.flashinfer is not None:
                raise RuntimeError("MAGI-2 expert bank is already packed")
            # DLO rebinds these buffers to normal tensors during no_grad execution.
            # Allocate them with version counters even when the loader runs in inference mode.
            with torch.inference_mode(False), torch.no_grad():
                bank.flashinfer = FlashInferExperts(bank, precision, device=device).eval()
            for param in (bank.W_gate_up, bank.W_down):
                param.set_(param.new_empty(0))
            del bank.W_gate_up, bank.W_down


def _striped_stream_indices(resident: int) -> tuple[int, ...]:
    """Stream the same number of dense and MoE blocks as with a resident prefix."""
    from .configuration import MAGI2_CONFIG

    moe = MAGI2_CONFIG.moe.layers
    count = len(moe) + 2 - resident
    if not 0 <= count <= len(moe):
        raise ValueError("magi2_dlo_striped requires 2 to 38 resident layers")
    heavy = tuple(moe[i * len(moe) // count - 1] for i in range(1, count + 1))
    return (moe[0] - 1, *heavy, moe[-1] + 1)


def resident_offload_plan(
    od_config: OmniDiffusionConfig, plan: OffloadPlan, retain: object, *, striped: object = False
) -> OffloadPlan:
    """Keep immutable rank-local DiT backing between requests after topology validation."""
    if type(retain) is not bool:
        raise ValueError("magi2_dlo_retain_resident must be a bool")
    if type(striped) is not bool:
        raise ValueError("magi2_dlo_striped must be a bool")
    if striped and not retain:
        raise ValueError("magi2_dlo_striped requires magi2_dlo_retain_resident")
    if not retain and not plan.mmap_cache_bytes:
        return plan
    placement = execution_offload_facts(od_config)
    local_dit = placement.distributed_layerwise and placement.dit_only and not placement.weight_collectives
    if striped and not placement.pin_memory:
        raise ValueError("magi2_dlo_striped requires pinned rank-local weights")
    if plan.mmap_cache_bytes:
        parallel = getattr(od_config, "parallel_config", None)
        if (
            not local_dit
            or not placement.pin_memory
            or getattr(parallel, "tensor_parallel_size", 1) != 1
            or getattr(parallel, "use_hsdp", False)
            or placement.host_runtime
        ):
            raise ValueError("magi2_dlo_cache_gib requires pinned TP1 rank-local DLO with checkpoint mmap")
    if retain and (not local_dit or placement.resident_layers <= 0):
        raise ValueError("magi2_dlo_retain_resident requires rank-local DLO with positive resident_layers")
    if retain and od_config.enable_sleep_mode:
        raise ValueError("magi2_dlo_retain_resident is incompatible with sleep mode")
    if (
        od_config.dtype != torch.bfloat16
        or od_config.quantization_config is not None
        or od_config.weight_transfer_config is not None
        or od_config.lora_application != "runtime"
        or od_config.lora_path
        or getattr(od_config, "enable_moe_lora", False)
    ):
        option = "magi2_dlo_cache_gib" if plan.mmap_cache_bytes else "magi2_dlo_retain_resident"
        raise ValueError(f"{option} requires immutable BF16 weights without LoRA or weight updates")
    if striped:
        indices = _striped_stream_indices(placement.resident_layers)
        plan = replace(plan, streamed_dit_indices={"transformer": indices})
    return replace(plan, retain_resident_storage=retain, immutable_component_paths=frozenset({"transformer"}))


class Magi2WeightsMixin:
    """Tell the framework which weight transformations this pipeline handles."""

    @staticmethod
    def supports_cpu_load_with_online_quantization(quant_config: object, device: torch.device) -> bool:
        if current_omni_platform.is_npu():
            from vllm_omni.quantization import resolve_component_quant_config

            component = resolve_component_quant_config(quant_config, "transformer")
            if component is not None and component.get_name() in ("mxfp4", "mxfp8"):
                return True
        online, _ = _quantization_mode(quant_config)
        return online is not None

    def _validate_diffusion_lora_load(self) -> None:
        config = getattr(self, "od_config", None)
        if getattr(config, "lora_application", "runtime") != "merged":
            raise ValueError("MAGI-2 accepts adapter loads only with lora_application=merged")

    def merged_lora_spec(self) -> MergedLoRASpec:
        from vllm_omni.lora.capability import MergedLoRASpec

        return MergedLoRASpec(components=("transformer",))


def build_base_transformer(config: Magi2Config, od_config: OmniDiffusionConfig) -> Magi2Transformer:
    """Construct only the final rank-local layout. Never stage a second expert bank."""
    from .modeling import Magi2Transformer

    parallel = od_config.parallel_config
    online, offline = (
        (None, "mx") if config.moe.npu_precision_mode else _quantization_mode(od_config.quantization_config)
    )
    int4_checkpoint = None
    if offline is None and current_omni_platform.is_musa() and getattr(od_config, "model", None):
        from .layers.musa.offline_int4 import Magi2Int4Checkpoint

        int4_checkpoint = Magi2Int4Checkpoint.from_directory(Path(od_config.model).expanduser() / "base")
        if int4_checkpoint is not None:
            online, offline = None, "int4"
    if offline is None and flashinfer_precision(od_config) is not None:
        config = replace(config, moe=replace(config.moe, stage_experts_on_cpu=True))
    elif online in ("mxfp8", "mxfp4_mxfp8") and current_omni_platform.is_npu():
        config = replace(config, moe=replace(config.moe, npu_precision_mode=online))
        logger.info("MAGI-2 NPU %s: MXFP8 shared, modality and attention projections", online)
    elif online == "mxfp8":
        config = replace(config, moe=replace(config.moe, online_mxfp8=True))
        logger.info("MAGI-2 online MXFP8: routed W_gate_up and W_down with MXFP8 activations; other weights stay BF16")
    elif online == "fp8":
        config = replace(config, moe=replace(config.moe, online_fp8=True))
        logger.info(
            "MAGI-2 online FP8: routed W_gate_up and W_down only; E4M3 weights, FP32 row scales, BF16 activations"
        )
    elif offline == "fp8":
        from .layers.musa.offline_fp8 import configure_offline_fp8_config

        config = configure_offline_fp8_config(config)
        logger.info(
            "MAGI-2 offline FP8 block-128: E4M3 weights and *_scale_inv tensors; "
            "MUSA attention and routed-expert W8A8 with reference dequantization for dense MLP"
        )
    elif offline == "int4":
        from .layers.musa.offline_int4 import validate_offline_int4

        validate_offline_int4(od_config)
        logger.info("MAGI-2 offline INT4: decode packed W4A16 weights into the rank-local BF16 layout")
    with torch.device("cpu") if getattr(parallel, "use_hsdp", False) else nullcontext():
        model = Magi2Transformer(config, parallel_config=parallel)
    model.int4_checkpoint = int4_checkpoint
    if getattr(od_config, "lora_application", "runtime") == "merged":
        from .lora import enable_merged_projections

        enable_merged_projections(model)

    if getattr(parallel, "use_hsdp", False):
        model.configure_hsdp(
            shard_layers=int(getattr(parallel, "hsdp_shard_layers", -1)),
            local_experts=parallel.sequence_parallel_size > 1,
        )
    return model


@torch.no_grad()
def load_fp8_bank(target: torch.Tensor, scales: torch.Tensor, source: torch.Tensor) -> None:
    """Quantize directly into rank-local E4M3 storage with a bounded work tile.

    Per-output-row scales let the grouped GEMM scale its FP32 accumulators
    without expanding the expert bank. Quantize one 32 MiB source slice at
    a time, even if the host-mapped source spans many GiB.
    """
    if source.dtype != torch.bfloat16 or source.shape != target.shape or target.dtype != torch.float8_e4m3fn:
        raise ValueError("MAGI-2 FP8 requires matching BF16 checkpoint rows and E4M3 storage")
    if scales.shape != target.shape[:-1] or scales.dtype != torch.float32:
        raise ValueError("MAGI-2 FP8 needs one FP32 scale per output row")
    limit = torch.finfo(target.dtype).max
    tile = max(1, (32 << 20) // (source[0].numel() * source.element_size()))
    for start in range(0, len(source), tile):
        span = slice(start, start + tile)
        rows = source[span].to(device=target.device).float()
        scale = rows.abs().amax(dim=-1).clamp_min_(1e-12).div_(limit)
        scales[span].copy_(scale)
        target[span].copy_(rows.div_(scale.unsqueeze(-1)).clamp_(-limit, limit).to(target.dtype))


@torch.no_grad()
def load_mxfp8_bank(target: torch.Tensor, scales: torch.Tensor, source: torch.Tensor) -> None:
    """Quantize BF16 checkpoint rows on the XPU, 256 MiB at a time."""
    from .layers.xpu.moe_ops import quantize_mxfp8

    if source.dtype != torch.bfloat16 or source.shape != target.shape:
        raise ValueError("MAGI-2 MXFP8 requires matching BF16 checkpoint rows")
    tile = max(1, (256 << 20) // (source[0].numel() * source.element_size()))
    for start in range(0, len(source), tile):
        span = slice(start, start + tile)
        values, scale = quantize_mxfp8(source[span].to(device=target.device))
        target[span].copy_(values)
        scales[span].copy_(scale)


def resolve_mxfp_config(requested: QuantizationConfig | None, bits: int) -> QuantizationConfig:
    """Reconcile the requested precision with the serialized ModelSlim format."""
    from vllm_omni.quantization.factory import resolve_quant_config_from_disk
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config

    if isinstance(requested, DiffusionMXFP4Config) and (
        requested.mxfp4_scale_alg != 0 or requested.mxfp4_recipe != "default"
    ):
        raise ValueError("MAGI-2 offline MX requires mxfp4_scale_alg=0 and mxfp4_recipe='default'")
    if any(
        getattr(requested, key, None)
        for key in ("ignored_layers", "require_smooth_scale", "w4a8_fallback_steps", "w4a8_fallback_layers")
    ):
        raise ValueError("MAGI-2 offline MX does not support quantization overrides or Smooth scales")
    method = f"mxfp{bits}"
    config = resolve_quant_config_from_disk(
        requested, {"quant_method": method, f"is_checkpoint_{method}_serialized": True}
    )
    if config is None or not getattr(config, f"is_checkpoint_{method}_serialized", False):
        raise ValueError(f"Expected serialized MAGI-2 {method} weights")
    return config


def _validate_mx_components(requested: ComponentQuantizationConfig, *, mx_text: bool) -> None:
    unsupported = requested.component_configs.keys() - {"transformer", "transformer.shared_experts", "text_encoder"}
    if unsupported:
        raise ValueError(f"Unsupported MAGI-2 offline MX component prefixes: {sorted(unsupported)}")
    if "text_encoder" in requested.component_configs:
        text = requested.component_configs["text_encoder"]
        if mx_text != (text is not None):
            raise ValueError("MAGI-2 text_encoder quantization must match the checkpoint")
        if text is not None:
            resolve_mxfp_config(text, 8)


def resolve_mxfp_bits(root: Path, requested: QuantizationConfig | None) -> int:
    from vllm_omni.quantization import resolve_component_quant_config
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig

    with (root / MX_DESCRIPTION).open() as file:
        description = json.load(file)
    bits = next((n for n, name in _MX_TYPES.items() if name == description.get("model_quant_type")), None)
    if bits is None or description.get("group_size") != 32:
        raise ValueError("MAGI-2 requires W8A8_MXFP8 or routed W4A4_MXFP4 with group_size=32")
    component = resolve_component_quant_config(requested, "transformer")
    if isinstance(requested, ComponentQuantizationConfig):
        if component is None:
            raise ValueError("MAGI-2 serialized checkpoint requires transformer quantization")
        _validate_mx_components(requested, mx_text=(root.parent / "text_encoder" / MX_DESCRIPTION).is_file())
        if "transformer.shared_experts" in requested.component_configs:
            shared = requested.component_configs["transformer.shared_experts"]
            if shared is None:
                raise ValueError("MAGI-2 offline MX requires MXFP8 shared experts")
            resolve_mxfp_config(shared, 8)
    resolve_mxfp_config(component, bits)
    return bits


def mxfp8_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Use the common Ascend MX path without re-quantizing serialized weights."""
    from vllm_omni.quantization.npu_mx import native_mx_linear

    if x.numel() == 0:
        return x.new_empty((*x.shape[:-1], weight.shape[0]))
    if weight_scale.shape[1] % 2:
        weight_scale = nn.functional.pad(weight_scale, (0, 1))
        weight = nn.functional.pad(weight.view(torch.uint8), (0, 32))
    return native_mx_linear(x, weight.view(torch.uint8), weight_scale.view(weight.shape[0], -1, 2), 8, bias)


def iter_mx_tensors(root: Path, keys: Iterable[str]) -> Iterator[tuple[str, torch.Tensor]]:
    """Open each required Ascend shard once, skipping other ranks and unused encoder layers."""
    with (root / MX_INDEX).open() as file:
        index = json.load(file).get("weight_map")
    if not isinstance(index, dict):
        raise ValueError(f"Expected a weight_map in {root / MX_INDEX}")
    shards: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        filename = index.get(key)
        if not isinstance(filename, str) or not filename.endswith(".safetensors") or Path(filename).name != filename:
            raise ValueError(f"Missing or invalid MAGI-2 shard for {key}")
        shards[filename].append(key)
    del index
    for filename, names in sorted(shards.items()):
        with safe_open(root / filename, framework="pt", device="cpu") as source:
            for name in names:
                yield name, source.get_tensor(name)
