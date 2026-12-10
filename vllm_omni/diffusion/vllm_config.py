# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Build native vLLM configuration views for the Omni diffusion runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import torch
from vllm.config import CompilationConfig, DeviceConfig, KernelConfig, KVTransferConfig, LoadConfig, VllmConfig
from vllm.config.lora import LoRAConfig
from vllm.logger import init_logger
from vllm.transformers_utils.config import get_hf_text_config

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.platforms import current_omni_platform

# Dense diffusion has no native scheduler token budget to inherit.
DEFAULT_DIFFUSION_MOE_LORA_MAX_TOKENS = 65536

logger = init_logger(__name__)


def resolve_diffusion_max_model_len(od_config: OmniDiffusionConfig) -> int:
    """Resolve the native KV admission bound for a diffusion stage."""

    configured = getattr(od_config, "max_model_len", None)
    if configured is not None:
        configured = int(configured)
        if configured == -1:
            configured = None
        elif configured <= 0:
            raise ValueError(f"max_model_len must be positive for Scheduler-managed Diffusion KV, got {configured}")
        else:
            return configured

    # ``max_model_len`` keeps the native vLLM meaning: the per-sequence KV
    # admission ceiling consumed by ``KVCacheManager``. HunyuanImage3 exposes
    # that ceiling directly as ``max_position_embeddings`` because its text,
    # reference-image, and generated-image tokens share one Transformer
    # sequence. Other diffusion models commonly express their serving limits
    # through resolution, duration, or frame-count constraints instead. When
    # paged KV support expands to those models, the model integration must
    # derive ``max_model_len`` from its serving limits, while model-owned
    # preprocessing validates each request and derives its matching
    # ``seq_len``. Text-encoder length fields must not be mistaken for the DiT
    # KV limit.
    hf_config = getattr(od_config, "tf_model_config", None)
    for field_name in ("max_position_embeddings", "max_sequence_length", "seq_length"):
        value = getattr(hf_config, field_name, None)
        if value is None and isinstance(hf_config, dict):
            value = hf_config.get(field_name)
        if value is not None and int(value) > 0:
            return int(value)

    mode = getattr(getattr(od_config, "diffusion_kv_mode", None), "value", None)
    if mode == "paged_scheduler":
        raise ValueError(
            "paged_scheduler Diffusion KV requires max_model_len or a model config "
            "with max_position_embeddings/max_sequence_length/seq_length"
        )
    # Dense execution does not consume the native KV admission bound, but the
    # shared Worker VllmConfig still requires a positive placeholder.
    return 1


@dataclass
class _DiffusionVllmModelConfig:
    """Private adapter for the native ``VllmConfig.model_config`` surface."""

    model: str | None
    dtype: torch.dtype
    max_model_len: int
    original_max_model_len: int | None
    runner_type: str = "generate"
    quantization: str | None = None
    quantization_config: Any | None = None
    hf_config: Any | None = None
    hf_text_config: Any | None = None
    multimodal_config: Any | None = None
    enforce_eager: bool = False
    # Omni manages diffusion sleep/offload itself; native attention still
    # queries this flag when selecting its CUDA graph pool.
    sleep_mode_offload_cudagraph: bool = False
    disable_cascade_attn: bool = False
    enable_return_routed_experts: bool = False
    enable_prompt_embeds: bool = False
    logits_processors: tuple[str, ...] = ()
    use_mla: bool = False
    is_moe: bool = False
    # Native vLLM attention layers/builders read these fields directly.  The
    # diffusion model does not have a full vLLM ModelConfig, so keep the
    # narrow compatibility surface here instead of manufacturing a second
    # model configuration object in the Worker backend.
    is_mm_prefix_lm: bool = False
    # Diffusion supplies attention specs directly and uses native default
    # grouping rather than a registered model's SupportsKVCacheGrouping hook.
    supports_kv_cache_grouping: bool = False
    rswa_window: int | None = None
    _attention_num_heads: int | None = field(default=None, init=False, repr=False)
    _attention_num_kv_heads: int | None = field(default=None, init=False, repr=False)
    _attention_head_size: int | None = field(default=None, init=False, repr=False)

    # Needed for models that bundle things like LogitsProcessors, e.g., SenseNova
    head_dtype: torch.dtype | None = None

    @property
    def is_quantized(self) -> bool:
        return self.quantization is not None

    def is_nvfp4_quantized(self) -> bool:
        return self.quantization == "modelopt_fp4"

    def set_attention_geometry(
        self,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
    ) -> None:
        """Record rank-local geometry needed by native metadata builders.

        Diffusion attention modules are loaded outside vLLM's model loader, so
        their dimensions are not available when this lightweight config is
        created.  The paged Worker backend fills them in after model loading
        and before calling ``init_attn_backend``.
        """

        values = {
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_size": head_size,
        }
        invalid = {name: value for name, value in values.items() if type(value) is not int or value <= 0}
        if invalid:
            raise ValueError(f"Diffusion attention geometry must contain positive integers: {invalid!r}")
        self._attention_num_heads = num_heads
        self._attention_num_kv_heads = num_kv_heads
        self._attention_head_size = head_size

    def _require_attention_geometry(self) -> tuple[int, int, int]:
        geometry = (
            self._attention_num_heads,
            self._attention_num_kv_heads,
            self._attention_head_size,
        )
        if any(value is None for value in geometry):
            raise RuntimeError("Diffusion attention geometry is unavailable before paged cache layer registration")
        num_heads, num_kv_heads, head_size = geometry
        assert num_heads is not None and num_kv_heads is not None and head_size is not None
        return num_heads, num_kv_heads, head_size

    def get_num_attention_heads(self, parallel_config: Any) -> int:
        del parallel_config
        return self._require_attention_geometry()[0]

    def get_num_kv_heads(self, parallel_config: Any) -> int:
        del parallel_config
        return self._require_attention_geometry()[1]

    def get_head_size(self) -> int:
        return self._require_attention_geometry()[2]

    def get_total_num_kv_heads(self) -> int:
        assert self.hf_text_config is not None
        return self.hf_text_config.num_key_value_heads

    @property
    def is_diffusion(self) -> bool:
        # This config is also installed as the current VllmConfig for the
        # existing Omni diffusion runtime, which does not use vLLM's native
        # diffusion runner. Preserve that established backend-selection flag.
        return False


def _make_diffusion_vllm_model_config(od_config: OmniDiffusionConfig) -> _DiffusionVllmModelConfig:
    quant_config = getattr(od_config, "quantization_config", None)
    quantization = quant_config.get_name() if quant_config is not None and hasattr(quant_config, "get_name") else None
    hf_config = getattr(od_config, "tf_model_config", None)
    hf_text_config = get_hf_text_config(hf_config) if hasattr(hf_config, "get_text_config") else hf_config
    configured_max_model_len = getattr(od_config, "max_model_len", None)
    max_model_len = resolve_diffusion_max_model_len(od_config)
    paged_scheduler = (
        getattr(od_config, "diffusion_kv_mode", DiffusionKVCacheMode.DENSE_LEGACY)
        is DiffusionKVCacheMode.PAGED_SCHEDULER
    )
    return _DiffusionVllmModelConfig(
        model=od_config.model,
        dtype=od_config.dtype,
        max_model_len=max_model_len,
        # Preserve the user's -1 sentinel only for the native paged-cache
        # sizing flow. Dense keeps its established resolved model-config view.
        original_max_model_len=configured_max_model_len if paged_scheduler else max_model_len,
        quantization=quantization,
        quantization_config=quant_config,
        hf_config=hf_config,
        hf_text_config=hf_text_config,
        enforce_eager=getattr(od_config, "enforce_eager", False),
        is_moe=bool(getattr(od_config, "is_moe", False)),
    )


def resolve_diffusion_moe_lora_token_capacity(
    od_config: OmniDiffusionConfig,
    vllm_config: VllmConfig,
) -> int | None:
    """Resolve the preallocated token-mapping capacity for dynamic MoE LoRA."""
    if not od_config.is_moe:
        return None
    if od_config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER:
        capacity = vllm_config.scheduler_config.max_num_batched_tokens
    else:
        capacity = od_config.max_num_batched_tokens
        if capacity is None:
            capacity = DEFAULT_DIFFUSION_MOE_LORA_MAX_TOKENS
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("MoE LoRA requires a positive token capacity")
    return capacity


def _supports_native_online_mxfp4_moe() -> bool:
    """Return whether this device has a native online-MXFP4 MoE backend."""
    if current_omni_platform.is_xpu():
        return True
    if not current_omni_platform.is_cuda():
        return False

    capability = current_omni_platform.get_device_capability()
    if capability is None:
        return False

    from vllm import _custom_ops as ops

    return ops.mxfp4_experts_quant_supported(capability.to_int())


def _uses_explicit_lora_capable_moe_backend(od_config: OmniDiffusionConfig) -> bool:
    """Return whether the requested MoE backend keeps LoRA available."""
    moe_backend = getattr(od_config, "moe_backend", "auto")
    moe_backend = getattr(moe_backend, "value", moe_backend)
    return moe_backend == "marlin"


def _is_accelerator_online_mxfp4_moe(od_config: OmniDiffusionConfig) -> bool:
    """Return whether the model uses online MXFP4 MoE on a native backend."""
    if not od_config.is_moe:
        return False

    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Static

    quant_config = getattr(od_config, "quantization_config", None)
    if not isinstance(quant_config, OnlineQuantizationConfig):
        return False
    moe_spec = getattr(getattr(quant_config, "args", None), "moe", None)
    if moe_spec is None or moe_spec.weight != kMxfp4Static:
        return False
    return _supports_native_online_mxfp4_moe()


def _is_native_modelopt_nvfp4_moe(od_config: OmniDiffusionConfig) -> bool:
    """Return whether the model uses ModelOpt NVFP4 MoE on a native backend."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig, ModelOptNvFp4Config
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import cutlass_fp4_supported

    quant_config = getattr(od_config, "quantization_config", None)
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        # Only layers with ".experts." in their name pick the MoE kernel; NVFP4 dense layers keep MoE LoRA.
        algos = {
            str(recipe.get("quant_algo", "")).upper()
            for name, recipe in quant_config.quantized_layers.items()
            if ".experts." in name
        }
        if "NVFP4" not in algos:
            return False
    elif not isinstance(quant_config, ModelOptNvFp4Config) or quant_config.quant_method != "NVFP4":
        return False
    return cutlass_fp4_supported()


def build_diffusion_load_config(od_config: OmniDiffusionConfig) -> LoadConfig:
    """Build a validated vLLM ``LoadConfig`` from ``OmniDiffusionConfig``."""
    kwargs: dict[str, Any] = {}
    load_format = getattr(od_config, "load_format", None)
    if load_format is not None:
        kwargs["load_format"] = load_format
    download_dir = getattr(od_config, "download_dir", None)
    if download_dir is not None:
        kwargs["download_dir"] = download_dir
    safetensors_load_strategy = getattr(od_config, "safetensors_load_strategy", None)
    if safetensors_load_strategy is not None:
        kwargs["safetensors_load_strategy"] = safetensors_load_strategy
    prefetch_threads = getattr(od_config, "safetensors_prefetch_num_threads", None)
    if prefetch_threads is not None:
        kwargs["safetensors_prefetch_num_threads"] = int(prefetch_threads)
    prefetch_block_size = getattr(od_config, "safetensors_prefetch_block_size", None)
    if prefetch_block_size is not None:
        kwargs["safetensors_prefetch_block_size"] = int(prefetch_block_size)
    if getattr(od_config, "shuffle_safetensors_files", False):
        kwargs["shuffle_safetensors_files"] = True
    extra_config = getattr(od_config, "model_loader_extra_config", None)
    if extra_config:
        kwargs["model_loader_extra_config"] = dict(extra_config)
    ignore_patterns = getattr(od_config, "ignore_patterns", None)
    if ignore_patterns is not None:
        kwargs["ignore_patterns"] = ignore_patterns
    pt_load_map_location = getattr(od_config, "pt_load_map_location", None)
    if pt_load_map_location is not None:
        kwargs["pt_load_map_location"] = pt_load_map_location
    use_tqdm_on_load = getattr(od_config, "use_tqdm_on_load", None)
    if use_tqdm_on_load is not None:
        kwargs["use_tqdm_on_load"] = bool(use_tqdm_on_load)
    return LoadConfig(**kwargs)


def create_base_diffusion_vllm_config(
    device: torch.device,
    od_config: OmniDiffusionConfig,
) -> VllmConfig:
    """Create the native vLLM config used by diffusion."""

    return VllmConfig(
        compilation_config=CompilationConfig(),
        device_config=DeviceConfig(device=device),
        load_config=build_diffusion_load_config(od_config),
        additional_config=od_config.additional_config,
        kernel_config=KernelConfig(moe_backend=od_config.moe_backend, linear_backend=od_config.linear_backend),
    )


def configure_diffusion_vllm_config(vllm_config: VllmConfig, od_config: OmniDiffusionConfig) -> VllmConfig:
    """Populate native model, parallel, cache, and Scheduler configuration."""

    parallel_config = od_config.parallel_config
    assert parallel_config.data_parallel_size is not None
    vllm_config.parallel_config.tensor_parallel_size = parallel_config.tensor_parallel_size
    # HSDP rank-local requests use Omni's DP group only for request routing.
    # They must remain non-DP from vLLM's model-layout perspective; otherwise
    # FusedMoE folds the request lanes into TP and partitions expert tensors a
    # second time before HSDP is applied.
    vllm_config.parallel_config.data_parallel_size = (
        1 if getattr(parallel_config, "hsdp_data_parallel", False) else parallel_config.data_parallel_size
    )
    if parallel_config.enable_expert_parallel and od_config.is_moe:
        vllm_config.parallel_config.data_parallel_size = (
            parallel_config.data_parallel_size * parallel_config.cfg_parallel_size
        )
        vllm_config.parallel_config.prefill_context_parallel_size = parallel_config.sequence_parallel_size
    vllm_config.parallel_config.enable_expert_parallel = parallel_config.enable_expert_parallel

    vllm_config.model_config = _make_diffusion_vllm_model_config(od_config)  # type: ignore[assignment]
    lora_backend = getattr(od_config, "lora_backend", "peft")
    lora_backend = getattr(lora_backend, "value", lora_backend)
    moe_lora_enabled = od_config.is_moe and lora_backend == "peft"
    if (
        moe_lora_enabled
        and not getattr(od_config, "lora_path", None)
        and not _uses_explicit_lora_capable_moe_backend(od_config)
        and (_is_accelerator_online_mxfp4_moe(od_config) or _is_native_modelopt_nvfp4_moe(od_config))
    ):
        # vLLM rejects native MXFP4/NVFP4 MoE kernels while LoRA is enabled.
        # Keep the baseline on those kernels. Startup adapters keep LoRA enabled;
        # CUDA can fall back to W4A16 MARLIN, while XPU has no LoRA MXFP4 backend.
        logger.info(
            "Disabling MoE LoRA for online MXFP4 or ModelOpt NVFP4 on a native-capable "
            "device without a startup adapter; "
            "this enables the native MoE backend. "
            "Set `moe_backend: marlin` on CUDA to keep request-time MoE LoRA."
        )
        moe_lora_enabled = False
    if moe_lora_enabled and current_omni_platform.is_xpu() and not getattr(od_config, "lora_path", None):
        # vLLM's native XPU MoE experts do not support LoRA; a LoRAConfig would push every
        # MoE DiT to the EMULATION backend. Build the bridge on XPU only for a startup LoRA.
        logger.info(
            "Disabling MoE LoRA on XPU without a startup adapter (--lora-path); "
            "this keeps the experts on the native XPU MoE backend instead of EMULATION. "
            "MoE LoRA added after startup will not be applied to the experts on XPU; "
            "pass a startup adapter if you need it."
        )
        moe_lora_enabled = False
    if moe_lora_enabled:
        vllm_config.lora_config = LoRAConfig(
            max_lora_rank=512,
            max_loras=1,
            max_cpu_loras=getattr(od_config, "max_cpu_loras", 1) or 1,
            lora_dtype=od_config.dtype,
            fully_sharded_loras=False,
        )
    else:
        vllm_config.lora_config = None
    vllm_config.quant_config = od_config.quantization_config
    vllm_config.profiler_config = od_config.profiler_config
    if (
        getattr(od_config, "diffusion_kv_mode", DiffusionKVCacheMode.DENSE_LEGACY)
        is DiffusionKVCacheMode.PAGED_SCHEDULER
    ):
        vllm_config.parallel_config.pipeline_parallel_size = parallel_config.pipeline_parallel_size
        vllm_config.cache_config.gpu_memory_utilization = float(getattr(od_config, "gpu_memory_utilization", 0.9))
        vllm_config.cache_config.kv_cache_memory_bytes = getattr(od_config, "kv_cache_memory_bytes", None)
        vllm_config.cache_config.enable_prefix_caching = bool(getattr(od_config, "enable_prefix_caching", False))
        max_rows_per_request = getattr(od_config, "diffusion_kv_max_rows_per_request", None)
        if type(max_rows_per_request) is not int or max_rows_per_request <= 0:
            raise ValueError("paged_scheduler requires a positive diffusion_kv_max_rows_per_request")
        vllm_config.scheduler_config.max_num_seqs = int(od_config.max_num_seqs) * max_rows_per_request
        max_num_batched_tokens = getattr(od_config, "max_num_batched_tokens", None)
        if max_num_batched_tokens is not None:
            vllm_config.scheduler_config.max_num_batched_tokens = int(max_num_batched_tokens)
        current_omni_platform.configure_diffusion_vllm_config(vllm_config, od_config)

    kv_transfer_config = getattr(od_config, "kv_transfer_config", None)
    if kv_transfer_config is not None:
        vllm_config.kv_transfer_config = cast(KVTransferConfig, kv_transfer_config)

    # Weight transfer (RL training). Accepts the raw deploy dict or a
    # pre-built config, mirroring upstream EngineArgs' dict coercion.
    weight_transfer_config = getattr(od_config, "weight_transfer_config", None)
    if weight_transfer_config is not None:
        from vllm.config.weight_transfer import WeightTransferConfig

        if isinstance(weight_transfer_config, dict):
            weight_transfer_config = WeightTransferConfig(**weight_transfer_config)
        vllm_config.weight_transfer_config = weight_transfer_config
    return vllm_config


def create_diffusion_vllm_config(
    device: torch.device,
    od_config: OmniDiffusionConfig,
) -> VllmConfig:
    """Build the same fully populated native config in Engine and Workers."""

    vllm_config = create_base_diffusion_vllm_config(
        device,
        od_config,
    )
    return configure_diffusion_vllm_config(vllm_config, od_config)
