# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reviewed inventory of environment variables used by vLLM-Omni.

This module classifies environment-variable names; it does not read them or
make every classified name part of the public configuration contract. In
particular, model-specific variables remain transitional until their recorded
disposition is implemented.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType


class EnvironmentVariableCategory(str, Enum):
    """Ownership and documentation boundary for an environment variable."""

    PUBLIC_OMNI = "public_omni"
    INHERITED_VLLM = "inherited_vllm"
    PLATFORM_EXTERNAL = "platform_external"
    MODEL_SPECIFIC = "model_specific"
    BENCHMARK_TRANSITIONAL = "benchmark_transitional"
    INTERNAL = "internal"


class ModelEnvironmentVariableDisposition(str, Enum):
    """Required destination for a model-specific environment variable."""

    PROMOTE = "promote"
    REQUEST_SCOPE = "request_scope"
    EXTERNAL = "external"
    INTERNALIZE = "internalize"
    DEPRECATE_REMOVE = "deprecate_remove"


@dataclass(frozen=True)
class EnvironmentVariableClassification:
    """Classification metadata for one statically identifiable name."""

    name: str
    category: EnvironmentVariableCategory
    model_disposition: ModelEnvironmentVariableDisposition | None = None
    redact_value: bool = False

    @property
    def is_public_omni(self) -> bool:
        return self.category is EnvironmentVariableCategory.PUBLIC_OMNI


# New entries must use the VLLM_OMNI_ prefix. The regression test explicitly
# grandfathers the older public names below.
_PUBLIC_OMNI = (
    "DIFFUSION_ATTENTION_BACKEND",
    "DIFFUSION_ATTENTION_QUANT",
    "DIFFUSION_CACHE_ADAPTER",
    "DIFFUSION_CACHE_BACKEND",
    "OMNI_DIFFUSION_PROMPT_EMBED_CACHE",
    "OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE",
    "OMNI_DIFFUSION_SESSION_STATE_MANAGER",
    "OMNI_DIFFUSION_SESSION_STATE_MANAGER_MAX_SESSIONS",
    "SPEAKER_MAX_UPLOADED",
    "SPEAKER_SAMPLES_DIR",
    "VLLM_OMNI_ABORT_TIMEOUT",
    "VLLM_OMNI_API_SERVER_TORCH_THREADS",
    "VLLM_OMNI_AR_DIFFUSION_KV_GATHER",
    "VLLM_OMNI_AR_SLEEP_DISCARD_WEIGHTS",
    "VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT",
    "VLLM_OMNI_CODE2WAV_WATCHDOG_TIMEOUT_S",
    "VLLM_OMNI_COSMOS3_MULTIVIEW_BACKEND",
    "VLLM_OMNI_DISABLE_VAE_NPU_GRAPH",
    "VLLM_OMNI_DISABLE_VOXCPM2_NPU_PATCH",
    "VLLM_OMNI_ENABLE_RUN_ENDPOINT",
    "VLLM_OMNI_FASTH3_ASCEND_BSA_BACKEND",
    "VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT",
    "VLLM_OMNI_FASTH3_ASCEND_PRECISION",
    "VLLM_OMNI_FASTH3_ASCEND_SPARSITY",
    "VLLM_OMNI_EVENT_DRIVEN_ORCH",
    "VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS",
    "VLLM_OMNI_IDLE_SLEEP_CONTROL_TIMEOUT_S",
    "VLLM_OMNI_INPUT_WAIT_TIMEOUT_S",
    "VLLM_OMNI_MOE_PREFILL_WARMUP",
    "VLLM_OMNI_NIXL_LEASE_S",
    "VLLM_OMNI_NIXL_XFER_TIMEOUT_S",
    "VLLM_OMNI_ORCH_MONITOR_PATH",
    "VLLM_OMNI_PACKED_QKV",
    "VLLM_OMNI_RING_CE_TRANSPORT",
    "VLLM_OMNI_ROCM_FUSED_QKV_PACK",
    "VLLM_OMNI_ROCM_NATIVE_DIFFUSION_OPS",
    "VLLM_OMNI_SERVER_STORAGE__FILE_CONCURRENCY",
    "VLLM_OMNI_SERVER_STORAGE__FILE_TTL",
    "VLLM_OMNI_SERVER_STORAGE__PATH",
    "VLLM_OMNI_SERVER_STORAGE__TTL_SWEEP_INTERVAL",
    "VLLM_OMNI_SKIP_NVFP4_NAN_CLAMP",
    "VLLM_OMNI_SPEAKER_REGISTRATION_POLICY",
    "VLLM_OMNI_SPEECH_CFG_VALUE",
    "VLLM_OMNI_SPEECH_EDGE_PAD",
    "VLLM_OMNI_SPEECH_INITIAL_BURST",
    "VLLM_OMNI_SPEECH_TEXT_NORMALIZE",
    "VLLM_OMNI_STORAGE_MAX_CONCURRENCY",
    "VLLM_OMNI_STORAGE_PATH",
    "VLLM_OMNI_TORCH_DYNAMO_RECOMPILE_LIMIT",
    "VLLM_OMNI_USE_QUACK_FP8",
    "VLLM_OMNI_VIDEO_SYNC_TIMEOUT",
    "VLLM_OMNI_VOXCPM2_LOC_DIT_MAX_GRAPHS",
    "VLLM_VIDEO_ASYNC_CHUNK",
    "VLLM_VIDEO_AUDIO_DELTA_MODE",
)

_INHERITED_VLLM = (
    "CUDA_HOME",
    "CUDA_VISIBLE_DEVICES",
    "LOCAL_RANK",
    "NO_COLOR",
    "PROMETHEUS_MULTIPROC_DIR",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
    "VLLM_BATCH_INVARIANT",
    "VLLM_CACHE_ROOT",
    "VLLM_DISABLE_LOG_LOGO",
    "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE",
    "VLLM_HTTP_TIMEOUT_KEEP_ALIVE",
    "VLLM_LOGGING_COLOR",
    "VLLM_LOGGING_LEVEL",
    "VLLM_MAX_STOP_TOKEN_IDS",
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS",
    "VLLM_MOONCAKE_BOOTSTRAP_PORT",
    "VLLM_PLUGINS",
    "VLLM_ROCM_USE_AITER",
    "VLLM_ROCM_USE_AITER_RMSNORM",
    "VLLM_TUNED_CONFIG_FOLDER",
    "VLLM_USE_MODELSCOPE",
    "VLLM_USE_OINK_OPS",
    "VLLM_WORKER_MULTIPROC_METHOD",
    "VLLM_XPU_USE_SAMPLER_KERNEL",
)

_PLATFORM_EXTERNAL = (
    "ASCEND_LAUNCH_BLOCKING",
    "ASCEND_RT_VISIBLE_DEVICES",
    "CUDA_MPS_LOG_DIRECTORY",
    "CUDA_MPS_PIPE_DIRECTORY",
    "FLASHINFER_DISABLE_VERSION_CHECK",
    "HCCL_OP_EXPANSION_MODE",
    "HF_HOME",
    "HF_HUB_DISABLE_XET",
    "HF_TOKEN",
    "HIP_VISIBLE_DEVICES",
    "HUGGINGFACE_HUB_TOKEN",
    "IMAGEIO_FFMPEG_NO_PREVENT_SIGINT",
    "LMCACHE_CONFIG_FILE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "MINDIE_SD_FA_TYPE",
    "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS_NHWC",
    "MOONCAKE_CONFIG_PATH",
    "MORI_RDMA_DEVICES",
    "MUSA_VISIBLE_DEVICES",
    "MV2_COMM_WORLD_LOCAL_RANK",
    "NCCL_ASYNC_ERROR_HANDLING",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "OPENAI_API_KEY",
    "OTEL_EXPORTER_OTLP_PROTOCOL",
    "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
    "OTEL_SERVICE_NAME",
    "PYTHONPATH",
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_NPU_ALLOC_CONF",
    "QUACK_CACHE_DIR",
    "RANK",
    "RANK_ID",
    "RAY_RAYLET_PID",
    "RDMA_DEVICE_NAME",
    "SAGE_ATTN_TENSOR_LAYOUT",
    "TASK_QUEUE_ENABLE",
    "TORCHINDUCTOR_CACHE_DIR",
    "VLLM_LOCAL_RANK",
    "WORLD_SIZE",
    "XDG_CACHE_HOME",
)

_MODEL_PROMOTE = (
    "AR_DIFFUSION_KV_SCRATCH_BLOCKS_PER_BRANCH",
    "COSMOS3_SOUND_TOKENIZER_CONFIG_PATH",
    "COSMOS3_SOUND_TOKENIZER_PATH",
    "COSYVOICE3_BATCH_FLOW",
    "COSYVOICE3_CACHED_ISTFT",
    "COSYVOICE3_ESTIMATOR_ONNX",
    "COSYVOICE3_FLOW_CUDAGRAPH",
    "COSYVOICE3_FLOW_GRAPH",
    "COSYVOICE3_FLOW_GRAPH_MAX_TOTAL",
    "COSYVOICE3_FULL_RESPONSE_OPTIMIZATIONS",
    "COSYVOICE3_HIFT_GRAPH",
    "COSYVOICE3_PACKED_ATTENTION_BACKEND",
    "COSYVOICE3_PACKED_STREAMING",
    "COSYVOICE3_REFERENCE_PREFETCH",
    "COSYVOICE3_REFERENCE_WORKERS",
    "COSYVOICE3_STAGE1_NPU_GRAPH",
    "COSYVOICE3_STAGE1_NPU_GRAPH_MAX",
    "COSYVOICE3_TRT",
    "COSYVOICE3_TRT_CACHE",
    "FASTVIDEO_VSA2_TRAIN_DIR",
    "FASTVIDEO_VSA_SM100A",
    "HIGGS_AUDIO_TOKENIZER_PATH",
    "INTERNVLA_A1_COSMOS_DECODER_PATH",
    "INTERNVLA_A1_COSMOS_DIR",
    "INTERNVLA_A1_COSMOS_ENCODER_PATH",
    "INTERNVLA_A1_PROCESSOR_DIR",
    "MAGI2_DETERMINISTIC",
    "MAGI2_FLASH_ATTN_VERSION",
    "MAGI2_NORM_ROPE",
    "MIMO_AUDIO_TOKENIZER_CUDA_GRAPH",
    "MIMO_AUDIO_TOKENIZER_DEVICE",
    "MIMO_AUDIO_TOKENIZER_PATH",
    "MINICPMO_CODE2WAV_TF32",
    "NEMOTRON_VOICECHAT_LLM_PATH",
    "OMNIVOICE_CUDA_GRAPH",
    "OMNIVOICE_TF32",
    # Qwen-Image-2.1 runtime controls should migrate to typed model config.
    "QWEN21_FUSION_PRECISE",
    "STEP_AUDIO2_TOKEN2WAV_BATCHED_CFM",
    "STEP_AUDIO2_TOKEN2WAV_DEVICE_SPK",
    "STEP_AUDIO2_TOKEN2WAV_FLOAT16",
    "STEP_AUDIO2_TOKEN2WAV_SPK_TRT",
    "STEP_AUDIO2_TOKEN2WAV_TRT",
    "STEP_AUDIO2_TOKEN2WAV_TRT_CACHE_DIR",
    "STEP_AUDIO2_TOKEN2WAV_TRT_DTYPE",
    "STEP_AUDIO2_TOKEN2WAV_TRT_MAX_BATCH",
    "STEP_AUDIO2_TOKEN2WAV_TRT_MAX_CACHE_LEN",
    "STEP_AUDIO2_TOKEN2WAV_TRT_MAX_LEN",
    "VLLM_GEPARD_CHUNK_FRAMES",
    "VLLM_GEPARD_FIRST_CHUNK_FRAMES",
    "VLLM_GEPARD_LOOKBACK_FRAMES",
    "VLLM_OMNI_FISH_KVCACHE_ATTN",
    "VLLM_OMNI_H3_REFERENCE_DECODE_WORKERS",
    "VLLM_OMNI_MOSS_LOCAL_SHORT_ATTN",
    "VLLM_OMNI_MOSS_REF_ATTN",
    "VLLM_OMNI_MOSS_REF_BATCHED_TRANSFER",
    "VLLM_OMNI_MOSS_REF_BATCH_WINDOW_MS",
    "VLLM_OMNI_MOSS_REF_CACHE_ROPE",
    "VLLM_OMNI_MOSS_REF_CODES_SHARED_DIR",
    "VLLM_OMNI_MOSS_REF_COMPILE",
    "VLLM_OMNI_MOSS_REF_ENCODER_WORKERS",
    "VLLM_OMNI_MOSS_REF_FA_VERSION",
    "VLLM_OMNI_MOSS_REF_GPU_PREP",
    "VLLM_OMNI_MOSS_REF_GRAPHS",
    "VLLM_OMNI_MOSS_REF_HOST_WINDOW_MS",
    "VLLM_OMNI_MOSS_REF_INFLIGHT",
    "VLLM_OMNI_MOSS_REF_SHARED_ENCODER",
    "VLLM_OMNI_MOSS_REF_SINGLETON_BUCKET_MS",
    "VLLM_OMNI_MOSS_REF_SKIP_PADDED_QUERY_MASK",
    "VLLM_OMNI_MOSS_REF_STREAM_PRIORITY",
    "VLLM_OMNI_SANA_WM_CAMPREP_COMPILE",
    "VLLM_OMNI_SANA_WM_STAGE1_TEXT_ENCODER",
    "VLLM_OMNI_SEEDVR2_LONG_JOB_TTL_SECONDS",
    "VLLM_OMNI_SEEDVR2_LONG_MAX_UPLOAD_BYTES",
    "VLLM_OMNI_SEEDVR2_LONG_MAX_WINDOW",
    "VLLM_OMNI_SEEDVR2_LONG_OUTPUT_DIR",
    "VLLM_OMNI_SEEDVR2_MAX_FRAMES",
    "VLLM_OMNI_SEEDVR2_SHARDED_CLIP_PIXELS",
    "VLLM_OMNI_SEEDVR2_SHARDED_FRAME_PIXELS",
    "VLLM_OMNI_SENSENOVA_PAGED_DECODE",
    "VLLM_OMNI_WAN_VAE_ENCODE_MARGIN",
    "VLLM_OMNI_WAN_VAE_ENCODE_SPLIT",
    "YUE2_VAE",  # VAE checkpoint selection belongs in typed model configuration.
    # Intel XPU: MiniMax-H3 video VAE decoder fast paths.
    "H3_VAE_COMPILE",
    "H3_VAE_FP16_WEIGHTS",
    "H3_VAE_XEFMHA",
    "VLLM_OMNI_H3_VAE_ENCODE_BF16",
    "VLLM_OMNI_H3_VAE_ENCODER_FASTPATH",
    # Wan2.2 S2V: =1 quantizes the audio injector with the DiT's quant config (default off).
    "VLLM_OMNI_S2V_QUANT_AUDIO_INJECTOR",
    # Intel XPU: SAGE_ATTN / SAGE_ATTN_3 on deepklox, DeepSymm / Sage V3 ring attention.
    # SAGE_ATTN_PRECISION selects every kernel and precision (platforms/xpu/attention/precision.py).
    "SAGE_ATTN_PRECISION",
    "SAGE_ATTN_FORCE_SDPA_BLOCKS",
    "VLLM_OMNI_RING_COMM_TRANSPORT",
)

_MODEL_REQUEST_SCOPE = (
    "MAGI2_NEGATIVE_PROMPT",
    "STEP_AUDIO2_DEFAULT_PROMPT_WAV",
    "VLLM_GEPARD_END_FADE_MS",
    "VLLM_GEPARD_END_SILENCE_MS",
    "VLLM_GEPARD_GREEDY",
)

_MODEL_EXTERNAL = (
    # The MiniMax H3 checkpoint controls compilation of its native decoder RoPE.
    "MINIMAX_H3_VAE_DECODER_VIT_ROPE_TORCH_COMPILE",
)

_MODEL_INTERNALIZE = (
    "COSYVOICE3_BATCH_FLOW_DEBUG",
    "COSYVOICE3_F0_ON_CPU",
    "COSYVOICE3_REFERENCE_CACHE_DEBUG",
    "DZ_PHASE_TIMING",
    "MAGI2_ALLOW_UNSUPPORTED_TOPOLOGY",
    "MAGI2_ROUTER_BIAS_SOURCE",
    "NEMOTRON_VOICECHAT_DEBUG_FUNCTION_TIMELINE",
    "VLLM_OMNI_CODE2WAV_STATS",
    # CI-only fallback for memory-constrained MOSS Realtime qualification.
    "VLLM_OMNI_MOSS_REALTIME_REF_ENCODER_DEVICE",
    "VLLM_OMNI_QWEN_VISUAL_DEBUG_DIR",
    "VLLM_OMNI_QWEN3_CODE2WAV_BATCH_STATS",
    "VLLM_OMNI_QWEN3_CODE2WAV_BATCH_STATS_LOG_EVERY",
    "VLLM_OMNI_QWEN3_CODE2WAV_CUDAGRAPH_STATS",
    "VLLM_OMNI_QWEN3_CODE2WAV_CUDAGRAPH_STATS_FILE",
    "VLLM_OMNI_QWEN3_CODE2WAV_CUDAGRAPH_STATS_LOG_EVERY",
    "VLLM_AURA_SENTENCE_TTS",
)

_MODEL_DEPRECATE_REMOVE = (
    "HIGGS_AUDIO_V2_TOKENIZER_PATH",
    "MINICPMO_TOKEN2WAV_TRT",
    "MINICPMO_TOKEN2WAV_TRT_CACHE",
    "MINICPMO_TOKEN2WAV_TRT_DTYPE",
    "VLLM_OMNI_H3_VAE_ENCODER_FUSION",
    "VLLM_OMNI_LINGBOT_ACTION_ROOT",
    "VLLM_OMNI_VAE_ENCODE_LEGACY_PREP",
    "VLLM_OMNI_VAE_LEGACY_TEMPORAL",
    "VLLM_OMNI_VOXCPM_CODE_PATH",
    "XCODEC1_PATH",
    "model_stage",
)

_BENCHMARK_TRANSITIONAL = (
    "DAILY_OMNI_EXTRACT_MODE",
    "DAILY_OMNI_SAVE_EVAL_ITEMS",
    "SOVBENCH_O_SAVE_EVAL_ITEMS",
    "MAX_NUM_FRAMES",
    "SEED_TTS_EVAL_DEVICE",
    "SEED_TTS_HF_WHISPER_MODEL",
    "SEED_TTS_SIM_DEVICE",
    "SEED_TTS_SIM_EVAL",
    "SEED_TTS_UTMOS_DEVICE",
    "SEED_TTS_UTMOS_EVAL",
    "SEED_TTS_UTMOS_HF_REPO",
    "SEED_TTS_UTMOS_JIT_FILE",
    "SEED_TTS_WAVLM_MAX_SECONDS",
    "SEED_TTS_WAVLM_MIN_SAMPLES",
    "SEED_TTS_WAVLM_MODEL",
    "SEED_TTS_WER_EVAL",
    "SEED_TTS_WER_SAVE_AUDIO_DIR",
    "SEED_TTS_WER_SAVE_ITEMS",
    "VIDEOMME_SAVE_EVAL_ITEMS",
    "VLLM_DAILY_OMNI_MEDIA_REPO",
    "VLLM_OMNI_BENCH_AUDIO_CHANNELS",
    "VLLM_OMNI_BENCH_AUDIO_CONTINUITY_THRESHOLD_S",
    "VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE",
    "VLLM_OMNI_BENCH_SAVE_AUDIO_DIR",
    "VLLM_SOVBENCH_O_JSONL",
)

_INTERNAL = (
    "VLLM_OMNI_STATIC_SHAPE_V2",
    "VLLM_OMNI_TALKER_FIRST_AUDIO",
    "VLLM_OMNI_CONNECTOR_RECV_POLL_MS",
    "VLLM_OMNI_SHM_WAKEUP",
    "VLLM_OMNI_DLO_DP_WAVE_TIMEOUT",
    "VLLM_OMNI_GROUP_NORM_SPLIT_WAVES",
    "VLLM_OMNI_REPLICA_ID",
    # Removed in vLLM v0.16.0. Omni reads it only to emit a migration warning;
    # it does not enable profiling or register /start_profile.
    "VLLM_TORCH_PROFILER_DIR",
)

_REDACTED = frozenset(
    {
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "OPENAI_API_KEY",
    }
)


def _build_inventory() -> Mapping[str, EnvironmentVariableClassification]:
    inventory: dict[str, EnvironmentVariableClassification] = {}

    def add(
        names: tuple[str, ...],
        category: EnvironmentVariableCategory,
        disposition: ModelEnvironmentVariableDisposition | None = None,
    ) -> None:
        for name in names:
            if name in inventory:
                raise ValueError(f"Environment variable {name!r} is classified more than once")
            inventory[name] = EnvironmentVariableClassification(
                name=name,
                category=category,
                model_disposition=disposition,
                redact_value=name in _REDACTED,
            )

    add(_PUBLIC_OMNI, EnvironmentVariableCategory.PUBLIC_OMNI)
    add(_INHERITED_VLLM, EnvironmentVariableCategory.INHERITED_VLLM)
    add(_PLATFORM_EXTERNAL, EnvironmentVariableCategory.PLATFORM_EXTERNAL)
    add(
        _MODEL_PROMOTE,
        EnvironmentVariableCategory.MODEL_SPECIFIC,
        ModelEnvironmentVariableDisposition.PROMOTE,
    )
    add(
        _MODEL_REQUEST_SCOPE,
        EnvironmentVariableCategory.MODEL_SPECIFIC,
        ModelEnvironmentVariableDisposition.REQUEST_SCOPE,
    )
    add(
        _MODEL_EXTERNAL,
        EnvironmentVariableCategory.MODEL_SPECIFIC,
        ModelEnvironmentVariableDisposition.EXTERNAL,
    )
    add(
        _MODEL_INTERNALIZE,
        EnvironmentVariableCategory.MODEL_SPECIFIC,
        ModelEnvironmentVariableDisposition.INTERNALIZE,
    )
    add(
        _MODEL_DEPRECATE_REMOVE,
        EnvironmentVariableCategory.MODEL_SPECIFIC,
        ModelEnvironmentVariableDisposition.DEPRECATE_REMOVE,
    )
    add(_BENCHMARK_TRANSITIONAL, EnvironmentVariableCategory.BENCHMARK_TRANSITIONAL)
    add(_INTERNAL, EnvironmentVariableCategory.INTERNAL)
    return MappingProxyType(dict(sorted(inventory.items())))


# All reviewed environment-variable names, indexed by exact name. This is
# classification metadata, not the executable value registry used by
# ``vllm.envs``.
ENVIRONMENT_VARIABLE_INVENTORY: Mapping[str, EnvironmentVariableClassification] = _build_inventory()
