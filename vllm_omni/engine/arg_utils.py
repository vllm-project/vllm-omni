# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import json
import os
import tempfile
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, field, fields
from typing import Any, Literal, cast

from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.logger import init_logger
from vllm.transformers_utils.repo_utils import file_or_path_exists

from vllm_omni.config import OmniModelConfig
from vllm_omni.config.watermarking import WatermarkConfig
from vllm_omni.outputs.output_modality import OutputModality
from vllm_omni.platforms import current_omni_platform
from vllm_omni.plugins import load_omni_general_plugins
from vllm_omni.worker.omni_connector_validation import validate_worker_omni_connector

logger = init_logger(__name__)

# Stage ids are non-negative, so this filter never matches a stage id; it must never be used as an index.
# We use this as a sentinel value for --stage-id none to indicate all stages should be launched remotely.
FRONTEND_ONLY_ID_FILTER = -1


def is_frontend_only(single_stage_id_filter: int | None) -> bool:
    """Return whether the stage filter asks the head to launch no local stage."""
    return single_stage_id_filter == FRONTEND_ONLY_ID_FILTER


# Maps model architecture names to their HuggingFace model_type values.
# Used when auto-injecting hf_overrides for models with missing config.json.
_ARCH_TO_MODEL_TYPE: dict[str, str] = {
    "ChatterboxForConditionalGeneration": "chatterbox",
    "Confucius4TTSS2ADecoder": "confucius4_tts",
    "Confucius4TTSTalkerForConditionalGeneration": "confucius4_tts",
    "CosyVoice3Model": "cosyvoice3",
    "GLMTTSForConditionalGeneration": "glm_tts",
    "IndexTTS2S2MelDecoder": "indextts2",
    "IndexTTS2TalkerForConditionalGeneration": "indextts2",
    "IndexTTS25S2MelDecoder": "indextts2_5",
    "IndexTTS25TalkerForConditionalGeneration": "indextts2_5",
    "MagentaRT3ForConditionalGeneration": "magenta_realtime_3",
    "MisoTTSTalkerForConditionalGeneration": "miso_tts",
    "MisoTTSMimiDecoder": "miso_tts",
    "OmniVoiceModel": "omnivoice",
    # SenseNova-Vision-7B-MoT ships a metadata-only config.json (no model_type,
    # no architectures). It is a BAGEL-fork, so model_type=bagel resolves the
    # vLLM BagelConfig class; the real QCenet/SigLIP params live in sibling
    # llm_config.json / vit_config.json which _patch_empty_hf_config merges in.
    "OmniSenseNovaVisionForConditionalGeneration": "bagel",
    # PersonaPlex ships an empty config.json, so create_model_config() must patch
    # model_type=personaplex from the arch name or the staged pipeline can't load
    # the HF config without manual overrides.
    "PersonaPlexTalkerForConditionalGeneration": "personaplex",
    "PersonaPlexCode2Wav": "personaplex",
    # NemotronVoiceChat ships a NeMo-style config.json without model_type;
    # create_model_config() patches model_type=nemotron_voicechat from the arch.
    "NemotronVoiceChatThinkerForConditionalGeneration": "nemotron_voicechat",
    "NemotronVoiceChatTalkerForConditionalGeneration": "nemotron_voicechat",
    "NemotronVoiceChatCode2Wav": "nemotron_voicechat",
    "VoxCPM2TalkerForConditionalGeneration": "voxcpm2",
    "AuraQwen3VLForConditionalGeneration": "qwen3_vl",
    "AuraQwen3_5ForConditionalGeneration": "qwen3_5",
}

# Model types whose official Hub repo ships no config.json, so
# ``_patch_empty_hf_config`` writes one for a Hub id as well as for a local
# directory instead of letting transformers fail on the missing file.
_CONFIG_LESS_MODEL_TYPES: frozenset[str] = frozenset({"chatterbox", "magenta_realtime_3", "miso_tts"})

# Model types whose local bundles may hold only checkpoint files; a missing
# config.json is patched for a local directory only.
_LOCAL_BUNDLE_MODEL_TYPES: frozenset[str] = frozenset({"indextts2_5", "confucius4_tts"})

# Maps model architecture names to tokenizer subfolder paths within HF repos.
_TOKENIZER_SUBFOLDER_MAP: dict[str, str] = {
    "CosyVoice3Model": "CosyVoice-BlankEN",
    "GLMTTSForConditionalGeneration": "vq32k-phoneme-tokenizer",
}


def _register_omni_hf_configs() -> None:
    try:
        from transformers import AutoConfig

        from vllm_omni.model_executor.models.alpamayo2_edge.configuration_alpamayo2_edge import (
            Alpamayo2EdgeConfig,
        )
        from vllm_omni.model_executor.models.alpamayo2_super.configuration_alpamayo2_super import (
            Alpamayo2SuperConfig,
        )
        from vllm_omni.model_executor.models.breeze_tts_2.configuration_breeze import BreezeConfig
        from vllm_omni.model_executor.models.confucius4_tts.configuration_confucius4_tts import (
            Confucius4Config,
            Confucius4TTSConfig,
        )
        from vllm_omni.model_executor.models.indextts2.configuration_indextts2 import (
            IndexTTS2Config,
            IndexTTS25Config,
        )
        from vllm_omni.model_executor.models.ming3_tts.config_ming3_tts import (
            LingV3TTSConfig,
            Ming3TTSConfig,
        )
        from vllm_omni.model_executor.models.ming_tts.config_ming_tts import (
            MingDenseConfig,
            MingMoeConfig,
        )
        from vllm_omni.model_executor.models.moss_tts.configuration_moss_tts import (
            MossTTSLocalConfig,
            MossTTSRealtimeConfig,
        )
        from vllm_omni.model_executor.models.nemotron_voicechat.configuration_nemotron_voicechat import (
            NemotronVoiceChatConfig,
        )
        from vllm_omni.model_executor.models.personaplex.configuration_personaplex import (
            PersonaPlexConfig,
        )
        from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import (
            Qwen3TTSConfig,
        )
        from vllm_omni.transformers_utils.configs.chatterbox import ChatterboxConfig
        from vllm_omni.transformers_utils.configs.cosyvoice3 import CosyVoice3Config
        from vllm_omni.transformers_utils.configs.glm_tts import GLMTTSConfig
        from vllm_omni.transformers_utils.configs.magenta_realtime_3 import MagentaRealtime3Config
        from vllm_omni.transformers_utils.configs.ming3_audio import (
            BailingMoeV3AudioConfig,
        )
        from vllm_omni.transformers_utils.configs.omnivoice import OmniVoiceConfig
        from vllm_omni.transformers_utils.configs.realtime_venus import RealtimeVenusOmniConfig
        from vllm_omni.transformers_utils.configs.voxcpm2 import VoxCPM2Config
    except Exception as exc:  # pragma: no cover - best-effort optional registration
        logger.warning("Skipping omni HF config registration due to import error: %s", exc)
        return

    # Register with both transformers AutoConfig and vLLM's config registry
    # so models with empty/missing config.json (e.g. CosyVoice3) can be
    # resolved when model_type is injected via hf_overrides.
    try:
        from vllm.transformers_utils.config import _CONFIG_REGISTRY
    except ImportError:
        _CONFIG_REGISTRY = None

    for model_type, config_cls in [
        ("alpamayo2_edge", Alpamayo2EdgeConfig),
        ("alpamayo2_super", Alpamayo2SuperConfig),
        ("breeze", BreezeConfig),
        ("confucius4", Confucius4Config),
        ("confucius4_tts", Confucius4TTSConfig),
        ("dense", MingDenseConfig),
        ("bailingmm", MingMoeConfig),
        ("ming3_tts", Ming3TTSConfig),
        ("lingv3_tts", LingV3TTSConfig),
        ("indextts2", IndexTTS2Config),
        ("indextts2_5", IndexTTS25Config),
        ("moss_tts_local", MossTTSLocalConfig),
        ("moss_tts_realtime", MossTTSRealtimeConfig),
        ("qwen3_tts", Qwen3TTSConfig),
        ("personaplex", PersonaPlexConfig),
        ("bailing_moe_v3_audio", BailingMoeV3AudioConfig),
        ("nemotron_voicechat", NemotronVoiceChatConfig),
        ("cosyvoice3", CosyVoice3Config),
        ("glm_tts", GLMTTSConfig),
        ("omnivoice", OmniVoiceConfig),
        ("voxcpm2", VoxCPM2Config),
        ("chatterbox", ChatterboxConfig),
        ("realtime_venus_omni", RealtimeVenusOmniConfig),
        ("magenta_realtime_3", MagentaRealtime3Config),
    ]:
        try:
            AutoConfig.register(model_type, config_cls)
        except ValueError:
            # Already registered elsewhere; ignore.
            pass
        if _CONFIG_REGISTRY is not None and model_type not in _CONFIG_REGISTRY:
            _CONFIG_REGISTRY[model_type] = config_cls


def register_omni_models_to_vllm():
    from vllm.model_executor.models import ModelRegistry

    from vllm_omni.model_executor.models.registry import _OMNI_MODELS

    _register_omni_hf_configs()

    # Unconditionally (re)register every omni arch into the upstream global
    # ModelRegistry: vLLM 0.27 added some omni archs (e.g.
    # Qwen3OmniMoeForConditionalGeneration) to its own registry, but resolves
    # them to upstream classes that lack omni features (e.g.
    # buffer_realtime_audio for the realtime endpoint). Registering here
    # overwrites those entries with the vllm-omni classes, which is the
    # behavior entrypoints resolving through the global registry rely on
    # (and matches OmniModelRegistry's omni-wins ordering).
    for arch, (mod_folder, mod_relname, cls_name) in _OMNI_MODELS.items():
        ModelRegistry.register_model(arch, f"vllm_omni.model_executor.models.{mod_folder}.{mod_relname}:{cls_name}")

    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

    from vllm_omni.model_executor.models.higgs_audio_v3.spec_config import (
        HIGGS_AUDIO_SPEC_METHOD,
        HiggsAudioSpeculatorConfig,
    )

    register_speculative_method(HIGGS_AUDIO_SPEC_METHOD, HiggsAudioSpeculatorConfig)

    # Register omni-specific reasoning parsers (e.g., step_audio).
    import vllm_omni.reasoning  # noqa: F401


def _build_lmcache_connector_config(lmcache_config: dict) -> dict:
    """Build a single LMCache connector config from omni_kv_config."""
    lmcache_extra: dict = {}
    if isinstance(lmcache_config, dict):
        for key, value in lmcache_config.items():
            prefixed = key if key.startswith("lmcache.") else f"lmcache.{key}"
            lmcache_extra[prefixed] = value
    # Omni stages need hidden states alongside KV; enable by default so the
    # HiddenStateStore is created. User can override via lmcache_config.
    lmcache_extra.setdefault("lmcache.enable_hidden_state_cache", True)
    _warn_if_hidden_state_pool_undersized(lmcache_extra)
    return {
        # Same connector name as upstream's registry entry, resolved through omni's
        # module path: the wrapper answers lmcache's "was this request resumed from
        # preemption?" check for the vLLM versions that dropped
        # CachedRequestData.resumed_req_ids. See vllm_omni.engine.lmcache_connector.
        "kv_connector": "LMCacheConnectorV1",
        "kv_connector_module_path": "vllm_omni.engine.lmcache_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": lmcache_extra,
    }


def _warn_if_hidden_state_pool_undersized(lmcache_extra: dict) -> None:
    """Warn when hidden states will be evicted before the KV they belong to.

    The two pools evict independently, so a smaller hidden-state pool drops rows
    whose KV is still resident. The engine then skips a prefill it cannot supply
    conditioning for, and the request silently degrades.
    """
    # LMCache's own defaults are already undersized, so an absent key is the
    # case worth warning about rather than one to skip.
    hs_size = lmcache_extra.get("lmcache.max_hidden_state_cpu_size", 2.0)
    kv_size = lmcache_extra.get("lmcache.max_local_cpu_size", 5.0)
    try:
        if float(hs_size) >= float(kv_size):
            return
    except (TypeError, ValueError):
        return
    logger.warning(
        "max_hidden_state_cpu_size (%s GB) is smaller than max_local_cpu_size "
        "(%s GB): hidden states will be evicted while their KV survives, and "
        "those requests fall back to a partial restore.",
        hs_size,
        kv_size,
    )


def _set_lmcache_env(args: "OmniEngineArgs") -> None:
    """Set LMCACHE_CONFIG_FILE env var from omni_kv_config if present."""
    if not args.omni_kv_config:
        return
    kv_store = args.omni_kv_config.get("kv_store_config", {}) if isinstance(args.omni_kv_config, dict) else {}
    lmcache_config = kv_store.get("lmcache_config")
    if isinstance(lmcache_config, dict):
        config_file = lmcache_config.get("config_file")
        if config_file and isinstance(config_file, str) and config_file.strip():
            os.environ["LMCACHE_CONFIG_FILE"] = config_file.strip()


def _map_offload_config(args: "OmniEngineArgs") -> None:
    """Map omni_kv_config to vLLM's KV transfer infrastructure."""
    if not args.omni_kv_config:
        return
    kv_store = args.omni_kv_config.get("kv_store_config", {}) if isinstance(args.omni_kv_config, dict) else {}

    lmcache_config = kv_store.get("lmcache_config")
    mooncake_config = kv_store.get("mooncake_config")

    if mooncake_config is not None:
        from vllm.config.kv_transfer import KVTransferConfig

        from vllm_omni.distributed.kv_transfer.mooncake.config import (
            CONNECTOR_MODULE,
            CONNECTOR_NAME,
            EXTRA_CONFIG_KEY,
            MooncakeConfig,
        )

        if "lmcache_config" in kv_store:
            raise ValueError("Select either mooncake_config or lmcache_config, not both")
        config = MooncakeConfig.from_dict(mooncake_config)
        if args.kv_transfer_config is not None:
            raise ValueError("mooncake_config cannot be combined with an explicit kv_transfer_config")
        if kv_store.get("kv_role", "kv_both") != "kv_both":
            raise ValueError("Mooncake KV/HS caching requires kv_role=kv_both")

        if args.enable_prefix_caching is None:
            args.enable_prefix_caching = False
        args.kv_transfer_config = KVTransferConfig(
            kv_connector=CONNECTOR_NAME,
            kv_connector_module_path=CONNECTOR_MODULE,
            kv_connector_extra_config={EXTRA_CONFIG_KEY: config.to_dict()},
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
        )
        logger.info("[Omni] kv_transfer_config: kv_connector=%s", CONNECTOR_NAME)
        return

    if lmcache_config:
        # LMCacheConnectorV1 only (OffloadingConnector removed due to
        # per-step CPU overhead; LMCache handles CPU KV offloading).
        entry = _build_lmcache_connector_config(lmcache_config)

        from vllm.config.kv_transfer import KVTransferConfig

        kv_role = kv_store.get("kv_role", "kv_both")
        args.kv_transfer_config = KVTransferConfig(
            kv_connector=entry["kv_connector"],
            kv_connector_module_path=entry.get("kv_connector_module_path"),
            kv_connector_extra_config=entry.get("kv_connector_extra_config", {}),
            kv_role=kv_role,
        )

        logger.info(
            "[Omni] kv_transfer_config: kv_connector=%s",
            args.kv_transfer_config.kv_connector,
        )


@dataclass
class OmniEngineArgs(EngineArgs):
    """Engine arguments for omni models, extending base EngineArgs.
    Adds omni-specific configuration fields for multi-stage pipeline
    processing and output type specification.
    Args:
        stage_id: Identifier for the stage in a multi-stage pipeline.
            Defaults to 0 for per-stage engine construction. The CLI-level
            single-stage selector remains optional on the parsed argparse
            namespace and should not be forwarded as a nullable per-stage
            engine argument.
        model_stage: Stage type identifier, e.g., "thinker" or "talker"
            (default: "thinker")
        model_arch: Model architecture name
            (default: "Qwen2_5OmniForConditionalGeneration")
        engine_output_type: Optional output type specification for the engine.
            Used to route outputs to appropriate processors (e.g., "image",
            "audio", "latent", "token_ids"). If None, output type is inferred.
        hf_config_name: Optional key for HF config subkey to be extracted
            for this stage, e.g., talker_config; If None, the default
            HF config will be used.
        custom_process_next_stage_input_func: Optional path to a custom function for processing
            inputs from previous stages
            If None, default processing is used.
        stage_connector_spec: Extra configuration for stage connector
        async_chunk: If set to True, perform async chunk
        session_mode: Request lifecycle mode, either turn-based or duplex
        worker_type: Model Type, e.g., "ar" or "generation"
        scheduling_metadata_adapter: Optional dotted path of a runner-side
            adapter that translates incoming payload metadata into typed
            scheduler-visible updates. If None, the default adapter is used.
        task_type: Model-defined startup task type. Consumers validate the
            supported values and decide whether it selects request behavior,
            task-specific weights, or both.
        omni_master_address: TCP address that the OmniMasterServer (running
            inside AsyncOmniEngine) listens on for engine core registrations.
            Required when single-stage mode is active.
        omni_master_port: TCP port for the OmniMasterServer registration
            socket.  Required when single-stage mode is active.
        output_modalities: Optional list of output modality names to enable
            (e.g. ["text", "audio"]). If None, all modalities supported by
            the model are used.
        log_stats: Whether to log engine statistics. Defaults to False.
        custom_pipeline_args: Dictionary of arguments passed through to the
            diffusion pipeline. When it contains ``pipeline_class``, it triggers
            custom pipeline initialization.
    """

    stage_id: int = 0
    model_stage: str = "thinker"
    model_arch: str | None = None
    engine_output_type: str | None = None
    final_output: bool = False
    has_downstream_stages: bool = True
    hf_config_name: str | None = None
    custom_process_next_stage_input_func: str | None = None
    requires_full_payload_input: bool = False
    stage_connector_spec: dict[str, Any] = field(default_factory=dict)
    subtalker_sampling_params: dict[str, Any] | None = None
    silence_ban_frames: int = 0
    async_chunk: bool = False
    session_mode: str = "turn"
    retains_state_across_chunks: bool = False
    supports_pending_generation: bool = False
    supports_running_prefix_cache_reset: bool = True
    recompute_preemption: Literal["allow", "fail"] = "allow"
    use_v2_model_runner: bool = True
    supports_native_mrv2_data_plane: bool = False
    supports_duplex_mrv2: bool = False
    duplex_verifier_method: str | None = None
    supports_resumable_speech: bool = False
    supports_live_sessions: bool = False
    # WS-A: Stage-1 active stream slots. 0 = legacy preempt-everything.
    # Must be declared here so engine_args dict propagation does not silently
    # drop the value when constructing OmniEngineArgs from kwargs.
    active_stream_window: int = 0
    # Engine admission is the single source of truth for per-stage pools of
    # model-owned streaming state (codec, decoder, and similar resources).
    duplex_max_sessions: int = 1
    omni_kv_config: dict | None = None
    dit_load_aware_config: dict[str, Any] | None = None
    quantization_config: Any | None = None
    force_cutlass_fp8: bool | None = None
    diffusion_flashinfer_autotune: bool | None = None
    worker_type: str | None = None
    scheduling_metadata_adapter: str | None = None
    scheduler_window_policy: str | None = None
    supports_local_pd_rotation: bool | None = None
    # Dotted path of a per-stage pooling-output decoder applied worker-side.
    pooling_output_decoder: str | None = None
    task_type: str | None = None
    worker_cls: str = None  # type: ignore[assignment]  # Upstream default is "auto"; omni resolves
    # in __post_init__ based on worker_type (ar/generation), so None is safe here.
    enable_sleep_mode: bool = False
    omni: bool = False
    # Diffusion request-mode batch admission (forwarded to OmniDiffusionConfig).
    request_batch_max_wait_ms: float | None = None
    fa_deterministic: bool = False
    # Tensor-parallel degree for the diffusion text encoder (forwarded to
    # DiffusionParallelConfig via the generic diffusion fallback). Declared
    # here so ``from_cli_args`` field filtering keeps ``--text-encoder-tp-size``
    # for library callers (#7564); registered pipelines may consume it through
    # their own stage_cli_aliases or deploy YAML.
    text_encoder_tp_size: int | None = None
    # The rest of the diffusion block is owned by ``OrchestratorArgs`` for
    # top-level CLI parsing and deploy redistribution, but stage engines
    # consume the same keys. Declared here for the same reason as
    # ``text_encoder_tp_size`` above: ``from_cli_args`` keeps only dataclass
    # fields, so an undeclared knob is silently dropped before it reaches the
    # diffusion stage (#8503). The parallel knobs of #8037 are covered by
    # #8041; ``enable_ar_profiler``/``log_file``/``replica_id``/
    # ``omni_replica_address`` stay orchestrator-only. Mirrored in
    # ``SHARED_FIELDS`` since both classes now declare them.
    num_gpus: int | None = None
    model_class_name: str | None = None
    weight_backend: str | None = None
    hsdp_weight_load_strategy: str | None = None
    diffusion_load_format: str | None = None
    lora_path: list[str] | None = None
    lora_backend: str | None = None
    lora_application: str | None = None
    lora_scale: float | None = None
    enable_moe_lora: bool | None = None
    diffusers_load_kwargs: str | None = None
    diffusers_call_kwargs: str | None = None
    diffusion_quantization_config: str | None = None
    diffusion_attention_backend: str | None = None
    fastvideo_vsa_topk: int | None = None
    diffusion_attention_config: str | None = None
    diffusion_attention_schedule: dict[str, Any] | None = None
    diffusion_compile_granularity: str | None = None
    diffusion_compile_dynamic: bool | None = None
    enable_cuda_graph_decode: bool | None = None
    cuda_graph_persistent_decode: bool | None = None
    enable_cfg_batching: bool | None = None
    cache_backend: str | None = None
    cache_config: str | None = None
    video_output_transport: dict[str, object] | None = None
    enable_cache_dit_summary: bool | None = None
    enable_execution_summary: bool | None = None
    step_execution: bool | None = None
    vae_use_slicing: bool | None = None
    vae_use_tiling: bool | None = None
    vae_stack_tiles: bool | None = None
    vae_tile_auto_batch: bool | None = None
    vae_tile_graph: bool | None = None
    vae_fast_path: str | None = None
    vae_encode_fast_path: str | None = None
    enable_multithread_weight_load: bool | None = None
    enable_broadcast_weight_load: bool | None = None
    num_weight_load_threads: int | None = None
    diffusion_offload_config: dict[str, Any] | None = None
    enable_cpu_offload: bool | None = None
    enable_layerwise_offload: bool | None = None
    enable_distributed_layerwise_offload: bool | None = None
    enable_submodule_offload: bool | None = None
    dlo_use_allgather: bool | None = None
    dlo_resident_layers: int | None = None
    host_weight_runtime_mode: str | None = None
    host_weight_runtime_root: str | None = None
    dlo_host_registration_limit_gib: float | None = None
    boundary_ratio: float | None = None
    flow_shift: float | None = None
    diffusion_kv_cache_dtype: str | None = None
    diffusion_kv_cache_skip_steps: str | None = None
    diffusion_kv_cache_skip_layers: str | None = None
    default_sampling_params: str | None = None
    max_generated_image_size: int | None = None
    tts_max_instructions_length: int | None = None
    enable_diffusion_pipeline_profiler: bool | None = None
    # Diffusion parallel knobs registered by the serve CLI (``--usp``,
    # ``--ulysses-mode``, ``--ring-degree``, ``--allgather-degree``,
    # ``--use-hsdp``, ``--hsdp-*``, ``--cfg-parallel-size``,
    # ``--vae-patch-parallel-size``, ``--vae-parallel-mode``) and consumed by
    # ``DiffusionParallelConfig`` through the generic diffusion fallback.
    # Declared here for the same reason as ``text_encoder_tp_size`` above:
    # ``from_cli_args`` keeps only dataclass fields, so an undeclared knob is
    # silently reset to its default (#7652). They are also listed in
    # SHARED_FIELDS because this change declares them on both classes, and
    # invariant 1 below requires the overlap to stay a subset of that set.
    ulysses_degree: int | None = None
    ulysses_mode: str | None = None
    ulysses_overlap_chunks: int | None = None
    ulysses_a2a_backend: str | None = None
    ring_degree: int | None = None
    allgather_degree: int | None = None
    use_hsdp: bool | None = None
    hsdp_shard_size: int | None = None
    hsdp_replicate_size: int | None = None
    hsdp_shard_layers: int | None = None
    cfg_parallel_size: int | None = None
    vae_patch_parallel_size: int | None = None
    vae_parallel_mode: str | None = None

    @classmethod
    def _add_omni_specific_args(cls, parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        try:
            parser.add_argument("--omni", action="store_true", default=False, help="Enable Omni engine features.")
        except argparse.ArgumentError:
            pass
        try:
            parser.add_argument(
                "--enable-sleep-mode", action="store_true", default=False, help="Enable GPU memory pool for sleep mode."
            )
        except argparse.ArgumentError:
            pass
        return parser

    omni_master_address: str | None = None
    omni_master_port: int | None = None
    # OmniCoordinator integration knobs (process-local).
    omni_dp_size_local: int = 1
    omni_lb_policy: str = "random"
    omni_heartbeat_timeout: float = 30.0
    output_modalities: list[str] | None = None
    log_stats: bool = False
    custom_pipeline_args: dict[str, Any] | None = None
    has_sampling_extra_args: bool = False
    sampling_extra_args_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.use_v2_model_runner:
            raise ValueError("Model Runner V1 is not supported with vLLM 0.34")
        if self.worker_cls in (None, "auto"):
            if self.worker_type == "ar":
                self.worker_cls = current_omni_platform.get_omni_ar_worker_cls()
            elif self.worker_type == "generation":
                self.worker_cls = current_omni_platform.get_omni_generation_worker_cls()
        load_omni_general_plugins()

        connector_extra = self.stage_connector_spec.get("extra")
        connector_role = connector_extra.get("role") if isinstance(connector_extra, dict) else None
        needs_connector = bool(
            self.requires_full_payload_input or self.custom_process_next_stage_input_func or connector_role is not None
        )
        validate_worker_omni_connector(self.worker_cls, needs_connector)
        _map_offload_config(self)
        _set_lmcache_env(self)
        super().__post_init__()

    def _ensure_omni_models_registered(self):
        if hasattr(self, "_omni_models_registered"):
            return True
        register_omni_models_to_vllm()
        self._omni_models_registered = True
        return True

    def _patch_empty_hf_config(self, model_type: str) -> None:
        """For models with empty config.json (e.g. CosyVoice3), create a
        patched config in a temp directory with model_type set so that
        transformers AutoConfig.from_pretrained can resolve the config class.
        Sets self.hf_config_path to point to the patched directory."""
        try:
            from transformers import PretrainedConfig

            config_dict, _ = PretrainedConfig.get_config_dict(self.model)
            if config_dict.get("model_type"):
                return  # config.json already has model_type, no patching needed
        except Exception:
            # Some local native TTS bundles (IndexTTS 2.5, Confucius4-TTS) only
            # contain checkpoint files and no HuggingFace config.json. Keep this
            # exception model-scoped so other loader failures retain vLLM's
            # normal error path.
            # Chatterbox's Hub repo ships none either, so its Hub id is patched
            # too, but only when the file is absent: a failure to load an
            # existing one stays on that error path.
            if model_type in _CONFIG_LESS_MODEL_TYPES:
                if file_or_path_exists(self.model, "config.json", revision=self.revision):
                    return
            elif model_type not in _LOCAL_BUNDLE_MODEL_TYPES or not os.path.isdir(self.model):
                return
            elif os.path.lexists(os.path.join(self.model, "config.json")):
                return
            config_dict = {}

        # Create a temp dir with a patched config.json
        temp_dir = tempfile.mkdtemp(prefix="omni_hf_config_")
        config_dict["model_type"] = model_type
        config_dict.setdefault("architectures", [self.model_arch])
        with open(os.path.join(temp_dir, "config.json"), "w") as f:
            json.dump(config_dict, f)
        self.hf_config_path = temp_dir
        self._temp_config_dir = temp_dir
        logger.info("Patched empty HF config with model_type=%s at %s", model_type, temp_dir)

    def _merge_sensenova_split_configs(self) -> None:
        """Merge SenseNova-Vision-7B-MoT's llm_config.json / vit_config.json
        into the current patched config directory as nested llm_config/
        vit_config keys so BagelConfig can build the real sub-configs."""
        # TODO: maybe create a new HF checkpoint with merged config will be better than merge it on the fly every time.
        from vllm_omni.model_executor.models.sensenova_vision.configuration_sensenova_vision import (
            merge_sensenova_split_configs,
        )

        merge_sensenova_split_configs(self.model, self.hf_config_path)

    def _ensure_sensenova_preprocessor_config(self) -> None:
        """Make sure the AR stage's checkpoint dir ships a BAGEL-compatible
        ``preprocessor_config.json``.

        The SenseNova-Vision-7B-MoT checkpoint ships no
        ``preprocessor_config.json`` (BAGEL does), and stage-0 (AR thinker)
        loads ``OmniBagelProcessor`` from ``model_config.model`` during
        MultiModalBudget profiling. vLLM/transformers resolve that path to
        the same checkpoint dir (local dir or HF snapshot), so writing the
        shared recipe there directly is sufficient — no model-path redirect
        and no extra temp dir.
        """
        from vllm_omni.model_executor.models.sensenova_vision.configuration_sensenova_vision import (
            ensure_sensenova_preprocessor_config,
        )

        model = self.model
        if os.path.exists(model):
            model_path = model
        else:
            from vllm_omni.model_executor.model_loader.weight_utils import (
                download_weights_from_hf_specific,
            )

            model_path = download_weights_from_hf_specific(
                model,
                None,
                ["*"],
                revision=self.revision,
            )

        if os.path.isfile(os.path.join(model_path, "preprocessor_config.json")):
            # Checkpoint already ships the file; nothing to patch.
            return

        ensure_sensenova_preprocessor_config(model_path)

    def create_model_config(self) -> OmniModelConfig:
        """Create an OmniModelConfig from these engine arguments.
        Returns:
            OmniModelConfig instance with all configuration fields set
        """
        # register omni models to avoid model not found error
        self._ensure_omni_models_registered()

        # Build stage_connector_config from stage_connector_spec
        stage_connector_config = {
            "name": self.stage_connector_spec.get("name", "SharedMemoryConnector"),
            "extra": self.stage_connector_spec.get("extra", {}).copy(),
        }
        stage_connector_config["extra"]["stage_id"] = self.stage_id

        hf_overrides = cast(dict[str, Any] | Callable[[Any], Any] | None, getattr(self, "hf_overrides", None))
        # If model_arch is specified, inject it into hf_overrides so vLLM can
        # resolve the architecture even when config.json lacks 'architectures'.
        # Also inject model_type so AutoConfig can resolve the correct config
        # class for models with empty or missing config.json (e.g. CosyVoice3).
        if self.model_arch:
            if hf_overrides is None:
                hf_overrides = {}
                self.hf_overrides = hf_overrides
            if isinstance(hf_overrides, dict):
                hf_overrides.setdefault("architectures", [self.model_arch])
                if "model_type" not in hf_overrides:
                    model_type = _ARCH_TO_MODEL_TYPE.get(self.model_arch)
                    if model_type is not None:
                        hf_overrides.setdefault("model_type", model_type)

                # Stage wrappers (e.g. Code2Wav) may need max_model_len larger
                # than the base checkpoint's text max_position_embeddings.
                if self.model_arch == "Qwen3TTSCode2Wav" and self.max_model_len is not None:
                    hf_overrides.setdefault("talker_config", {}).setdefault(
                        "max_position_embeddings", int(self.max_model_len)
                    )

            # For models whose HF config.json is empty or lacks model_type
            # (e.g. CosyVoice3), AutoConfig.from_pretrained fails because it
            # cannot determine which config class to use from the empty dict.
            # hf_overrides alone is not enough since transformers reads
            # model_type from config_dict before applying overrides.
            # Workaround: create a patched config.json in a temp directory
            # and point hf_config_path to it so vLLM reads model_type from it.
            if not self.hf_config_path:
                model_type = _ARCH_TO_MODEL_TYPE.get(self.model_arch)
                if model_type is not None:
                    self._patch_empty_hf_config(model_type)

            # SenseNova-Vision-7B-MoT stores its real Qwen2/SigLIP params in
            # sibling llm_config.json / vit_config.json (BAGEL-fork layout) while
            # config.json is metadata-only. Merge those into the patched config
            # so BagelConfig builds proper Qwen2Config/SiglipVisionConfig from
            # the nested llm_config/vit_config keys instead of empty defaults.
            if self.model_arch == "OmniSenseNovaVisionForConditionalGeneration":
                self._merge_sensenova_split_configs()
                # The checkpoint ships no preprocessor_config.json; ensure the
                # shared BAGEL-compatible recipe exists in the checkpoint dir so
                # OmniBagelProcessor can load for the AR stage.
                self._ensure_sensenova_preprocessor_config()
                # Make AutoTokenizer.from_pretrained resolve
                # VLLMSenseNovaVisionTokenizer (id-preserving) before the engine
                # loads the processor/engine tokenizer. The checkpoint's
                # tokenizer_config.json declares tokenizer_class=
                # "VLLMSenseNovaVisionTokenizer" on the hub; the in-process
                # registration makes that resolvable without writing the source
                # file into the checkpoint dir. Without it, AutoTokenizer
                # renumbers the 2033 added tokens past the 152064 embedding rows
                # and placeholder/marker ids (e.g. <|image_pad|>, <|fim_middle|>,
                # <|vision_start|>, <|vision_end|>) go out of range.
                from vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision import (
                    register_vllm_sensenova_vision_tokenizer,
                )

                register_vllm_sensenova_vision_tokenizer()

        tokenizer = cast(str | None, getattr(self, "tokenizer", None))
        # NemotronVoiceChat: the checkpoint's only tokenizer subfolder is the
        # auxiliary rnnt_tokenizer/ (ASR loss vocab), which the generic
        # subfolder auto-detect below would wrongly pick up. The text tokenizer
        # is the Nemotron backbone's, resolved from a local override or its
        # HF id (cache-friendly).
        if not tokenizer and self.model_arch in (
            "NemotronVoiceChatThinkerForConditionalGeneration",
            "NemotronVoiceChatTalkerForConditionalGeneration",
            "NemotronVoiceChatCode2Wav",
        ):
            self.tokenizer = os.environ.get("NEMOTRON_VOICECHAT_LLM_PATH") or "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
            tokenizer = self.tokenizer
            logger.info("NemotronVoiceChat: using text tokenizer from %s", tokenizer)

        # Auto-detect tokenizer for models that store it in a subdirectory
        # rather than the root (e.g. CosyVoice3 uses CosyVoice-BlankEN/).
        if not tokenizer and self.model:
            model_path = self.model
            if os.path.isdir(model_path) and not os.path.isfile(os.path.join(model_path, "tokenizer_config.json")):
                for subfolder in sorted(os.listdir(model_path)):
                    candidate = os.path.join(model_path, subfolder)
                    if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "tokenizer_config.json")):
                        self.tokenizer = candidate
                        tokenizer = candidate
                        logger.info("Auto-detected tokenizer at %s", candidate)
                        break
            elif not os.path.isdir(model_path):
                tokenizer_subfolder = _TOKENIZER_SUBFOLDER_MAP.get(self.model_arch or "")
                if tokenizer_subfolder:
                    # Download just the tokenizer files from the subfolder
                    try:
                        from vllm_omni.transformers_utils.repo_utils import hf_api

                        local_dir = hf_api().snapshot_download(
                            model_path,
                            allow_patterns=[
                                f"{tokenizer_subfolder}/tokenizer*",
                                f"{tokenizer_subfolder}/tokenization_*",
                                f"{tokenizer_subfolder}/special_tokens*",
                                f"{tokenizer_subfolder}/vocab*",
                                f"{tokenizer_subfolder}/merges*",
                                f"{tokenizer_subfolder}/added_tokens*",
                            ],
                        )
                        candidate = os.path.join(local_dir, tokenizer_subfolder)
                        if os.path.isdir(candidate):
                            self.tokenizer = candidate
                            logger.info("Downloaded tokenizer from %s/%s", model_path, tokenizer_subfolder)
                    except Exception as e:
                        logger.warning("Failed to download tokenizer subfolder: %s", e)

        # Build the vLLM config first, then use it to create the Omni config.
        try:
            quant = self.quantization_config
            if (
                self.model_arch == "HunyuanImage3ForCausalMM"
                and self.model_stage == "AR"
                and current_omni_platform.is_npu()
                and self.quantization is None
                and quant is not None
                and quant.moe is not None
                and quant.moe.weight is not None
                and quant.linear is None
                and not quant.targets
            ):
                args = copy(self)
                args.quantization_config = None
                model_config = EngineArgs.create_model_config(args)
                if model_config.quantization is not None:
                    raise ValueError("Ascend online MoE requires floating-point checkpoint weights")
                model_config.quantization_config = quant
            else:
                model_config = super().create_model_config()
        finally:
            # Clean up temp config dir if we created one
            if hasattr(self, "_temp_config_dir"):
                import shutil

                shutil.rmtree(self._temp_config_dir, ignore_errors=True)
                del self._temp_config_dir

        omni_config = OmniModelConfig.from_vllm_model_config(
            model_config=model_config,
            # All kwargs below are Omni specific
            stage_id=self.stage_id,
            async_chunk=self.async_chunk,
            session_mode=self.session_mode,
            retains_state_across_chunks=self.retains_state_across_chunks,
            supports_pending_generation=self.supports_pending_generation,
            supports_running_prefix_cache_reset=self.supports_running_prefix_cache_reset,
            recompute_preemption=self.recompute_preemption,
            use_v2_model_runner=self.use_v2_model_runner,
            supports_native_mrv2_data_plane=self.supports_native_mrv2_data_plane,
            supports_duplex_mrv2=self.supports_duplex_mrv2,
            duplex_verifier_method=self.duplex_verifier_method,
            supports_resumable_speech=self.supports_resumable_speech,
            supports_live_sessions=self.supports_live_sessions,
            active_stream_window=self.active_stream_window,
            duplex_max_sessions=self.duplex_max_sessions,
            model_stage=self.model_stage,
            model_arch=self.model_arch,
            worker_type=self.worker_type,
            scheduling_metadata_adapter=self.scheduling_metadata_adapter,
            scheduler_window_policy=self.scheduler_window_policy,
            supports_local_pd_rotation=self.supports_local_pd_rotation,
            pooling_output_decoder=self.pooling_output_decoder,
            engine_output_type=self.engine_output_type,
            final_output=self.final_output,
            has_downstream_stages=self.has_downstream_stages,
            hf_config_name=self.hf_config_name,
            custom_process_next_stage_input_func=self.custom_process_next_stage_input_func,
            requires_full_payload_input=self.requires_full_payload_input,
            stage_connector_config=stage_connector_config,
            subtalker_sampling_params=self.subtalker_sampling_params,
            silence_ban_frames=self.silence_ban_frames,
            omni_kv_config=self.omni_kv_config,
            dit_load_aware_config=self.dit_load_aware_config,
            task_type=self.task_type,
            has_sampling_extra_args=self.has_sampling_extra_args,
            sampling_extra_args_keys=tuple(self.sampling_extra_args_keys or ()),
        )
        return omni_config


@dataclass
class OmniAsyncEngineArgs(AsyncEngineArgs, OmniEngineArgs):
    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser, async_args_only: bool = False) -> argparse.ArgumentParser:
        parser = AsyncEngineArgs.add_cli_args(parser, async_args_only=async_args_only)
        parser = OmniEngineArgs._add_omni_specific_args(parser)
        return parser

    @property
    def output_modality(self) -> OutputModality:
        """Parse engine_output_type into a type-safe OutputModality flag."""
        return OutputModality.from_string(self.engine_output_type)


# ============================================================================
# CLI argument routing
# ============================================================================
#
# vLLM-Omni's CLI flags live in three buckets:
#
#     ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
#     │ OrchestratorArgs │    │  OmniEngineArgs  │    │  (upstream vllm) │
#     │                  │    │                  │    │    server/api    │
#     │  stage_timeout   │    │  max_num_seqs    │    │  host, port      │
#     │  worker_backend  │    │  gpu_mem_util    │    │  ssl_keyfile     │
#     │  deploy_config   │    │  dtype, quant    │    │  api_key         │
#     │     ...          │    │     ...          │    │     ...          │
#     └──────────────────┘    └──────────────────┘    └──────────────────┘
#             │                        │                        │
#             ▼                        ▼                        ▼
#        orchestrator              each stage               uvicorn /
#        consumes                  engine                   FastAPI
#
# Fields in ``SHARED_FIELDS`` (e.g. ``model``, ``log_stats``) flow to BOTH
# orchestrator and engine by design.
#
# Invariants enforced by ``tests/engine/test_arg_utils_shared_fields.py``:
#
#   1. ``OrchestratorArgs`` ∩ ``OmniEngineArgs`` ⊆ ``SHARED_FIELDS``
#   2. Every CLI flag is classifiable into one of the three buckets
#   3. User-typed flags that match none of the above are logged as dropped
#
# Adding a new orchestrator-only flag → add a field to ``OrchestratorArgs``.
# Everything else is automatic.


@dataclass(frozen=True)
class OrchestratorArgs:
    """CLI flags consumed by the orchestrator.

    Contract: every field here is either
      (a) orchestrator-only (never needed by a stage engine), OR
      (b) orchestrator-read-then-redistributed (e.g. ``async_chunk`` is read
          from CLI, written to ``DeployConfig``, then propagated to every
          stage via ``merge_pipeline_deploy`` — not via direct kwargs
          forwarding).

    Fields that BOTH orchestrator and engine genuinely need (e.g. ``model``,
    ``log_stats``) should be listed in ``SHARED_FIELDS`` below.
    """

    # === Lifecycle ===
    stage_init_timeout: int = 300
    init_timeout: int = 600
    # Initialize stages sharing a physical GPU concurrently, guarded by
    # pre-launch admission + engine-core SH/EX device locks. Off by default;
    # enable only when the GPU is dedicated to this deployment.
    parallel_stage_init: bool = False

    # === Cross-stage Communication ===
    batch_timeout: int = 10

    # === Cluster / Backend ===
    worker_backend: str = "multi_process"
    ray_address: str | None = None

    # === Config Files ===
    deploy_config: str | None = None
    stage_overrides: dict[str, dict[str, Any]] | None = None
    # Optional composable-parallel strategy.yaml; orchestrator reads it, overlays
    # derived sizing onto merged stages, then drops it before per-stage engine args.
    strategy_config: str | None = None

    # === Mode Switches (orchestrator reads, DeployConfig redistributes) ===
    async_chunk: bool | None = None

    # === Output Processing ===
    watermark_config: WatermarkConfig | None = None

    # === Forced aligner (orchestrator injects a pooling stage; never a per-stage knob) ===
    forced_aligner: str | None = None
    forced_aligner_config: str | None = None
    forced_aligner_device: str | None = None

    # === Observability ===
    otlp_traces_endpoint: str | None = None
    log_stats: bool = False
    collect_stage_metrics: bool = True
    enable_orch_monitor: bool = False

    # === Headless Mode (also forwarded to engine — see SHARED_FIELDS) ===
    stage_id: int | None = None

    # === Pre-built Objects ===
    parallel_config: Any = None

    # === Diffusion model config ===
    num_gpus: int | None = None
    model_class_name: str | None = None
    weight_backend: str | None = None
    hsdp_weight_load_strategy: str | None = None
    diffusion_load_format: str | None = None
    controlnet_model_path: str | None = None
    """Local original H3 Fun ControlNet Union safetensors checkpoint."""
    lora_path: list[str] | None = None
    lora_backend: str | None = None
    lora_application: str | None = None
    lora_scale: float | None = None
    enable_moe_lora: bool | None = None
    diffusers_load_kwargs: str = "{}"
    diffusers_call_kwargs: str = "{}"
    ulysses_degree: int | None = None
    ulysses_mode: str = "strict"
    ulysses_overlap_chunks: int | None = None
    ulysses_a2a_backend: str | None = None
    ring_degree: int | None = None
    allgather_degree: int | None = None
    diffusion_quantization_config: str | None = None
    use_hsdp: bool = False
    hsdp_data_parallel: bool = False
    hsdp_shard_size: int = -1
    hsdp_replicate_size: int = 1
    hsdp_shard_layers: int = -1
    diffusion_attention_backend: str | None = None
    fastvideo_vsa_topk: int | None = None
    diffusion_attention_config: str | None = None
    diffusion_attention_schedule: dict[str, Any] | None = None
    diffusion_compile_granularity: str | None = None
    diffusion_compile_dynamic: bool | None = None
    # CUDA graph capture of fixed-shape KV-cache decode steps (Qwen-Image-2.1
    # today). None defers to the OmniDiffusionConfig default (enabled);
    # --enforce-eager also disables it.
    enable_cuda_graph_decode: bool | None = None
    # Opt-in retention of captured decode-graph entries across requests
    # (Qwen-Image-2.1). None defers to the transformer default (disabled);
    # enabling trades VRAM for recapture latency.
    cuda_graph_persistent_decode: bool | None = None
    diffusion_use_graph: bool = False
    diffusion_graph_release_after_denoise: bool = False
    # Run both CFG branches as one batched denoiser call on pipelines that
    # support it. None defers to the OmniDiffusionConfig default (disabled).
    enable_cfg_batching: bool | None = None
    cache_backend: str = "none"
    cache_config: str | None = None
    video_output_transport: dict[str, object] | None = None
    enable_cache_dit_summary: bool = False
    enable_execution_summary: bool = False
    step_execution: bool = False
    vae_use_slicing: bool = False
    vae_use_tiling: bool = False
    vae_stack_tiles: bool = True
    vae_tile_auto_batch: bool = False
    vae_tile_graph: bool = False
    vae_fast_path: str = "lossless"
    vae_encode_fast_path: str = "lossless"
    vae_spatial_temporal_chunk_size: int | None = None
    enable_multithread_weight_load: bool = True
    enable_broadcast_weight_load: bool = False
    num_weight_load_threads: int = 4
    diffusion_offload_config: dict[str, Any] | None = None
    # Compatibility aliases for existing callers and model-specific stage
    # lifecycles that are broader than the compact dit/text_encoder selector.
    enable_cpu_offload: bool = False
    enable_layerwise_offload: bool = False
    enable_distributed_layerwise_offload: bool = False
    enable_submodule_offload: bool = False
    dlo_use_allgather: bool = True
    dlo_chunk_size_mb: int = 64
    dlo_resident_layers: int = 0
    mh_moe_num_head_groups: int = 0
    mh_moe_prefetch_overlap_layers: int = 0
    host_weight_runtime_mode: str = "disabled"
    host_weight_runtime_root: str | None = None
    dlo_host_registration_limit_gib: float = 0.0
    boundary_ratio: float | None = None
    flow_shift: float | None = None
    diffusion_kv_cache_dtype: str | None = None
    diffusion_kv_cache_skip_steps: str | None = None
    diffusion_kv_cache_skip_layers: str | None = None
    cfg_parallel_size: int = 1
    vae_patch_parallel_size: int = 1
    vae_parallel_mode: str = "tile"
    default_sampling_params: str | None = None
    max_generated_image_size: int | None = None
    tts_max_instructions_length: int | None = None
    enable_diffusion_pipeline_profiler: bool = False
    enable_ar_profiler: bool = False
    enable_mixfusion: bool = False
    mixfusion_min_chunk_tokens: int = 256
    mixfusion_max_chunks: int = 128
    log_file: str | None = None
    replica_id: int | None = None
    omni_replica_address: str | None = None

    # === Multi-stage guards ===
    # --tokenizer is captured by the orchestrator and forwarded to stages
    # only when the stage does not define tokenizer/tokenizer_subdir itself.
    # Users wanting a per-stage tokenizer should set it in the deploy YAML.
    tokenizer: str | None = None


# Fields that live in BOTH OrchestratorArgs and OmniEngineArgs by design.
# Changes to this set are a review red flag — revisit the contract.
SHARED_FIELDS: frozenset[str] = frozenset(
    {
        "model",  # orch: detect model_type; engine: load weights
        "stage_id",  # orch: route (headless); engine: identity
        "log_stats",  # both want the flag
        "async_chunk",  # orch: read from CLI, redistribute; engine: per-stage flag
        "tokenizer",  # orch: detect model type; engine: tokenization
        # Diffusion engine args (#8503): the orchestrator owns them for
        # top-level CLI parsing and deploy redistribution, and the stage
        # engine forwards them to OmniDiffusionConfig. The parallel knobs of
        # #8037 join this set via #8041.
        "num_gpus",
        "model_class_name",
        "weight_backend",
        "hsdp_weight_load_strategy",
        "diffusion_load_format",
        "lora_path",
        "lora_backend",
        "lora_application",
        "lora_scale",
        "enable_moe_lora",
        "diffusers_load_kwargs",
        "diffusers_call_kwargs",
        "diffusion_quantization_config",
        "diffusion_attention_backend",
        "fastvideo_vsa_topk",
        "diffusion_attention_config",
        "diffusion_attention_schedule",
        "diffusion_compile_granularity",
        "diffusion_compile_dynamic",
        "enable_cuda_graph_decode",
        "cuda_graph_persistent_decode",
        "enable_cfg_batching",
        "cache_backend",
        "cache_config",
        "video_output_transport",
        "enable_cache_dit_summary",
        "enable_execution_summary",
        "step_execution",
        "vae_use_slicing",
        "vae_use_tiling",
        "vae_stack_tiles",
        "vae_tile_auto_batch",
        "vae_tile_graph",
        "vae_fast_path",
        "vae_encode_fast_path",
        "enable_multithread_weight_load",
        "enable_broadcast_weight_load",
        "num_weight_load_threads",
        "diffusion_offload_config",
        "enable_cpu_offload",
        "enable_layerwise_offload",
        "enable_distributed_layerwise_offload",
        "enable_submodule_offload",
        "dlo_use_allgather",
        "dlo_resident_layers",
        "host_weight_runtime_mode",
        "host_weight_runtime_root",
        "dlo_host_registration_limit_gib",
        "boundary_ratio",
        "flow_shift",
        "diffusion_kv_cache_dtype",
        "diffusion_kv_cache_skip_steps",
        "diffusion_kv_cache_skip_layers",
        "default_sampling_params",
        "max_generated_image_size",
        "tts_max_instructions_length",
        "enable_diffusion_pipeline_profiler",
        # Diffusion parallel knobs: the orchestrator sizes the deployment from
        # them, the engine forwards them to DiffusionParallelConfig.
        "ulysses_degree",
        "ulysses_mode",
        "ulysses_overlap_chunks",
        "ulysses_a2a_backend",
        "ring_degree",
        "allgather_degree",
        "use_hsdp",
        "hsdp_shard_size",
        "hsdp_replicate_size",
        "hsdp_shard_layers",
        "cfg_parallel_size",
        "vae_patch_parallel_size",
        "vae_parallel_mode",
    }
)


def orchestrator_field_names() -> frozenset[str]:
    """Return the names of every field on OrchestratorArgs."""
    return frozenset(f.name for f in fields(OrchestratorArgs))


def internal_blacklist_keys() -> frozenset[str]:
    """Return the set of CLI keys that must never be forwarded as per-stage
    engine overrides.

    Derived from ``OrchestratorArgs`` fields minus ``SHARED_FIELDS``, so
    adding a new orchestrator-owned flag is a one-line change to the
    dataclass — this function updates automatically.
    """
    return orchestrator_field_names() - SHARED_FIELDS
