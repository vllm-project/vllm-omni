# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Registered weight backend selectors and frozen legacy allowlists."""

SELECTOR_CALL_LIMITS: dict[str, int] = {
    "vllm_omni/config/omni_config.py::_DiffusionConfigProjection.__post_init__": 1,
    "vllm_omni/config/omni_config.py::_DiffusionConfigProjection.from_kwargs": 1,
    "vllm_omni/diffusion/cache/exact_projection_cache.py::ExactProjectionCache._cache_signature": 1,
    "vllm_omni/diffusion/compile.py::compile_callable": 1,
    "vllm_omni/diffusion/compile.py::compile_module_forward": 1,
    "vllm_omni/diffusion/compile.py::regionally_compile": 1,
    "vllm_omni/diffusion/compile.py::resolve_compile_mode": 1,
    "vllm_omni/diffusion/data.py::OmniDiffusionConfig.__post_init__": 3,
    "vllm_omni/diffusion/data.py::OmniDiffusionConfig.enrich_config": 1,
    "vllm_omni/diffusion/executor/abstract.py::DiffusionExecutor.needs_weight_cleanup": 1,
    "vllm_omni/diffusion/executor/ray_executor.py::RayDiffusionWorkerWrapper.execute_rpc": 1,
    "vllm_omni/diffusion/executor/uniproc_executor.py::UniProcDiffusionExecutor._device_is_usable": 1,
    "vllm_omni/diffusion/inline_stage_diffusion_client.py"
    "::InlineStageDiffusionClient._schedule_weight_memory_collection": 1,
    "vllm_omni/diffusion/models/diffusers_adapter/pipeline_diffusers_adapter.py"
    "::DiffusersAdapterPipeline._raise_unsupported_features": 1,
    "vllm_omni/diffusion/models/utils.py::create_transformers_model": 1,
    "vllm_omni/diffusion/models/utils.py::create_transformers_model_with_vllm_linears": 1,
    "vllm_omni/diffusion/offloader/config.py::materialize_legacy_offload_flags": 1,
    "vllm_omni/diffusion/offloader/config.py::resolve_offload": 1,
    "vllm_omni/diffusion/registry.py::_apply_sequence_parallel_if_enabled": 1,
    "vllm_omni/diffusion/registry.py::initialize_model": 1,
    "vllm_omni/diffusion/stage_diffusion_proc.py::StageDiffusionProc._run_loop": 1,
    "vllm_omni/diffusion/weight_management/components.py::catalog": 1,
    "vllm_omni/diffusion/weight_management/components.py::component_paths": 1,
    "vllm_omni/diffusion/weight_management/components.py::fully_resident": 1,
    "vllm_omni/diffusion/weight_management/components.py::lora_target_paths": 1,
    "vllm_omni/diffusion/weight_management/components.py::repeated_block_paths": 1,
    "vllm_omni/diffusion/weight_management/components.py::using_unified_weights": 1,
    "vllm_omni/diffusion/weight_management/startup.py::require_healthy_weight_process": 1,
    "vllm_omni/diffusion/worker/diffusion_model_runner.py::DiffusionModelRunner._weight_execution": 1,
    "vllm_omni/diffusion/worker/diffusion_model_runner.py::DiffusionModelRunner.load_model": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::CustomPipelineWorkerExtension.re_init_pipeline": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker._require_dynamic_lora": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker._sleep": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker._wake_up": 2,
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker.init_lora_manager": 2,
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker.load_model": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker.shutdown": 2,
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker.weight_memory_report": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::WorkerProc._request_chunk_transport": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::WorkerProc.worker_main": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::WorkerWrapperBase.execute_method": 1,
    "vllm_omni/diffusion/worker/diffusion_worker.py::_cleanup_after_execution_error": 1,
}

OFFLOADER_IMPORT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "models/abot_world/pipeline_abot_world.py",
        "models/anima/pipeline_anima.py",
        "models/bagel/pipeline_bagel.py",
        "models/cosmos3/pipeline_cosmos3.py",
        "models/cosmos3/transformer_cosmos3.py",
        "models/diffusers_adapter/pipeline_diffusers_adapter.py",
        "models/dreamzero/pipeline_dreamzero.py",
        "models/flux2/flux2_transformer.py",
        "models/flux2/pipeline_flux2.py",
        "models/flux2_klein/flux2_klein_transformer.py",
        "models/hy_nomas/pipeline_hy_nomas.py",
        "models/kandinsky6/pipeline_kandinsky6.py",
        "models/kandinsky6/super_resolution.py",
        "models/kandinsky6_sr/pipeline_kandinsky6_sr.py",
        "models/lance/pipeline_lance.py",
        "models/lingbot_video/pipeline_lingbot_video.py",
        "models/lingbot_world/pipeline.py",
        "models/ltx2/ltx2_components.py",
        "models/magi2/pipeline_magi2.py",
        "models/minimax_h3/encoder.py",
        "models/minimax_h3/fasth3.py",
        "models/minimax_h3/file_backed_offload.py",
        "models/minimax_h3/minimax_h3_blocks.py",
        "models/minimax_h3/minimax_h3_transformer.py",
        "models/minimax_h3/pipeline_minimax_h3.py",
        "models/minimax_h3/pipeline_minimax_h3_decoder.py",
        "models/minimax_h3/pipeline_minimax_h3_image.py",
        "models/minimax_h3/qat.py",
        "models/minimax_h3/regenerate.py",
        "models/minimax_h3/vae.py",
        "models/minimax_h3/vdnh3.py",
        "models/mossimage/pipeline_mossimage.py",
        "models/pan2/pipeline_pan2.py",
        "models/praxis1/pipeline_praxis1.py",
        "models/qwen_image/pipeline_qwen_image.py",
        "models/qwen_image_21/decode_graph.py",
        "models/qwen_image_21/npu_attention.py",
        "models/qwen_image_21/pipeline_qwen_image_21.py",
        "models/qwen_image_21/qwen_image_21_transformer.py",
        "models/regenerate_ic/adapter.py",
        "models/sana_video/pipeline_sana_video.py",
        "models/sana_wm/pipeline_sana_wm.py",
        "models/seedvr2/pipeline_seedvr2.py",
        "models/wan2_2/pipeline_wan2_2.py",
        "models/wan2_2/pipeline_wan2_2_s2v.py",
    }
)

HOOK_NAME_ALLOWLIST: frozenset[str] = frozenset({"cache/seacache/hook.py"})

CONFIG_FIELD_ALLOWLIST: frozenset[str] = frozenset(
    {
        "models/diffusers_adapter/pipeline_diffusers_adapter.py",
        "models/magi2/pipeline_magi2.py",
        "models/minimax_h3/minimax_h3_transformer.py",
        "models/minimax_h3/pipeline_minimax_h3.py",
        "models/minimax_h3/pipeline_minimax_h3_decoder.py",
        "models/minimax_h3/pipeline_minimax_h3_image.py",
    }
)

QUERY_CALLER_ALLOWLIST: frozenset[str] = frozenset(
    {
        "vllm_omni/diffusion/attention/block_sparse.py::validate_block_sparse_parallel",
        "vllm_omni/diffusion/attention/contracts.py::validate_strategy_parallel",
        "vllm_omni/diffusion/data.py::OmniDiffusionConfig.__post_init__",
        "vllm_omni/diffusion/graph.py::_refusal",
        "vllm_omni/diffusion/model_loader/diffusers_loader.py::DiffusersPipelineLoader._load_model_with_shared_backbone",
        "vllm_omni/diffusion/model_loader/diffusers_loader.py::DiffusersPipelineLoader.load_model",
        "vllm_omni/diffusion/model_loader/weight_reload.py::prepare_model_for_weight_reload",
        "vllm_omni/diffusion/weight_management/startup.py::execution_offload_facts",
        "vllm_omni/diffusion/worker/diffusion_model_runner.py::DiffusionModelRunner._execute_request_list",
        "vllm_omni/diffusion/worker/diffusion_model_runner.py::DiffusionModelRunner.load_model",
        "vllm_omni/engine/weight_sharing_runtime.py::StageSharingHost._validate",
    }
)
