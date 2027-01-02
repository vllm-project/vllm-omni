# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Switching the diffusion cache of a loaded model gives the output of a fresh start."""

import asyncio
import copy
import re
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from cache_dit import ForwardPattern

import vllm_omni.diffusion.worker.diffusion_model_runner as model_runner_module
from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.cache.cachedit import CacheDiTAdapterConfig
from vllm_omni.diffusion.cache.reload import validate_cache_reload
from vllm_omni.diffusion.cache.selector import get_cache_backend
from vllm_omni.diffusion.cache.teacache.extractors import EXTRACTOR_REGISTRY, CacheContext
from vllm_omni.diffusion.data import DiffusionCacheConfig, DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.models.longcat_image.pipeline_longcat_image import LongCatImagePipeline
from vllm_omni.diffusion.models.longcat_image.pipeline_longcat_image_edit import LongCatImageEditPipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImageDMD2Pipeline, QwenImagePipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit import QwenImageEditPipeline
from vllm_omni.diffusion.offloader import (
    DistributedLayerwiseOffloadBackend,
    LayerWiseOffloadBackend,
    SubmoduleOffloadBackend,
    layerwise_backend,
)
from vllm_omni.diffusion.offloader.base import OffloadConfig
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_COEFFICIENTS = [0.0, 0.0, 0.0, 1.0, 0.0]
_CACHES = {
    "none": ("none", None),
    "tea_cache": ("tea_cache", {"rel_l1_thresh": 0.1, "coefficients": _COEFFICIENTS}),
    "tea_cache_wide": ("tea_cache", {"rel_l1_thresh": 0.6, "coefficients": _COEFFICIENTS}),
    "cache_dit": ("cache_dit", {"max_warmup_steps": 2, "residual_diff_threshold": 10.0}),
    "cache_dit_taylor": (
        "cache_dit",
        {"max_warmup_steps": 3, "residual_diff_threshold": 10.0, "enable_taylorseer": True},
    ),
}
_ATTENTION_STRATEGY = {"presets": {"dense": "TORCH_SDPA"}, "layout": {"default": "dense"}}
_HSDP_DATA_PARALLEL = {"parallel_config": {"use_hsdp": True, "hsdp_data_parallel": True, "hsdp_shard_size": 2}}
_ALLGATHER_OFFLOAD = {"parallel_config": {"data_parallel_size": 2}, "enable_distributed_layerwise_offload": True}
_OFFLOAD = {
    "layerwise": (LayerWiseOffloadBackend, "enable_layerwise_offload"),
    "distributed": (DistributedLayerwiseOffloadBackend, "enable_distributed_layerwise_offload"),
    "submodule": (SubmoduleOffloadBackend, "enable_submodule_offload"),
}
_SWITCHES = [
    (initial, target, offload)
    for offload in (None, *_OFFLOAD)
    for initial in _CACHES
    for target in _CACHES
    if offload in (None, "layerwise") or "tea" not in initial + target
]


class _TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return hidden_states + torch.tanh(self.linear(hidden_states))


class _TinyReloadDiT(torch.nn.Module):
    _layerwise_offload_blocks_attrs = ["transformer_blocks"]
    _cache_dit_adapter_config = CacheDiTAdapterConfig(
        block_forward_patterns={"transformer_blocks": ForwardPattern.Pattern_3},
        check_forward_pattern=False,
    )

    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_TinyBlock() for _ in range(4)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class _TwoStreamBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.image_block = _TinyBlock()

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return encoder_hidden_states, self.image_block(hidden_states)


class QwenImageTinyDiT(torch.nn.Module):
    """Declares no adapter, so Cache-DiT picks its built-in one for Qwen-Image, by the class name."""

    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_TwoStreamBlock() for _ in range(4)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        encoder_hidden_states = hidden_states
        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states)
        return hidden_states


def _extract(module: _TinyReloadDiT, hidden_states: torch.Tensor) -> CacheContext:
    def run_blocks() -> tuple[torch.Tensor]:
        output = hidden_states
        for block in module.transformer_blocks:
            output = block(output)
        return (output,)

    return CacheContext(
        modulated_input=module.transformer_blocks[0].linear(hidden_states),
        hidden_states=hidden_states,
        encoder_hidden_states=None,
        temb=hidden_states,
        run_transformer_blocks=run_blocks,
        postprocess=lambda output: output,
    )


class _TinyPipeline(torch.nn.Module):
    supports_cache_reload = True
    supports_request_batch = True

    def __init__(self):
        super().__init__()
        self.transformer = _TinyReloadDiT()

    def forward(self, batch) -> list[DiffusionOutput]:
        outputs = []
        for sampling_params in batch.sampling_params_list:
            latents = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(sampling_params.seed))
            for _ in range(sampling_params.num_inference_steps or 8):
                latents = latents - 0.1 * self.transformer(latents)
            outputs.append(DiffusionOutput(output=latents))
        return outputs


@pytest.fixture(autouse=True)
def _cpu_runner(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(EXTRACTOR_REGISTRY, "_TinyReloadDiT", _extract)
    monkeypatch.setattr(model_runner_module, "set_forward_context", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(
        model_runner_module,
        "current_omni_platform",
        SimpleNamespace(
            reset_peak_memory_stats=lambda: None, max_memory_reserved=lambda: 0, max_memory_allocated=lambda: 0
        ),
    )


@pytest.fixture
def start(monkeypatch: pytest.MonkeyPatch):
    """Return a factory for runners that start with one cache on identical weights."""
    torch.manual_seed(0)
    pipeline = _TinyPipeline().eval()

    def _start(cache: str = "none", offload: str | None = None, transformer=None, **config) -> DiffusionModelRunner:
        name, cache_config = _CACHES[cache]
        if offload is not None:
            offload_cls, flag = _OFFLOAD[offload]
            config |= {flag: True, "pin_cpu_memory": False}
        runner = object.__new__(DiffusionModelRunner)
        runner.vllm_config = None
        runner.device = torch.device("cpu")
        runner.pipeline = copy.deepcopy(pipeline)
        if transformer is not None:
            runner.pipeline.transformer = copy.deepcopy(transformer)
        runner.offload_backend = None
        runner.kv_transfer_manager = SimpleNamespace(
            receive_multi_kv_cache_distributed=lambda *args, **kwargs: None,
        )
        runner.od_config = OmniDiffusionConfig(cache_backend=name, cache_config=cache_config or {}, **config)
        if offload is not None:
            patch_offload_runtime(monkeypatch, layerwise_backend.current_omni_platform, synchronize=True)
            runner.offload_backend = offload_cls(OffloadConfig.from_od_config(runner.od_config), runner.device)
            runner.offload_backend.enable(runner.pipeline)
        runner.cache_backend = get_cache_backend(name, runner.od_config.cache_config)
        if runner.cache_backend is not None:
            runner.cache_backend.enable(runner.pipeline)
        return runner

    return _start


def _generate(
    runner: DiffusionModelRunner,
    *,
    seed: int = 7,
    steps: int | None = 8,
    engine_config: OmniDiffusionConfig | None = None,
) -> torch.Tensor:
    request = SimpleNamespace(
        request_id="req",
        prompt="a prompt",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=steps, seed=seed),
        kv_sender_info=None,
        mixfusion_info=None,
    )
    scheduled = SimpleNamespace(request_id="req", req=request, diffusion_kv_metadata=None)
    result = runner.execute_model_batch(
        SimpleNamespace(scheduled_new_reqs=[scheduled]), engine_config or runner.od_config
    )
    output = result.runner_outputs[0].result.output
    assert torch.isfinite(output).all()
    return output


@pytest.mark.parametrize(("initial", "target", "offload"), _SWITCHES)
def test_live_switch_matches_cold_start(start, initial: str, target: str, offload: str | None):
    runner = start(initial, offload)
    _generate(runner, seed=1, steps=5)

    runner.reload_cache(*_CACHES[target])

    cold = start(target, offload)
    for seed, steps in ((7, 8), (3, 12), (7, 8)):
        assert torch.equal(_generate(runner, seed=seed, steps=steps), _generate(cold, seed=seed, steps=steps))
    native = _generate(start("none"))
    assert torch.equal(_generate(runner), native) is (target == "none")
    assert runner.od_config.cache_backend == _CACHES[target][0]
    assert runner.od_config.cache_config == cold.od_config.cache_config


def test_live_switches_with_a_built_in_cache_dit_adapter_match_cold_starts(start):
    transformer = QwenImageTinyDiT().eval()
    native = _generate(start("none", transformer=transformer))
    runner = start("none", transformer=transformer)
    for cache in ("cache_dit", "cache_dit_taylor", "none", "cache_dit", "none"):
        runner.reload_cache(*_CACHES[cache])
        output = _generate(runner)
        assert torch.equal(output, _generate(start(cache, transformer=transformer))), cache
        assert torch.equal(output, native) is (cache == "none"), cache


def test_reload_without_config_uses_startup_defaults(start):
    runner = start("cache_dit")
    runner.reload_cache("cache_dit")
    assert runner.od_config.cache_config == DiffusionCacheConfig.from_dict({})


@pytest.mark.parametrize(
    ("initial", "target", "config", "match"),
    [
        ("tea_cache", "mag_cache", {}, "mag_cache"),
        ("tea_cache", "typo", {}, "typo"),
        ("none", "tea_cache", {"step_execution": True}, "step_execution"),
        ("none", "cache_dit", {"weight_transfer_config": {"backend": "nccl"}}, "weight_transfer_config"),
        ("none", "tea_cache", {"diffusion_attention_config": _ATTENTION_STRATEGY}, "attention_config.strategy"),
        (
            "none",
            "cache_dit",
            {"diffusion_attention_schedule": {"profiles": {"dense": {"default": "TORCH_SDPA"}}}},
            "attention_schedule",
        ),
        ("none", "tea_cache", _HSDP_DATA_PARALLEL, "hsdp_data_parallel"),
        ("none", "cache_dit", _ALLGATHER_OFFLOAD, "AllGather"),
        ("cache_dit", "tea_cache", {"offload": "distributed"}, "distributed layerwise"),
        ("cache_dit", "tea_cache", {"offload": "submodule"}, "submodule"),
        ("none", "tea_cache", {"diffusion_compile_granularity": "full"}, "compile_granularity='full'"),
        ("tea_cache", "none", {"diffusion_compile_granularity": "full"}, "compile_granularity='full'"),
    ],
)
def test_refused_reload_changes_nothing(start, initial: str, target: str, config: dict, match: str):
    runner = start(initial, **config)
    before = _generate(runner)
    backend, cache_config = runner.cache_backend, runner.od_config.cache_config

    with pytest.raises(ValueError, match=match):
        runner.reload_cache(target)

    assert (runner.cache_backend, runner.od_config.cache_config) == (backend, cache_config)
    assert runner.od_config.cache_backend == _CACHES[initial][0]
    assert torch.equal(_generate(runner), before)


def test_a_conflicting_setting_does_not_block_turning_the_cache_off(start):
    runner = start("tea_cache")
    runner.od_config.step_execution = True
    runner.reload_cache("none")
    assert torch.equal(_generate(runner), _generate(start("none")))


def test_data_parallel_engines_can_return_to_their_cache(start):
    runner = start("tea_cache", parallel_config={"data_parallel_size": 2})
    before = _generate(runner)
    runner.reload_cache("none")
    runner.reload_cache(*_CACHES["tea_cache"])
    assert torch.equal(_generate(runner), before)


def test_a_cache_that_cannot_be_turned_off_is_kept(start):
    runner = start("none")
    runner.cache_backend, runner.od_config.cache_backend = object(), "mag_cache"
    with pytest.raises(ValueError, match="mag_cache"):
        runner.reload_cache("none")


def test_pipeline_must_opt_in(start):
    runner = start("none")
    runner.pipeline.supports_cache_reload = False
    with pytest.raises(ValueError, match="_TinyPipeline"):
        runner.reload_cache("tea_cache")


def test_a_subclass_with_its_own_denoising_can_opt_out():
    assert issubclass(QwenImageDMD2Pipeline, QwenImagePipeline)
    with pytest.raises(ValueError, match="QwenImageDMD2Pipeline has not enabled"):
        validate_cache_reload(object.__new__(QwenImageDMD2Pipeline), OmniDiffusionConfig(), "tea_cache")
    for pipeline_cls in (QwenImagePipeline, QwenImageEditPipeline, LongCatImagePipeline, LongCatImageEditPipeline):
        validate_cache_reload(object.__new__(pipeline_cls), OmniDiffusionConfig(), "tea_cache")


def test_opted_in_pipelines_name_their_default_step_count():
    for pipeline_cls in (QwenImagePipeline, QwenImageEditPipeline, LongCatImagePipeline, LongCatImageEditPipeline):
        assert pipeline_cls.default_num_inference_steps == 50


@pytest.mark.parametrize(
    ("pipeline_cls", "run", "latent_outputs"),
    [
        (QwenImagePipeline, "forward", None),
        (QwenImagePipeline, "prepare_encode", None),
        (QwenImageEditPipeline, "forward", 2),
        (LongCatImagePipeline, "forward", 2),
        (LongCatImageEditPipeline, "forward", 4),
    ],
)
def test_requests_without_a_step_count_run_the_declared_default(mocker, pipeline_cls, run: str, latent_outputs):
    pipeline = object.__new__(pipeline_cls)
    torch.nn.Module.__init__(pipeline)
    pipeline.default_num_inference_steps = 7
    pipeline.device = torch.device("cpu")
    pipeline.vae_scale_factor = 8
    pipeline.tokenizer_max_length = 512
    pipeline.transformer = SimpleNamespace(in_channels=16)
    pipeline.scheduler = SimpleNamespace(config={})
    latents = torch.zeros(1, 4, 16)
    mocker.patch.object(pipeline, "check_inputs")
    mocker.patch.object(pipeline, "encode_prompt", return_value=(torch.zeros(1, 4, 8), torch.ones(1, 4)))
    mocker.patch.object(
        pipeline, "prepare_latents", return_value=latents if latent_outputs is None else (latents,) * latent_outputs
    )
    mocker.patch.object(pipeline, "check_cfg_parallel_validity", create=True)
    retrieve_timesteps = mocker.patch(
        f"{pipeline_cls.__module__}.retrieve_timesteps", side_effect=RuntimeError("stop before denoising")
    )
    image = torch.zeros(3, 32, 32)
    images = {"prompt_image": image, "preprocessed_image": image, "calculated_height": 32, "calculated_width": 32}
    sampling = OmniDiffusionSamplingParams(height=32, width=32, extra_args={"enable_prompt_rewrite": False})
    request = OmniDiffusionRequest(
        prompt={"prompt": "a cat", "additional_information": images}, request_id="no-steps", sampling_params=sampling
    )
    argument = (
        DiffusionRequestBatch(requests=[request])
        if run == "forward"
        else SimpleNamespace(prompt=request.prompt, sampling=request.sampling_params)
    )

    with pytest.raises(RuntimeError, match="stop before denoising"):
        getattr(pipeline, run)(argument)

    assert retrieve_timesteps.call_args.args[1] == 7
    assert len(retrieve_timesteps.call_args.kwargs["sigmas"]) == 7


def test_failed_enable_restores_previous_cache(start):
    runner = start("cache_dit")
    before = _generate(runner)

    with pytest.raises(ValueError, match="rel_l1_thresh must be positive"):
        runner.reload_cache("tea_cache", {"rel_l1_thresh": -1.0, "coefficients": _COEFFICIENTS})

    assert runner.od_config.cache_backend == "cache_dit"
    assert runner.cache_backend.is_enabled()
    assert torch.equal(_generate(runner), before)


def test_failed_block_load_keeps_the_current_cache(start, monkeypatch: pytest.MonkeyPatch):
    runner = start("cache_dit", "layerwise")
    before = _generate(runner)
    with monkeypatch.context() as patch:
        out_of_memory = Mock(side_effect=RuntimeError("out of memory"))
        patch.setattr(layerwise_backend.LayerwiseOffloadHook, "prefetch_layer", out_of_memory)
        with pytest.raises(RuntimeError, match="out of memory"):
            runner.reload_cache(*_CACHES["tea_cache"])

    assert runner.od_config.cache_backend == "cache_dit"
    assert runner.cache_backend.is_enabled()
    assert torch.equal(_generate(runner), before)


def test_batches_use_the_worker_config_after_a_reload(start):
    """The engine process keeps its startup config and sends it with every batch."""
    reuse_all_but_first_step = ("tea_cache", {"rel_l1_thresh": 1e6, "coefficients": _COEFFICIENTS})
    runner, untouched = start("none"), start("none")
    engine_config = copy.deepcopy(runner.od_config)
    runner.reload_cache(*reuse_all_but_first_step)
    untouched.reload_cache(*reuse_all_but_first_step)

    _generate(runner, seed=3, steps=None, engine_config=engine_config)

    assert torch.equal(_generate(runner, steps=None, engine_config=engine_config), _generate(untouched))


def test_reload_updates_the_execution_summary(start):
    runner = start("none")
    runner._execution_runtime = {"device": "cpu"}
    runner.reload_cache(*_CACHES["cache_dit"])
    assert runner._execution_runtime == {
        "device": "cpu",
        "cache_backend": "cache_dit",
        "cache_config": runner.od_config.cache_config,
    }


def test_worker_reloads_its_runner(mocker):
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = mocker.Mock()
    assert worker.reload_cache("tea_cache", {"rel_l1_thresh": 0.2}) is None
    worker.model_runner.reload_cache.assert_called_once_with("tea_cache", {"rel_l1_thresh": 0.2})


@pytest.mark.parametrize(
    ("target", "config", "match"),
    [
        ("mag_cache", None, "ValueError: .*mag_cache"),
        ("tea_cache", {"rel_l1_thresh": -1.0}, "ValueError: .*positive"),
        ("tea_cache", "[]", "TypeError: .*dict"),
    ],
)
def test_worker_reports_a_refused_reload_without_raising(start, target: str, config, match: str):
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = start("cache_dit")
    before = _generate(worker.model_runner)

    result = worker.reload_cache(target, config)

    assert result["supported"] is False
    assert re.match(match, result["error"])
    assert torch.equal(_generate(worker.model_runner), before)


def test_worker_raises_when_a_reload_breaks(mocker):
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = mocker.Mock(reload_cache=mocker.Mock(side_effect=RuntimeError("out of memory")))
    with pytest.raises(RuntimeError, match="out of memory"):
        worker.reload_cache("cache_dit")


def _omni(mocker, cls, stage_types: list[str], results: dict[int, list]):
    """An entrypoint whose engine answers each stage's RPC with ``results[stage_id]``."""

    def rpc(*, method, args, stage_ids, **kwargs):
        return [result for stage_id in stage_ids for result in results[stage_id]]

    omni = object.__new__(cls)
    omni._idle_timeout_s = None
    omni.engine = mocker.Mock(
        stage_configs=[SimpleNamespace(stage_type=stage_type) for stage_type in stage_types],
        collective_rpc=mocker.Mock(side_effect=rpc),
        collective_rpc_async=mocker.AsyncMock(side_effect=rpc),
    )
    omni.calls = omni.engine.collective_rpc_async if cls is AsyncOmni else omni.engine.collective_rpc
    return omni


def _reload(omni, *args, **kwargs) -> None:
    result = omni.reload_diffusion_cache(*args, **kwargs)
    if isinstance(omni, AsyncOmni):
        asyncio.run(result)


@pytest.mark.parametrize("cls", [Omni, AsyncOmni])
def test_entrypoint_reloads_every_diffusion_stage_by_default(mocker, cls):
    omni = _omni(mocker, cls, ["llm", "diffusion", "diffusion"], {1: [None], 2: [[None], [None]]})
    _reload(omni, "tea_cache", {"rel_l1_thresh": 0.2})
    assert [call.kwargs["stage_ids"] for call in omni.calls.call_args_list] == [[1], [2]]
    for call in omni.calls.call_args_list:
        assert call.kwargs["method"] == "reload_cache"
        assert call.kwargs["args"] == ("tea_cache", {"rel_l1_thresh": 0.2})


@pytest.mark.parametrize("stage_ids", [None, [0], [7], []])
@pytest.mark.parametrize("cls", [Omni, AsyncOmni])
def test_entrypoint_reload_needs_a_diffusion_stage(mocker, cls, stage_ids):
    omni = _omni(mocker, cls, ["llm"], {})
    with pytest.raises(ValueError, match="diffusion stage"):
        _reload(omni, "none", stage_ids=stage_ids)


@pytest.mark.parametrize(
    ("failure", "match"),
    [
        ([{"supported": False, "error": "refused by the worker"}], "Stage 1 .*refused by the worker"),
        ([None, {"supported": False, "error": "replica 1 is down"}], "Stage 1 .*replica 1 is down"),
        ([], "Stage 1 has no running replica"),
    ],
)
@pytest.mark.parametrize("cls", [Omni, AsyncOmni])
def test_entrypoint_reload_stops_at_the_stage_that_failed(mocker, cls, failure, match):
    omni = _omni(mocker, cls, ["diffusion"] * 3, {0: [None], 1: failure, 2: [None]})
    with pytest.raises(RuntimeError, match=match):
        _reload(omni, "cache_dit")
    assert omni.calls.call_count == 2
