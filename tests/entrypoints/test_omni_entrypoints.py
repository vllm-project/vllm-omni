# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import gc
import queue
import threading
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import suppress
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import janus
import pytest
from vllm.engine.protocol import StreamingInput
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve import create_error_response
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import StageConfig, StageType
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine, StageRuntimeInfo
from vllm_omni.engine.messages import ErrorMessage, NextStageInputMessage, OutputMessage
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.client_request_state import ClientRequestState
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.entrypoints.omni_base import OmniBase, OmniEngineDeadError, OmniServerShuttingDownError
from vllm_omni.entrypoints.openai.speech_usage import SpeechOutputTokenCounter
from vllm_omni.errors import (
    OmniClientError,
    client_error_from_metadata,
    client_error_metadata,
    is_client_error_status,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.metrics.stats import OrchestratorAggregator, StageRequestStats, StageStats
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _stage_meta(*, stage_type: str, final_output: bool, final_output_type: str | None) -> StageRuntimeInfo:
    return StageRuntimeInfo(
        stage_type=stage_type,
        final_output=final_output,
        final_output_type=final_output_type,
    )


THREE_STAGE_META = [
    _stage_meta(stage_type="llm", final_output=True, final_output_type="text"),
    _stage_meta(stage_type="llm", final_output=False, final_output_type=None),
    _stage_meta(stage_type="diffusion", final_output=True, final_output_type="image"),
]

DIFFUSION_ONLY_META = [
    _stage_meta(stage_type="diffusion", final_output=True, final_output_type="image"),
]

LLM_DIFFUSION_META = [
    _stage_meta(stage_type="llm", final_output=True, final_output_type="text"),
    _stage_meta(stage_type="diffusion", final_output=True, final_output_type="image"),
]


def make_output_msg(
    request_id: str,
    stage_id: int,
    *,
    payload: str,
    output_finished: bool,
    finished: bool | None = None,
    images: list[str] | None = None,
    metrics: Any = None,
) -> OutputMessage:
    if finished is None:
        finished = output_finished
    final_output_type = "image" if images else "text"
    engine_output = OmniRequestOutput(
        request_id=request_id,
        finished=output_finished,
        final_output_type=final_output_type,
        images=images or [],
        stage_durations={},
        outputs=[SimpleNamespace(text=payload, index=0)],
    )
    return OutputMessage(
        request_id=request_id,
        stage_id=stage_id,
        engine_outputs=engine_output,
        finished=finished,
        metrics=metrics,
    )


class FakeAsyncOmniEngine:
    def __init__(
        self,
        model: str = "dummy-model",
        *,
        stage_metadata: list[StageRuntimeInfo] | None = None,
        default_sampling_params_list: list[Any] | None = None,
        on_add_request: Callable[[FakeAsyncOmniEngine, dict[str, Any]], None] | None = None,
        rpc_results: list[Any] | None = None,
        **_: Any,
    ) -> None:
        self.model = model
        self.config_path = None
        self.stage_metadata = stage_metadata or [THREE_STAGE_META[-1]]
        self.num_stages = len(self.stage_metadata)
        self.stage_configs = [
            StageConfig(
                stage_id=i,
                model_stage="dummy-model",
                stage_type=StageType(metadata.stage_type),
                is_comprehension=getattr(metadata, "is_comprehension", False),
            ).to_omegaconf()
            for i, metadata in enumerate(self.stage_metadata)
        ]
        self.default_sampling_params_list = default_sampling_params_list or [
            SamplingParams(max_tokens=8) for _ in range(self.num_stages)
        ]
        self.supported_tasks = ("generate",)
        self.stage_clients = [SimpleNamespace(is_comprehension=False) for _ in range(self.num_stages)]
        # One replica per stage, sharing the stage_clients objects so a test that
        # marks stage_clients[i] dead is reflected in the pool's liveness.
        self.stage_pools = [_FakeStagePool([client], stage_id=i) for i, client in enumerate(self.stage_clients)]
        self.stage_vllm_configs = [None for _ in range(self.num_stages)]
        self.output_processors = [SimpleNamespace(tokenizer=None) for _ in range(self.num_stages)]
        self.input_processor = None
        self.endpoint_restrictions = ()

        self.output_q: queue.Queue[Any] = queue.Queue()
        self.submitted: list[dict[str, Any]] = []
        self.aborted: list[list[str]] = []
        self.rpc_results = rpc_results or []
        self.on_add_request = on_add_request
        self.shutdown_called = False
        self._alive = True

    def add_request(
        self,
        request_id: str,
        prompt: Any,
        sampling_params_list: list[Any] | None = None,
        final_stage_id: int = 0,
        arrival_time: float | None = None,
        **kwargs: Any,
    ) -> None:
        msg = {
            "request_id": request_id,
            "prompt": prompt,
            "sampling_params_list": sampling_params_list,
            "final_stage_id": final_stage_id,
            "arrival_time": arrival_time,
        }
        self.submitted.append(msg)
        if self.on_add_request is not None:
            self.on_add_request(self, msg)

    async def add_request_async(self, *args, **kwargs) -> None:
        self.add_request(*args, **kwargs)

    def try_get_output(self, timeout: float = 0.001) -> Any | None:
        try:
            return self.output_q.get_nowait()
        except queue.Empty:
            return None

    async def get_outputs_async(self, timeout: float = 1.0, max_messages: int = 256) -> list[Any]:
        msgs: list[Any] = []
        while len(msgs) < max_messages and (msg := self.try_get_output()) is not None:
            msgs.append(msg)
        if not msgs:
            await asyncio.sleep(0.001)
        return msgs

    def get_stage_metadata(self, stage_id: int) -> StageRuntimeInfo:
        return self.stage_metadata[stage_id]

    def abort(self, request_ids: list[str]) -> None:
        self.aborted.append(list(request_ids))

    async def abort_async(self, request_ids: list[str], timeout=None) -> None:
        del timeout
        self.abort(request_ids)

    async def collective_rpc_async(self, **_: Any) -> list[Any]:
        return list(self.rpc_results)

    def is_alive(self) -> bool:
        return self._alive

    def shutdown(self) -> None:
        self.shutdown_called = True
        self._alive = False


def _patch_engine(monkeypatch: pytest.MonkeyPatch, engine: FakeAsyncOmniEngine) -> None:
    monkeypatch.setattr("vllm_omni.entrypoints.omni.AsyncOmniEngine", lambda *args, **kwargs: engine)
    monkeypatch.setattr("vllm_omni.entrypoints.async_omni.AsyncOmniEngine", lambda *args, **kwargs: engine)
    monkeypatch.setattr("vllm_omni.entrypoints.omni_base.omni_snapshot_download", lambda model, *, revision=None: model)
    # Don't add random UUIDs to requests calling .generate since we usually
    # just want to check for present requests anyway, and would need to just
    # strip the UUID. Explicit checks against the mapping are in tests for
    # AsyncOmni, or explicitly set the client req states.
    monkeypatch.setattr(
        "vllm_omni.entrypoints.async_omni.AsyncOmni._get_unique_request_id",
        staticmethod(lambda request_id: request_id),
    )


def _make_base():
    obj = object.__new__(OmniBase)
    obj.engine = MagicMock()
    obj.request_states = {}
    return obj


def test_disabled_stage_metrics_preserve_speech_completion_without_full_merge(monkeypatch):
    base = _make_base()
    base.collect_stage_metrics = False
    base._enable_ar_profiler = False
    base.engine.get_stage_metadata.return_value = StageRuntimeInfo(
        stage_type="llm", final_output=True, final_output_type="audio", model_stage="code2wav"
    )
    base._publish_request_gauges = MagicMock()
    metrics = OrchestratorAggregator(2, False, 0.0, 1)
    diagnostic_latencies = MagicMock()
    diagnostic_latencies.__iter__.side_effect = AssertionError("diagnostic arrays merged")
    for count, reason in [(100, None), (91, "length")]:
        metrics.on_stage_metrics(
            0,
            "req-no-metrics",
            StageRequestStats(
                batch_id=0,
                batch_size=1,
                num_tokens_in=0,
                num_tokens_out=count,
                finish_reason=reason,
                stage_gen_time_ms=0.0,
                rx_transfer_bytes=0,
                rx_decode_time_ms=0.0,
                rx_in_flight_time_ms=0.0,
                stage_stats=StageStats(),
                inter_output_latencies_ms=diagnostic_latencies,
                vllm_itls_ms=diagnostic_latencies,
            ),
            "text",
        )
    merge = MagicMock(wraps=OrchestratorAggregator._merge_stage_metric_event)
    monkeypatch.setattr(OrchestratorAggregator, "_merge_stage_metric_event", merge)
    result = OutputMessage(
        request_id="req-no-metrics",
        stage_id=1,
        engine_outputs=OmniRequestOutput(request_id="req-no-metrics", finished=False, final_output_type="audio"),
        finished=False,
    )

    output = base._process_single_result(result, 1, metrics, {}, 0.0, 1)

    assert output is not None
    counter = SpeechOutputTokenCounter()
    counter.observe(output)
    assert counter.stage0_finish_reason == "length"
    assert counter.total() == 191
    assert "inter_output_latencies_ms" not in output.metrics["stage_metrics"]["0"]
    assert merge.call_count == 2
    assert all(call.kwargs == {"collect_stage_metrics": False} for call in merge.call_args_list)


def test_process_single_result_accepts_scalar_pooling_output(mocker):
    base = _make_base()
    base.collect_stage_metrics = False
    base._enable_ar_profiler = False
    base.engine.get_stage_metadata.return_value = StageRuntimeInfo(
        stage_type="llm",
        final_output=True,
        final_output_type="latent",
        model_stage="pooler",
    )
    base.prom_metrics = mocker.Mock()
    base.mod_metrics = mocker.Mock()
    base._publish_request_gauges = mocker.Mock()
    mocker.patch("vllm_omni.entrypoints.omni_base.observe_modality_at_finalize")

    metrics = mocker.Mock()
    metrics.stage_events = {}
    metrics.stage_first_ts = [None]
    metrics.stage_last_ts = [None]
    metrics.e2e_done = set()
    pooling_output = SimpleNamespace(data=object())
    result = SimpleNamespace(
        request_id="req-pooling",
        stage_id=0,
        replica_id=0,
        stage_submit_ts=1.0,
        metrics=None,
        engine_outputs=SimpleNamespace(
            request_id="req-pooling",
            outputs=pooling_output,
            finished=True,
            final_output_type="latent",
            stage_durations={},
            peak_memory_mb=0.0,
        ),
    )

    output = base._process_single_result(result, 0, metrics, {}, 0.0, 0)

    base.prom_metrics.request_succeeded.assert_called_once()
    assert base.prom_metrics.request_succeeded.call_args.kwargs["finished_reason"] == "stop"
    assert output is not None
    assert output.outputs == [pooling_output]


@pytest.mark.parametrize("typed", [False, True], ids=["legacy", "typed"])
def test_resolve_sampling_params_list_preserves_stage_constraints(typed):
    from vllm_omni.config.omni_config import VllmOmniARStageConfig
    from vllm_omni.config.stage_config import StagePipelineConfig

    base = _make_base()
    base.engine.num_stages = 1
    base.default_sampling_params_list = [SamplingParams(max_tokens=1000, detokenize=False, stop_token_ids=[42])]
    if typed:
        stage = VllmOmniARStageConfig(
            stage_pipeline_config=StagePipelineConfig(
                stage_id=0,
                model_stage="dummy-model",
                sampling_constraints={"detokenize": False, "stop_token_ids": [42]},
            )
        )
    else:
        stage = StageConfig(
            stage_id=0,
            model_stage="dummy-model",
            sampling_constraints={"detokenize": False, "stop_token_ids": [42]},
        ).to_omegaconf()
    base.engine.stage_configs = [stage]
    base.sampling_constraints_list = base._get_sampling_constraints_list(base.engine.stage_configs)
    assert base.sampling_constraints_list == [{"detokenize": False, "stop_token_ids": [42]}]

    resolved_defaults = base.resolve_sampling_params_list(None)
    assert resolved_defaults[0].stop_token_ids == [42]

    caller_params = SamplingParams(seed=1234, max_tokens=7, detokenize=True, stop_token_ids=[7])
    resolved = base.resolve_sampling_params_list(caller_params)

    assert resolved[0] is not caller_params
    assert resolved[0].seed == 1234
    assert resolved[0].max_tokens == 7
    assert resolved[0].detokenize is False
    assert resolved[0].stop_token_ids == [7, 42]
    assert 7 in resolved[0]._all_stop_token_ids
    assert 42 in resolved[0]._all_stop_token_ids
    assert caller_params.detokenize is True
    assert caller_params.stop_token_ids == [7]


def test_resolve_sampling_params_list_merges_required_stop_tokens():
    base = _make_base()
    base.engine.num_stages = 1
    required_stop_ids = [151704, 151645]
    base.default_sampling_params_list = [
        SamplingParams(max_tokens=1000, detokenize=False, stop_token_ids=[99, *required_stop_ids])
    ]
    base.engine.stage_configs = [
        StageConfig(
            stage_id=0,
            model_stage="dummy-model",
            sampling_constraints={"detokenize": False, "stop_token_ids": required_stop_ids},
        ).to_omegaconf()
    ]
    base.sampling_constraints_list = base._get_sampling_constraints_list(base.engine.stage_configs)
    assert base.sampling_constraints_list == [{"detokenize": False, "stop_token_ids": required_stop_ids}]


def test_sampling_constraints_are_forwarded_by_typed_stage_configs():
    config = VllmOmniConfig.from_pipeline_config(OMNI_PIPELINES["qwen3_tts"])

    constraints = OmniBase._get_sampling_constraints_list(config.stage_configs)

    assert constraints == [dict(stage.stage_pipeline_config.sampling_constraints) for stage in config.stage_configs]


@pytest.mark.parametrize("use_defaults", [False, True])
def test_moss_local_output_policy_preserves_codec_streaming(use_defaults):
    from vllm_omni.model_executor.models.moss_tts.pipeline import MOSS_TTS_LOCAL_PIPELINE

    base = _make_base()
    base.engine.num_stages = 2
    base.sampling_constraints_list = [stage.sampling_constraints for stage in MOSS_TTS_LOCAL_PIPELINE.stages]
    base.default_sampling_params_list = [
        base._apply_sampling_constraints(SamplingParams(), constraints)
        for constraints in base.sampling_constraints_list
    ]
    caller = [SamplingParams(output_kind=RequestOutputKind.DELTA) for _ in range(2)]
    result = base.resolve_sampling_params_list(None if use_defaults else caller, allow_delta_coercion=True)

    assert [params.output_kind for params in result] == [RequestOutputKind.FINAL_ONLY, RequestOutputKind.DELTA]
    assert all(params.output_kind == RequestOutputKind.DELTA for params in caller)
    assert base.default_sampling_params_list[0].output_kind == RequestOutputKind.FINAL_ONLY


def _stage_spec(
    stage_id: int,
    *,
    payloads: list[str],
    finished: bool = False,
    image_payloads: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "stage_id": stage_id,
        "payloads": payloads,
        "finished": finished,
        "image_payloads": image_payloads or [],
    }


def _enqueue_outputs(
    engine: FakeAsyncOmniEngine,
    msg: dict[str, Any],
    *,
    stage_specs: list[dict[str, Any]],
) -> None:
    request_id = msg["request_id"]
    for spec in stage_specs:
        payloads = spec["payloads"]
        image_payloads = spec.get("image_payloads", [])
        last_idx = len(payloads) - 1

        for idx, payload_tmpl in enumerate(payloads):
            images = []
            if idx < len(image_payloads):
                images = [image_payloads[idx].format(request_id=request_id, idx=idx)]

            engine.output_q.put_nowait(
                make_output_msg(
                    request_id,
                    spec["stage_id"],
                    payload=payload_tmpl.format(request_id=request_id, idx=idx),
                    output_finished=(idx == last_idx),
                    finished=bool(spec.get("finished")) and idx == last_idx,
                    images=images,
                )
            )


def _enqueue_omni_final_only_outputs(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    sampling_params_list = msg["sampling_params_list"]
    llm_streaming = any(params.output_kind != RequestOutputKind.FINAL_ONLY for params in sampling_params_list[:2])
    stage0_count = 3 if llm_streaming else 1
    stage1_count = 3 if llm_streaming else 1

    _enqueue_outputs(
        engine,
        msg,
        stage_specs=[
            _stage_spec(0, payloads=[f"{{request_id}}-stage0-{idx}" for idx in range(stage0_count)]),
            _stage_spec(1, payloads=[f"{{request_id}}-stage1-{idx}" for idx in range(stage1_count)]),
            _stage_spec(
                2,
                payloads=["{request_id}-stage2-final"],
                finished=True,
                image_payloads=["{request_id}-img-final"],
            ),
        ],
    )


def _enqueue_omni_llm_diffusion_outputs(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    sampling_params_list = msg["sampling_params_list"]
    llm_streaming = sampling_params_list[0].output_kind != RequestOutputKind.FINAL_ONLY
    stage0_count = 3 if llm_streaming else 1

    _enqueue_outputs(
        engine,
        msg,
        stage_specs=[
            _stage_spec(0, payloads=[f"{{request_id}}-text-{idx}" for idx in range(stage0_count)]),
            _stage_spec(
                1,
                payloads=["{request_id}-image-final"],
                finished=True,
                image_payloads=["{request_id}-image"],
            ),
        ],
    )


def _enqueue_async_three_stage_outputs(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    _enqueue_outputs(
        engine,
        msg,
        stage_specs=[
            _stage_spec(0, payloads=[f"{{request_id}}-stage0-{idx}" for idx in range(3)]),
            _stage_spec(1, payloads=[f"{{request_id}}-stage1-{idx}" for idx in range(3)]),
            _stage_spec(
                2,
                payloads=[f"{{request_id}}-stage2-{idx}" for idx in range(3)],
                finished=True,
                image_payloads=[f"{{request_id}}-img-{idx}" for idx in range(3)],
            ),
        ],
    )


def _enqueue_async_finish_outputs(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    _enqueue_outputs(
        engine,
        msg,
        stage_specs=[
            _stage_spec(0, payloads=["{request_id}-stage0"]),
            _stage_spec(
                2,
                payloads=["{request_id}-stage2-final"],
                finished=True,
                image_payloads=["{request_id}-img-final"],
            ),
        ],
    )


def _enqueue_async_diffusion_only_output(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    _enqueue_outputs(
        engine,
        msg,
        stage_specs=[
            _stage_spec(
                0,
                payloads=["{request_id}-diffusion-final"],
                finished=True,
                image_payloads=["{request_id}-image"],
            )
        ],
    )


def _enqueue_async_llm_diffusion_outputs(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    _enqueue_outputs(
        engine,
        msg,
        stage_specs=[
            _stage_spec(0, payloads=[f"{{request_id}}-text-{idx}" for idx in range(3)]),
            _stage_spec(
                1,
                payloads=["{request_id}-image-final"],
                finished=True,
                image_payloads=["{request_id}-image"],
            ),
        ],
    )


def _enqueue_error_message(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    engine.output_q.put_nowait(
        ErrorMessage(
            request_id=msg["request_id"],
            stage_id=0,
            error="engine boom",
        )
    )


def _enqueue_fatal_error_message(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    engine.output_q.put_nowait(
        ErrorMessage(
            fatal=True,
            request_id=msg["request_id"],
            stage_id=2,
            error="engine dead",
        )
    )


@pytest.mark.asyncio
async def test_get_supported_tasks_returns_engine_supported_tasks():
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(supported_tasks=("generate", "speech"))

    supported_tasks = await omni.get_supported_tasks()

    assert supported_tasks == ("generate", "speech")


def test_model_config_and_vllm_config_forward_from_comprehension_stage():
    model_config = SimpleNamespace(model="Qwen/Qwen3-TTS")
    vllm_config = SimpleNamespace(model_config=model_config)
    renderer = SimpleNamespace(name="renderer")
    input_processor = SimpleNamespace(renderer=renderer)
    io_processor = SimpleNamespace(name="io-processor")
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(is_comprehension=False), SimpleNamespace(is_comprehension=True)],
        stage_vllm_configs=[None, vllm_config],
    )
    omni.input_processor = input_processor
    omni.io_processor = io_processor

    assert omni.vllm_config is vllm_config
    assert omni.model_config is model_config
    assert omni.renderer is renderer
    assert omni.input_processor is input_processor
    assert omni.io_processor is io_processor


def test_openai_serving_models_can_consume_async_omni_compat_attrs():
    model_config = SimpleNamespace(model="Qwen/Qwen3-TTS", max_model_len=32768)
    vllm_config = SimpleNamespace(model_config=model_config)
    renderer = SimpleNamespace(name="renderer")
    input_processor = SimpleNamespace(renderer=renderer)
    io_processor = SimpleNamespace(name="io-processor")
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(is_comprehension=True)],
        stage_vllm_configs=[vllm_config],
    )
    omni.input_processor = input_processor
    omni.io_processor = io_processor

    serving_models = OpenAIServingModels(
        engine_client=omni,
        base_model_paths=[BaseModelPath(name="tts-model", model_path="Qwen/Qwen3-TTS")],
    )

    assert serving_models.model_config is model_config
    assert serving_models.renderer is renderer
    assert serving_models.input_processor is input_processor
    # vLLM 0.20 keeps io_processor on the engine client instead of copying it.
    assert serving_models.engine_client.io_processor is io_processor


def test_get_diffusion_od_config_returns_diffusion_stage_config():
    diffusion_od_config = object()
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(stage_type="llm"), SimpleNamespace(stage_type="diffusion")],
        stage_clients=[
            SimpleNamespace(stage_type="llm"),
            SimpleNamespace(stage_type="diffusion", od_config=diffusion_od_config),
        ],
    )

    assert omni.get_diffusion_od_config() is diffusion_od_config


def test_get_diffusion_od_config_falls_back_to_inner_engine():
    diffusion_od_config = object()
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(stage_type="llm"), SimpleNamespace(stage_type="diffusion")],
        stage_clients=[
            SimpleNamespace(stage_type="llm"),
            SimpleNamespace(stage_type="diffusion", _engine=SimpleNamespace(od_config=diffusion_od_config)),
        ],
    )

    assert omni.get_diffusion_od_config() is diffusion_od_config


@pytest.mark.asyncio
async def test_async_omni_rejects_diffusion_list_prompt_without_stage_clients(
    monkeypatch: pytest.MonkeyPatch,
):
    engine = FakeAsyncOmniEngine(stage_metadata=DIFFUSION_ONLY_META)
    engine.stage_clients = []
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        with pytest.raises(ValueError, match="single prompt per request"):
            async for _ in app.generate(prompt=["prompt-1", "prompt-2"], request_id="req-1"):
                pass
    finally:
        app.shutdown()


@pytest.mark.asyncio
async def test_async_omni_yields_only_final_stage_outputs(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=lambda eng, msg: _enqueue_outputs(
            eng,
            msg,
            stage_specs=[
                _stage_spec(1, payloads=["non-final"]),
                _stage_spec(2, payloads=["final"], finished=True, image_payloads=["final-img"]),
            ],
        ),
    )
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        outputs = []
        async for output in app.generate(prompt="hello", request_id="req-1"):
            outputs.append(output)
    finally:
        app.shutdown()

    assert [output.stage_id for output in outputs] == [2]
    assert [output.outputs[0].text for output in outputs] == ["final"]
    assert "req-1" not in app.request_states


@pytest.mark.asyncio
async def test_async_omni_accepts_multiple_final_stage_streams(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META, on_add_request=_enqueue_async_three_stage_outputs)
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        outputs = []
        async for output in app.generate(prompt="hello", request_id="req-1"):
            outputs.append(output)
    finally:
        app.shutdown()

    assert [output.stage_id for output in outputs] == [0, 0, 0, 2, 2, 2]
    assert [output.outputs[0].text for output in outputs] == [
        "req-1-stage0-0",
        "req-1-stage0-1",
        "req-1-stage0-2",
        "req-1-stage2-0",
        "req-1-stage2-1",
        "req-1-stage2-2",
    ]


@pytest.mark.asyncio
async def test_async_omni_stops_on_final_stage_finished(monkeypatch: pytest.MonkeyPatch):
    # Intentionally jump from stage 0 to stage 2: stage 1 is a non-final stage
    # and should be filtered out from the client-visible output stream.
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META, on_add_request=_enqueue_async_finish_outputs)
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        outputs = []
        async for output in app.generate(prompt="hello", request_id="req-1"):
            outputs.append(output)
    finally:
        app.shutdown()

    assert [output.outputs[0].text for output in outputs] == [
        "req-1-stage0",
        "req-1-stage2-final",
    ]
    assert "req-1" not in app.request_states


@pytest.mark.parametrize(
    ("cli_enabled", "stage_enabled"),
    [(False, True), (True, False)],
)
@pytest.mark.parametrize("typed", [False, True], ids=["legacy", "typed"])
def test_execution_summary_follows_resolved_stage_config(monkeypatch, tmp_path, cli_enabled, stage_enabled, typed):
    engine = FakeAsyncOmniEngine(stage_metadata=DIFFUSION_ONLY_META)
    if typed:
        engine.stage_configs = StageConfigFactory.create_typed_default_diffusion(
            str(tmp_path), {"enable_execution_summary": stage_enabled}
        ).stage_configs
    else:
        engine.stage_configs[0].engine_args.enable_execution_summary = stage_enabled
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model", enable_execution_summary=cli_enabled)
    try:
        assert app.enable_execution_summary is stage_enabled
    finally:
        app.shutdown()


@pytest.mark.asyncio
async def test_async_omni_diffusion_only_yields_single_image_output(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(
        stage_metadata=DIFFUSION_ONLY_META,
        on_add_request=_enqueue_async_diffusion_only_output,
    )
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        outputs = []
        async for output in app.generate(prompt="hello", request_id="req-1"):
            outputs.append(output)
    finally:
        app.shutdown()

    assert len(outputs) == 1
    assert outputs[0].stage_id == 0
    assert outputs[0].final_output_type == "image"
    assert outputs[0].images == ["req-1-image"]
    assert outputs[0].outputs[0].text == "req-1-diffusion-final"


@pytest.mark.asyncio
async def test_async_omni_llm_diffusion_yields_text_stream_then_image(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(
        stage_metadata=LLM_DIFFUSION_META,
        on_add_request=_enqueue_async_llm_diffusion_outputs,
    )
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        outputs = []
        async for output in app.generate(prompt="hello", request_id="req-1"):
            outputs.append(output)
    finally:
        app.shutdown()

    assert [output.stage_id for output in outputs] == [0, 0, 0, 1]
    assert [output.final_output_type for output in outputs] == ["text", "text", "text", "image"]
    assert [output.outputs[0].text for output in outputs] == [
        "req-1-text-0",
        "req-1-text-1",
        "req-1-text-2",
        "req-1-image-final",
    ]
    assert outputs[-1].images == ["req-1-image"]
    assert "req-1" not in app.request_states


@pytest.mark.asyncio
async def test_async_omni_abort_yields_terminal_from_requested_final_stage(monkeypatch: pytest.MonkeyPatch):
    stage_metadata = [
        _stage_meta(stage_type="llm", final_output=False, final_output_type=None),
        _stage_meta(stage_type="llm", final_output=True, final_output_type="audio"),
    ]
    engine = FakeAsyncOmniEngine(stage_metadata=stage_metadata)
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")

    async def collect_outputs() -> list[OmniRequestOutput]:
        return [
            output
            async for output in app.generate(
                prompt="hello",
                request_id="req-1",
                output_modalities=["audio"],
            )
        ]

    try:
        generate_task = asyncio.create_task(collect_outputs())
        while not engine.submitted:
            await asyncio.sleep(0)
        await app.abort("req-1")
        outputs = await asyncio.wait_for(generate_task, timeout=1)
    finally:
        app.shutdown()

    assert len(outputs) == 1
    assert outputs[0].stage_id == 1
    assert outputs[0].final_output_type == "audio"
    assert outputs[0].finished is True
    assert outputs[0].outputs[0].finish_reason == "abort"
    assert "req-1" not in app.request_states


@pytest.mark.asyncio
async def test_async_omni_abort_forwards_to_engine(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META)
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")

    # Requests internally have a random UUID appended to the
    # external ID to avoid collisions, so this also tests mapping
    external_req_id = "req-1"
    req_id = "req-1-12345678"
    recorded_failures = []
    try:
        monkeypatch.setattr(
            app,
            "_record_request_failure_once",
            lambda request_id, reason: recorded_failures.append((request_id, reason)),
        )
        app.request_states[req_id] = ClientRequestState(
            request_id=req_id,
            external_request_id=external_req_id,
        )
        await app.abort(external_req_id)
    finally:
        app.shutdown()

    assert engine.aborted == [[req_id]]
    assert external_req_id not in app.request_states
    assert recorded_failures == [(req_id, "client_abort")]


@pytest.mark.asyncio
async def test_async_omni_propagates_fatal_error_context(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META, on_add_request=_enqueue_fatal_error_message)
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        with pytest.raises(EngineDeadError, match="engine dead") as exc_info:
            async for _ in app.generate(prompt="hello", request_id="req-1"):
                pass
    finally:
        app.shutdown()

    assert isinstance(exc_info.value, OmniEngineDeadError)
    assert str(exc_info.value) == "engine dead"
    assert getattr(exc_info.value, "error_stage_id") == 2


def _enqueue_client_error_message(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    engine.output_q.put_nowait(
        ErrorMessage(
            request_id=msg["request_id"],
            stage_id=2,
            error="Input was blocked by Cosmos3 guardrails.",
            status_code=400,
            error_type="BadRequestError",
        )
    )


@pytest.mark.asyncio
async def test_async_omni_propagates_client_error_status(monkeypatch: pytest.MonkeyPatch):
    """A non-fatal client error from the orchestrator must be routed to the
    requesting generate() call (not raised in the shared dispatcher) and
    surface as an OmniClientError carrying status_code/error_type."""
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META, on_add_request=_enqueue_client_error_message)
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        with pytest.raises(OmniClientError) as exc_info:
            async for _ in app.generate(prompt="blocked", request_id="req-1"):
                pass
    finally:
        app.shutdown()

    assert exc_info.value.status_code == 400
    assert exc_info.value.error_type == "BadRequestError"
    assert str(exc_info.value) == "Input was blocked by Cosmos3 guardrails."


def _enqueue_server_error_message(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    engine.output_q.put_nowait(
        ErrorMessage(
            request_id=msg["request_id"],
            stage_id=2,
            error="GPU exploded",
        )
    )


@pytest.mark.asyncio
async def test_async_omni_propagates_server_error_as_runtime(monkeypatch: pytest.MonkeyPatch):
    """A non-fatal error WITHOUT a 4xx status_code is a server fault: it must
    surface as a RuntimeError (-> HTTP 500), not an OmniClientError (-> 400).
    Guards against the fix over-broadly mapping every error to a client error."""
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META, on_add_request=_enqueue_server_error_message)
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        # OmniClientError subclasses ValueError, not RuntimeError, so matching
        # RuntimeError here also proves it was NOT raised as a client error.
        with pytest.raises(RuntimeError) as exc_info:
            async for _ in app.generate(prompt="boom", request_id="req-1"):
                pass
    finally:
        app.shutdown()

    assert not isinstance(exc_info.value, OmniClientError)
    assert str(exc_info.value) == "GPU exploded"


def test_omni_generate_py_generator_yields_final_outputs_for_each_request(monkeypatch: pytest.MonkeyPatch):
    sampling_params = [SamplingParams(max_tokens=8) for _ in range(3)]
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        default_sampling_params_list=sampling_params,
        on_add_request=_enqueue_omni_final_only_outputs,
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    outputs = list(app.generate(["p1", "p2"], py_generator=True, use_tqdm=False))

    assert len(outputs) == 4
    assert [output.stage_id for output in outputs] == [0, 2, 0, 2]
    assert [output.outputs[0].text for output in outputs] == [
        f"{engine.submitted[0]['request_id']}-stage0-0",
        f"{engine.submitted[0]['request_id']}-stage2-final",
        f"{engine.submitted[1]['request_id']}-stage0-0",
        f"{engine.submitted[1]['request_id']}-stage2-final",
    ]
    assert engine.shutdown_called is not True


def test_omni_generate_returns_list_when_not_using_generator(monkeypatch: pytest.MonkeyPatch):
    sampling_params = [SamplingParams(max_tokens=8) for _ in range(3)]
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        default_sampling_params_list=sampling_params,
        on_add_request=_enqueue_omni_final_only_outputs,
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        outputs = app.generate(["p1", "p2"], py_generator=False, use_tqdm=False)
    finally:
        app.shutdown()

    assert isinstance(outputs, list)
    assert len(outputs) == 4
    assert [output.stage_id for output in outputs] == [0, 2, 0, 2]


def test_omni_generate_diffusion_only_yields_single_image_per_request(monkeypatch: pytest.MonkeyPatch):
    sampling_params = [SamplingParams(max_tokens=8)]
    engine = FakeAsyncOmniEngine(
        stage_metadata=DIFFUSION_ONLY_META,
        default_sampling_params_list=sampling_params,
        on_add_request=_enqueue_async_diffusion_only_output,
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    outputs = list(app.generate(["p1", "p2"], py_generator=True, use_tqdm=False))

    assert len(outputs) == 2
    assert [output.stage_id for output in outputs] == [0, 0]
    assert [output.final_output_type for output in outputs] == ["image", "image"]
    assert [output.outputs[0].text for output in outputs] == [
        f"{engine.submitted[0]['request_id']}-diffusion-final",
        f"{engine.submitted[1]['request_id']}-diffusion-final",
    ]
    assert [output.images for output in outputs] == [
        [f"{engine.submitted[0]['request_id']}-image"],
        [f"{engine.submitted[1]['request_id']}-image"],
    ]
    assert engine.shutdown_called is not True


def test_omni_generate_llm_diffusion_yields_final_text_then_image_per_request(
    monkeypatch: pytest.MonkeyPatch,
):
    sampling_params = [SamplingParams(max_tokens=8) for _ in range(2)]
    engine = FakeAsyncOmniEngine(
        stage_metadata=LLM_DIFFUSION_META,
        default_sampling_params_list=sampling_params,
        on_add_request=_enqueue_omni_llm_diffusion_outputs,
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    outputs = list(app.generate(["p1", "p2"], py_generator=True, use_tqdm=False))

    assert len(outputs) == 4
    assert [output.stage_id for output in outputs] == [0, 1, 0, 1]
    assert [output.final_output_type for output in outputs] == ["text", "image", "text", "image"]
    assert [output.outputs[0].text for output in outputs] == [
        f"{engine.submitted[0]['request_id']}-text-0",
        f"{engine.submitted[0]['request_id']}-image-final",
        f"{engine.submitted[1]['request_id']}-text-0",
        f"{engine.submitted[1]['request_id']}-image-final",
    ]
    assert [output.images for output in outputs] == [
        [],
        [f"{engine.submitted[0]['request_id']}-image"],
        [],
        [f"{engine.submitted[1]['request_id']}-image"],
    ]
    assert engine.submitted[0]["sampling_params_list"][0].output_kind == RequestOutputKind.FINAL_ONLY
    assert engine.shutdown_called is not True


def test_omni_abort_forwards_to_engine(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META)
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    recorded_failures = []
    try:
        monkeypatch.setattr(
            app,
            "_record_request_failure_once",
            lambda request_id, reason: recorded_failures.append((request_id, reason)),
        )
        app.request_states["req-1"] = object()
        app.abort("req-1")
    finally:
        app.shutdown()

    assert engine.aborted == [["req-1"]]
    assert "req-1" not in app.request_states
    assert recorded_failures == [("req-1", "client_abort")]


def test_omni_forces_final_only_on_llm_stages(monkeypatch: pytest.MonkeyPatch):
    sampling_params = [SamplingParams(max_tokens=8) for _ in range(3)]
    original_diffusion_output_kind = sampling_params[2].output_kind
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        default_sampling_params_list=sampling_params,
        on_add_request=_enqueue_omni_final_only_outputs,
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        outputs = list(app.generate(["p1"], py_generator=True, use_tqdm=False))
    finally:
        if not engine.shutdown_called:
            app.shutdown()

    submitted_params = engine.submitted[0]["sampling_params_list"]
    assert submitted_params[0].output_kind == RequestOutputKind.FINAL_ONLY
    assert submitted_params[1].output_kind == RequestOutputKind.FINAL_ONLY
    assert submitted_params[2].output_kind == original_diffusion_output_kind
    assert len(outputs) == 2


@pytest.mark.parametrize("request_id", [None, "removed"])
def test_fatal_error_raises_engine_dead(request_id: str | None):
    base = _make_base()
    msg = ErrorMessage(error="orchestrator crashed", fatal=True, request_id=request_id)

    with pytest.raises(EngineDeadError, match="orchestrator crashed"):
        base._handle_output_message(msg)


def test_non_fatal_error_for_unknown_request_is_ignored():
    base = _make_base()
    active_state = ClientRequestState("active")
    base.request_states["active"] = active_state
    msg = ErrorMessage(error="cancelled request failed", request_id="removed")

    assert base._handle_output_message(msg) == (True, None, None, None)
    assert base.request_states == {"active": active_state}


def test_non_fatal_error_raises_runtime():
    base = _make_base()
    msg = ErrorMessage(error="something wrong")

    with pytest.raises(RuntimeError, match="something wrong"):
        base._handle_output_message(msg)


def test_non_fatal_client_error_raises_omni_client_error():
    """A non-fatal ErrorMessage carrying a 4xx status_code (e.g. a guardrail
    block) must surface as an OmniClientError with the metadata intact, not a
    bare RuntimeError. This covers the offline/sync Omni consumer path."""
    base = _make_base()
    msg = ErrorMessage(
        error="Input was blocked by Cosmos3 guardrails.",
        status_code=400,
        error_type="BadRequestError",
    )

    with pytest.raises(OmniClientError) as exc_info:
        base._handle_output_message(msg)

    assert exc_info.value.status_code == 400
    assert exc_info.value.error_type == "BadRequestError"
    assert str(exc_info.value) == "Input was blocked by Cosmos3 guardrails."


_NON_400_CLIENT_ERRORS = [
    pytest.param(429, "RateLimitError", id="429-too-many-requests"),
    pytest.param(413, "PayloadTooLargeError", id="413-payload-too-large"),
    pytest.param(422, "UnprocessableEntityError", id="422-unprocessable-entity"),
    pytest.param(403, "PermissionDeniedError", id="403-forbidden"),
]


@pytest.mark.parametrize(
    ("status_code", "error_type"), [pytest.param(400, "BadRequestError", id="400")] + _NON_400_CLIENT_ERRORS
)
def test_client_error_metadata_round_trip_preserves_4xx(status_code: int, error_type: str):
    original = OmniClientError("blocked", status_code=status_code, error_type=error_type)

    # Outbound: what the broad `except Exception` handlers serialize.
    carried_status, carried_type = client_error_metadata(original)
    assert carried_status == status_code
    assert carried_type == error_type
    assert is_client_error_status(carried_status)

    # Inbound: reconstruction at the consuming end.
    rebuilt = client_error_from_metadata("blocked", status_code=carried_status, error_type=carried_type)
    assert isinstance(rebuilt, OmniClientError)
    assert rebuilt.status_code == status_code
    assert rebuilt.error_type == error_type
    assert str(rebuilt) == "blocked"


@pytest.mark.parametrize(("status_code", "error_type"), _NON_400_CLIENT_ERRORS)
def test_non_fatal_client_error_preserves_non_400_status(status_code: int, error_type: str):
    base = _make_base()
    msg = ErrorMessage(
        error="client side failure",
        status_code=status_code,
        error_type=error_type,
    )

    with pytest.raises(OmniClientError) as exc_info:
        base._handle_output_message(msg)

    assert exc_info.value.status_code == status_code
    assert exc_info.value.error_type == error_type
    assert str(exc_info.value) == "client side failure"


@pytest.mark.parametrize(
    "status_code",
    [
        pytest.param(None, id="no-status"),
        pytest.param(399, id="399-below-4xx"),
        pytest.param(500, id="500-server-error"),
        pytest.param(503, id="503-service-unavailable"),
    ],
)
def test_non_fatal_non_4xx_status_raises_runtime(status_code: int | None):
    base = _make_base()
    msg = ErrorMessage(
        error="server side failure",
        status_code=status_code,
        error_type="ShouldBeIgnoredForNon4xx",
    )

    with pytest.raises(RuntimeError) as exc_info:
        base._handle_output_message(msg)

    assert not isinstance(exc_info.value, OmniClientError)
    assert str(exc_info.value) == "server side failure"


def _make_enqueue_client_error(
    status_code: int,
    error_type: str,
    error_text: str,
) -> Callable[[FakeAsyncOmniEngine, dict[str, Any]], None]:
    def _enqueue(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
        engine.output_q.put_nowait(
            ErrorMessage(
                request_id=msg["request_id"],
                stage_id=2,
                error=error_text,
                status_code=status_code,
                error_type=error_type,
            )
        )

    return _enqueue


@pytest.mark.asyncio
@pytest.mark.parametrize(("status_code", "error_type"), _NON_400_CLIENT_ERRORS)
async def test_async_omni_propagates_non_400_client_error_status(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    error_type: str,
):
    error_text = f"blocked with {status_code}"
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=_make_enqueue_client_error(status_code, error_type, error_text),
    )
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        with pytest.raises(OmniClientError) as exc_info:
            async for _ in app.generate(prompt="blocked", request_id="req-1"):
                pass
    finally:
        app.shutdown()

    assert exc_info.value.status_code == status_code
    assert exc_info.value.error_type == error_type
    assert str(exc_info.value) == error_text


class _FakeStagePool:
    def __init__(self, clients: list, stage_id: int = 0):
        self.clients = clients
        self.stage_id = stage_id


def test_async_omni_errored_property_alive():
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        is_alive=lambda: True,
        stage_pools=[_FakeStagePool(clients=[SimpleNamespace()])],
    )

    assert omni.errored is False
    assert omni.is_stopped is False


def test_async_omni_errored_property_dead_engine():
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        is_alive=lambda: False,
        stage_pools=[_FakeStagePool(clients=[SimpleNamespace()])],
    )

    assert omni.errored is True
    assert omni.is_stopped is True


def test_async_omni_errored_false_when_stage_dead():
    # errored is process-fatal only: a dead stage must not trip the serving
    # precheck, or requests that never touch that stage would be rejected too.
    # Stage liveness surfaces via check_health / per-request dispatch failures.
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        is_alive=lambda: True,
        stage_pools=[_FakeStagePool(clients=[SimpleNamespace(_engine_dead=True)])],
    )

    assert omni.errored is False


def test_async_omni_errored_false_when_a_replica_survives():
    # Per-replica fault isolation (#4285): one replica dies, another lives →
    # the stage is still serving, so the engine is not errored.
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        is_alive=lambda: True,
        stage_pools=[_FakeStagePool(clients=[SimpleNamespace(_engine_dead=True), SimpleNamespace()])],
    )

    assert omni.errored is False


def test_async_omni_errored_false_when_evicted_replica_leaves_stage_empty():
    # Even a fully evicted stage (all slots None/dead) is not process-fatal;
    # only orchestrator death makes errored True.
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        is_alive=lambda: True,
        stage_pools=[_FakeStagePool(clients=[None, SimpleNamespace(_engine_dead=True)])],
    )

    assert omni.errored is False


def _enqueue_stage_error(
    engine: FakeAsyncOmniEngine,
    msg,
    *,
    error_text: str,
    kill_engine: bool = False,
):
    """Enqueue a stage error output, optionally killing the engine."""
    if kill_engine:
        engine._alive = False
    engine_output = OmniRequestOutput.from_error(msg["request_id"], error_text)
    engine.output_q.put_nowait(
        OutputMessage(
            request_id=msg["request_id"],
            stage_id=0,
            engine_outputs=engine_output,
            finished=False,
        )
    )


@pytest.mark.asyncio
async def test_async_omni_propagates_engine_dead_error(monkeypatch: pytest.MonkeyPatch):
    """When the engine is dead and an error output arrives, ``generate()``
    must raise ``EngineDeadError`` (not plain ``RuntimeError``)."""

    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=lambda eng, msg: _enqueue_stage_error(eng, msg, error_text="worker OOM", kill_engine=True),
    )
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        with pytest.raises(EngineDeadError, match="worker OOM"):
            async for _ in app.generate(prompt="hello", request_id="req-dead"):
                pass
    finally:
        app.shutdown()


@pytest.mark.asyncio
async def test_async_omni_propagates_engine_generate_error(monkeypatch: pytest.MonkeyPatch):
    """When the engine is alive but a stage error occurs, ``generate()``
    must raise ``EngineGenerateError`` (recoverable, not ``EngineDeadError``)."""

    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=lambda eng, msg: _enqueue_stage_error(eng, msg, error_text="diffusion step failed"),
    )
    _patch_engine(monkeypatch, engine)

    app = AsyncOmni("dummy-model")
    try:
        with pytest.raises(EngineGenerateError):
            async for _ in app.generate(prompt="hello", request_id="req-recover"):
                pass
    finally:
        app.shutdown()


# ───────── OmniBase.check_health() aggregation ─────────


def test_check_health_passes_when_all_healthy():
    base = _make_base()
    base.engine.is_alive.return_value = True
    healthy_stage = SimpleNamespace(check_health=lambda: None)
    base.engine.stage_pools = [_FakeStagePool([healthy_stage])]
    base.check_health()  # should not raise


def test_check_health_raises_when_stage_dead():
    base = _make_base()
    base.engine.is_alive.return_value = True

    def _raise_dead() -> None:
        raise EngineDeadError("Stage-1 engine core is dead")

    dead_stage = SimpleNamespace(check_health=_raise_dead)
    base.engine.stage_pools = [_FakeStagePool([dead_stage], stage_id=1)]
    with pytest.raises(EngineDeadError, match="Stage-1"):
        base.check_health()


def test_check_health_raises_when_orchestrator_dead():
    base = _make_base()
    base.engine.is_alive.return_value = False
    base.engine.stage_clients = []
    with pytest.raises(EngineDeadError, match="not alive"):
        base.check_health()


# ───────── OmniBase.errored property ─────────


def test_omni_base_errored_false_when_alive():
    base = _make_base()
    base.engine.is_alive.return_value = True
    base.engine.stage_pools = [_FakeStagePool([SimpleNamespace()])]
    assert base.errored is False


def test_omni_base_is_running_true_when_stage_engine_dead():
    # is_running tracks the orchestrator only; a dead stage must not make
    # `errored and not is_running` true, which would let terminate_if_errored
    # kill the server on a partial failure.
    base = _make_base()
    base.engine.is_alive.return_value = True
    base.engine.stage_pools = [_FakeStagePool([SimpleNamespace(_engine_dead=True)])]
    assert base.is_running is True


def test_omni_base_is_running_true_when_stage_resources_engine_dead():
    base = _make_base()
    base.engine.is_alive.return_value = True
    base.engine.stage_pools = [_FakeStagePool([SimpleNamespace(resources=SimpleNamespace(engine_dead=True))])]
    assert base.is_running is True


def test_omni_base_errored_true_when_orchestrator_dead():
    base = _make_base()
    base.engine.is_alive.return_value = False
    base.engine.stage_clients = []
    assert base.errored is True


def test_omni_base_errored_false_when_stage_engine_dead():
    # Process-fatal only: the serving precheck reads errored before routing,
    # so a dead stage here would reject requests that never touch it.
    base = _make_base()
    base.engine.is_alive.return_value = True
    dead_stage = SimpleNamespace(_engine_dead=True)
    base.engine.stage_pools = [_FakeStagePool([dead_stage])]
    assert base.errored is False


def test_omni_base_errored_false_when_stage_resources_engine_dead():
    base = _make_base()
    base.engine.is_alive.return_value = True
    dead_stage = SimpleNamespace(resources=SimpleNamespace(engine_dead=True))
    base.engine.stage_pools = [_FakeStagePool([dead_stage])]
    assert base.errored is False


# ───────── Omni (sync) EngineDeadError / EngineGenerateError ─────────


def test_omni_propagates_engine_dead_error(monkeypatch: pytest.MonkeyPatch):
    """When the engine is dead and a stage error output arrives,
    ``Omni.generate()`` must raise ``EngineDeadError``."""
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=lambda eng, msg: _enqueue_stage_error(eng, msg, error_text="worker OOM", kill_engine=True),
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        with pytest.raises(EngineDeadError, match="worker OOM"):
            list(app.generate(["hello"], py_generator=False, use_tqdm=False))
    finally:
        app.shutdown()


def test_omni_propagates_engine_generate_error(monkeypatch: pytest.MonkeyPatch):
    """When the engine is alive but a stage error occurs,
    ``Omni.generate()`` must raise ``EngineGenerateError`` (recoverable)."""
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=lambda eng, msg: _enqueue_stage_error(eng, msg, error_text="diffusion step failed"),
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        with pytest.raises(EngineGenerateError):
            list(app.generate(["hello"], py_generator=False, use_tqdm=False))
    finally:
        app.shutdown()


def test_omni_errored_property_alive(monkeypatch: pytest.MonkeyPatch):
    """Omni.errored (inherited from OmniBase) returns False when healthy."""
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META)
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        assert app.errored is False
    finally:
        app.shutdown()


def test_omni_errored_property_dead_engine(monkeypatch: pytest.MonkeyPatch):
    """Omni.errored returns True when the orchestrator is dead."""
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META)
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        engine._alive = False
        assert app.errored is True
    finally:
        app.shutdown()


def test_omni_errored_property_dead_stage(monkeypatch: pytest.MonkeyPatch):
    """Omni.errored stays False when only a stage client dies (process-fatal
    semantics): the request-level failure and check_health carry the signal."""
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META)
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        engine.stage_clients[0]._engine_dead = True
        assert app.errored is False
    finally:
        app.shutdown()


def test_omni_pygenerator_does_not_kill_engine(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=_enqueue_async_three_stage_outputs,
    )

    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    # Evaluating the generator should not shut down the engine
    list(app.generate(["hello"], py_generator=True))
    assert not engine.shutdown_called


def test_omni_generator_close_cleans_up(monkeypatch: pytest.MonkeyPatch):
    """Ensure that a closed generator cleans things up properly."""
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=_enqueue_async_three_stage_outputs,
    )

    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")

    # Create a generator and start to evaluate it to make sure the request isn't aborted yet
    my_gen = app.generate(["hello"], py_generator=True)
    next(my_gen)
    request_id = engine.submitted[0]["request_id"]
    assert engine.aborted == []
    assert request_id in app.request_states

    # Close it and make sure the sure it's aborted, but without killing engine
    my_gen.close()
    assert engine.aborted == [[request_id]]
    assert request_id not in app.request_states
    assert not engine.shutdown_called


def test_del_shutsdown_engine(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=_enqueue_async_three_stage_outputs,
    )

    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    assert not engine.shutdown_called
    del app
    gc.collect()
    assert engine.shutdown_called


def _client_error_then_outputs(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
    """First request is rejected with a 4xx client error; later ones complete normally."""
    if len(engine.submitted) == 1:
        _enqueue_client_error_message(engine, msg)
    else:
        _enqueue_omni_final_only_outputs(engine, msg)


def test_omni_generate_client_error_keeps_engine_usable(monkeypatch: pytest.MonkeyPatch):
    """Issue #8449: a non-fatal client error must fail only that generate() call.

    The rejected request is aborted and the error propagates with its status
    metadata, but the engine stays up so the next generate() succeeds, matching
    AsyncOmni. Before the fix list-mode generate() closed the engine and the
    second call died with janus.ShutDown.
    """
    sampling_params = [SamplingParams(max_tokens=8) for _ in range(3)]
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        default_sampling_params_list=sampling_params,
        on_add_request=_client_error_then_outputs,
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        with pytest.raises(OmniClientError) as exc_info:
            app.generate(["blocked"], use_tqdm=False)

        assert exc_info.value.status_code == 400
        assert exc_info.value.error_type == "BadRequestError"
        rejected_id = engine.submitted[0]["request_id"]
        assert engine.aborted == [[rejected_id]]
        assert rejected_id not in app.request_states
        assert not engine.shutdown_called

        outputs = app.generate(["p2"], use_tqdm=False)
    finally:
        app.shutdown()

    assert [output.stage_id for output in outputs] == [0, 2]
    assert len(engine.submitted) == 2


@pytest.mark.parametrize("py_generator", [False, True], ids=["list", "generator"])
@pytest.mark.parametrize(
    ("enqueue_error", "exception_type"),
    [
        pytest.param(_enqueue_client_error_message, OmniClientError, id="client-error"),
        pytest.param(_enqueue_error_message, RuntimeError, id="server-error"),
    ],
)
def test_omni_generate_discards_errors_from_aborted_batch(
    monkeypatch: pytest.MonkeyPatch,
    py_generator: bool,
    enqueue_error: Callable[[FakeAsyncOmniEngine, dict[str, Any]], None],
    exception_type: type[Exception],
):
    def enqueue_batch_errors_then_outputs(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
        if msg["prompt"] == "valid":
            _enqueue_omni_final_only_outputs(engine, msg)
        else:
            enqueue_error(engine, msg)

    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=enqueue_batch_errors_then_outputs,
    )
    _patch_engine(monkeypatch, engine)
    app = Omni("dummy-model")
    try:
        with pytest.raises(exception_type) as exc_info:
            list(app.generate(["bad-1", "bad-2"], py_generator=py_generator, use_tqdm=False))

        assert type(exc_info.value) is exception_type
        assert len(engine.submitted) == 2
        assert len(engine.aborted) == 1
        assert set(engine.aborted[0]) == {msg["request_id"] for msg in engine.submitted}
        assert not app.request_states
        assert engine.output_q.qsize() == 1
        assert not engine.shutdown_called

        outputs = list(app.generate(["valid"], py_generator=py_generator, use_tqdm=False))

        assert [output.stage_id for output in outputs] == [0, 2]
        assert len(engine.submitted) == 3
        assert len(engine.aborted) == 1
        assert engine.output_q.empty()
        assert not app.request_states
        assert not engine.shutdown_called
    finally:
        app.shutdown()


def test_omni_generate_server_error_keeps_engine_usable(monkeypatch: pytest.MonkeyPatch):
    """A non-fatal server-side error (RuntimeError, no 4xx status) also leaves the engine up."""
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=_enqueue_error_message,
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    try:
        with pytest.raises(RuntimeError, match="engine boom") as exc_info:
            app.generate(["boom"], use_tqdm=False)
        assert not isinstance(exc_info.value, OmniClientError)
        assert not engine.shutdown_called
        assert engine.aborted == [[engine.submitted[0]["request_id"]]]
    finally:
        app.shutdown()


def test_omni_generate_fatal_error_still_closes_engine(monkeypatch: pytest.MonkeyPatch):
    """A fatal ErrorMessage means the engine is unusable: generate() keeps closing it."""
    engine = FakeAsyncOmniEngine(
        stage_metadata=THREE_STAGE_META,
        on_add_request=_enqueue_fatal_error_message,
    )
    _patch_engine(monkeypatch, engine)

    app = Omni("dummy-model")
    with pytest.raises(EngineDeadError, match="engine dead") as exc_info:
        app.generate(["dead"], use_tqdm=False)

    assert isinstance(exc_info.value, OmniEngineDeadError)
    assert engine.shutdown_called


@pytest.mark.parametrize("py_generator", [False, True])
def test_omni_submit_error_aborts_partial_batch(monkeypatch: pytest.MonkeyPatch, py_generator: bool):
    def reject_bad_prompt(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
        if msg["prompt"] == "bad":
            raise ValueError("invalid prompt")
        if msg["prompt"] == "retry":
            _enqueue_omni_final_only_outputs(engine, msg)

    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META, on_add_request=reject_bad_prompt)
    _patch_engine(monkeypatch, engine)
    app = Omni("dummy-model")
    try:
        with pytest.raises(ValueError, match="invalid prompt"):
            list(app.generate(["ok", "bad", "not submitted"], py_generator=py_generator, use_tqdm=False))

        assert [msg["prompt"] for msg in engine.submitted] == ["ok", "bad"]
        assert len(engine.aborted) == 1
        assert set(engine.aborted[0]) == {msg["request_id"] for msg in engine.submitted}
        assert not app.request_states
        assert not engine.shutdown_called
        outputs = list(app.generate(["retry"], py_generator=py_generator, use_tqdm=False))
        assert [output.stage_id for output in outputs] == [0, 2]
    finally:
        app.shutdown()


def test_omni_generate_dead_orchestrator_closes_engine(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META)
    _patch_engine(monkeypatch, engine)
    app = Omni("dummy-model")

    def dead_orchestrator() -> None:
        engine._alive = False
        raise RuntimeError("Orchestrator died unexpectedly. See logs above.")

    monkeypatch.setattr(engine, "try_get_output", dead_orchestrator)
    try:
        with pytest.raises(RuntimeError, match="Orchestrator died unexpectedly"):
            app.generate(["hello"], use_tqdm=False)
        assert engine.shutdown_called
        assert engine.aborted == [[engine.submitted[0]["request_id"]]]
        assert not app.request_states
    finally:
        app.shutdown()


# ───────── AsyncOmni.shutdown() fails in-flight requests ─────────


@pytest.mark.asyncio
async def test_async_omni_shutdown_ends_in_flight_streams(monkeypatch: pytest.MonkeyPatch):
    """A shutdown after partial output must terminate every active stream."""
    engine = FakeAsyncOmniEngine(
        on_add_request=lambda eng, msg: eng.output_q.put_nowait(
            make_output_msg(
                msg["request_id"],
                0,
                payload="partial",
                output_finished=False,
            )
        )
    )
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    streaming = {request_id: asyncio.Event() for request_id in ("req-1", "req-2")}

    async def drain(request_id: str) -> None:
        async for _ in app.generate(prompt="hello", request_id=request_id):
            streaming[request_id].set()

    streams = [asyncio.create_task(drain(request_id)) for request_id in streaming]
    try:
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in streaming.values())),
            timeout=5,
        )

        app.shutdown()
        results = await asyncio.wait_for(
            asyncio.gather(*streams, return_exceptions=True),
            timeout=5,
        )
        assert all(isinstance(result, OmniEngineDeadError) for result in results)
        assert engine.shutdown_called
        assert app.request_states == {}
    finally:
        app.shutdown()
        for stream in streams:
            stream.cancel()
        await asyncio.gather(*streams, return_exceptions=True)


async def _consume_async(gen) -> None:
    """Drain an async generator so the test only observes the exception."""
    async for _ in gen:
        pass


@pytest.mark.asyncio
async def test_async_omni_shutdown_rejects_request_racing_the_snapshot(monkeypatch: pytest.MonkeyPatch):
    loop = asyncio.get_running_loop()
    serving_thread = threading.current_thread()
    first_streaming = asyncio.Event()
    snapshot_taken = asyncio.Event()
    late_submitted = threading.Event()
    snapshot_threads: list[threading.Thread] = []

    def on_add_request(engine: FakeAsyncOmniEngine, msg: dict[str, Any]) -> None:
        if msg["request_id"] == "req-late":
            late_submitted.set()
        else:
            engine.output_q.put_nowait(make_output_msg("req-first", 0, payload="partial", output_finished=False))

    engine = FakeAsyncOmniEngine(on_add_request=on_add_request)
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")

    class RequestStates(dict[str, ClientRequestState]):
        armed = True

        def values(self):
            snapshot = self.copy().values()
            if not self.armed:
                return snapshot
            self.armed = False
            snapshot_threads.append(threading.current_thread())
            # Schedule the late request as soon as the first snapshot is taken.
            # A worker-thread snapshot can overlap that request's registration.
            if threading.current_thread() is serving_thread:
                snapshot_taken.set()
            else:
                loop.call_soon_threadsafe(snapshot_taken.set)
                assert late_submitted.wait(timeout=5)
            return snapshot

    async def drain_first() -> None:
        async for _ in app.generate(prompt="hello", request_id="req-first"):
            first_streaming.set()

    async def drain_late() -> None:
        await snapshot_taken.wait()
        await _consume_async(app.generate(prompt="hello", request_id="req-late"))

    streams = [asyncio.create_task(drain_first()), asyncio.create_task(drain_late())]
    try:
        await asyncio.wait_for(first_streaming.wait(), timeout=5)
        pump = app.final_output_task
        assert pump is not None and not pump.done()
        app.request_states = RequestStates(app.request_states)

        await asyncio.wait_for(asyncio.to_thread(app.shutdown), timeout=6)
        result = await asyncio.wait_for(asyncio.gather(*streams, return_exceptions=True), timeout=2)
        assert all(isinstance(exc, OmniEngineDeadError) and "shutting down" in str(exc) for exc in result), result
        assert snapshot_threads == [serving_thread]
        assert not late_submitted.is_set()
        assert not app.request_states
        assert engine.shutdown_called
        assert app.final_output_task is None and pump.cancelled()
    finally:
        for stream in streams:
            stream.cancel()
        await asyncio.gather(*streams, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [True, False], ids=["paused", "sleeping"])
async def test_async_omni_shutdown_releases_admission_waiters(monkeypatch: pytest.MonkeyPatch, paused: bool):
    engine = FakeAsyncOmniEngine()
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    app._paused = paused
    if not paused:
        app._sleeping_tags.add("kv_cache")

    parked = asyncio.Event()
    original_wait = app._pause_cond.wait

    async def observe_wait() -> bool:
        parked.set()
        return await original_wait()

    monkeypatch.setattr(app._pause_cond, "wait", observe_wait)
    waiting = asyncio.create_task(_consume_async(app.generate(prompt="hello", request_id="req-parked")))
    try:
        await asyncio.wait_for(parked.wait(), timeout=5)
        assert not app.request_states
        assert app.final_output_task is None

        await asyncio.wait_for(asyncio.to_thread(app.shutdown), timeout=5)

        with pytest.raises(OmniEngineDeadError, match="shutting down"):
            await asyncio.wait_for(waiting, timeout=1)
        with pytest.raises(OmniEngineDeadError, match="shutting down"):
            await asyncio.wait_for(_consume_async(app.generate(prompt="hello", request_id="req-later")), timeout=1)
        assert not engine.submitted
        assert not app.request_states
        assert app.final_output_task is None
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("start_input_pump", [True, False], ids=["waiting-for-input", "before-pump-start"])
async def test_async_omni_shutdown_releases_first_streaming_input(
    monkeypatch: pytest.MonkeyPatch, start_input_pump: bool
):
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META[:1])
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    input_started = asyncio.Event()
    cleanup_started = asyncio.Event()
    input_closed = asyncio.Event()
    allow_cleanup = asyncio.Event()
    allow_input = asyncio.Event()

    async def inputs() -> AsyncGenerator[StreamingInput, None]:
        input_started.set()
        try:
            await allow_input.wait()
            yield StreamingInput(prompt={"prompt_token_ids": [1]})
        finally:
            cleanup_started.set()
            await allow_cleanup.wait()
            input_closed.set()

    if start_input_pump:
        # An abort ACK may arrive while the input iterator is releasing its resources.
        abort = engine.abort_async

        async def acknowledge_abort(request_ids, timeout=None):
            await cleanup_started.wait()
            return await abort(request_ids, timeout)

        monkeypatch.setattr(engine, "abort_async", acknowledge_abort)

    original_add_streaming = app._add_streaming_input_request
    pumps: list[asyncio.Task] = []

    async def capture_input_pump(**kwargs) -> asyncio.Task:
        pump = await original_add_streaming(**kwargs)
        pumps.append(pump)
        if not start_input_pump:
            # The pump is queued on this loop and has yet to execute its try/finally.
            app.shutdown()
        return pump

    monkeypatch.setattr(app, "_add_streaming_input_request", capture_input_pump)
    waiting = asyncio.create_task(_consume_async(app.generate(prompt=inputs(), request_id="req-input")))
    try:
        if start_input_pump:
            await asyncio.wait_for(input_started.wait(), timeout=5)
            assert app.request_states["req-input"].input_stream_task is pumps[0]
            await asyncio.wait_for(asyncio.to_thread(app.shutdown), timeout=5)

        with pytest.raises(OmniEngineDeadError, match="shutting down"):
            await asyncio.wait_for(waiting, timeout=1)
        allow_cleanup.set()
        assert len(pumps) == 1
        await asyncio.wait_for(asyncio.gather(*pumps, return_exceptions=True), timeout=1)
        assert input_started.is_set() is start_input_pump
        assert input_closed.is_set() is start_input_pump
        assert not allow_input.is_set()
        assert not engine.submitted
        assert not app.request_states
        assert app.final_output_task is None
    finally:
        allow_cleanup.set()
        waiting.cancel()
        await asyncio.gather(waiting, *pumps, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
async def test_async_omni_executor_shutdown_delivers_terminal_errors_before_engine_teardown(
    monkeypatch: pytest.MonkeyPatch,
):
    engine = FakeAsyncOmniEngine(
        on_add_request=lambda eng, msg: eng.output_q.put_nowait(
            make_output_msg(msg["request_id"], 0, payload="partial", output_finished=False)
        )
    )
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    streaming = {request_id: asyncio.Event() for request_id in ("req-1", "req-2")}

    async def drain(request_id: str) -> None:
        async for _ in app.generate(prompt="hello", request_id=request_id):
            streaming[request_id].set()

    loop = asyncio.get_running_loop()
    real_schedule = loop.call_soon_threadsafe
    frontend_scheduled = asyncio.Event()
    engine_started = asyncio.Event()
    release_frontend = asyncio.Event()
    pending_frontend: list[asyncio.Task] = []
    fatal_enqueued: set[str] = set()
    fatal_at_teardown: list[set[str]] = []
    worker: threading.Thread | None = None
    frontend_intercepted = False

    async def delay_frontend(callback, args, context) -> None:
        frontend_scheduled.set()
        await release_frontend.wait()
        loop.call_soon(callback, *args, context=context)

    def schedule(callback, *args, context=None):
        nonlocal frontend_intercepted
        if threading.current_thread() is worker and not frontend_intercepted:
            frontend_intercepted = True

            def defer() -> None:
                pending_frontend.append(loop.create_task(delay_frontend(callback, args, context)))

            return real_schedule(defer)
        return real_schedule(callback, *args, context=context)

    def observe_queue(queue) -> None:
        put = queue.put_nowait

        def record(message) -> None:
            if isinstance(message, ErrorMessage) and message.fatal:
                assert asyncio.get_running_loop() is loop
                assert message.request_id is not None
                fatal_enqueued.add(message.request_id)
            put(message)

        monkeypatch.setattr(queue, "put_nowait", record)

    engine_shutdown = engine.shutdown

    def teardown() -> None:
        fatal_at_teardown.append(fatal_enqueued.copy())
        real_schedule(engine_started.set)
        engine_shutdown()

    def launcher_shutdown() -> None:
        nonlocal worker
        worker = threading.current_thread()
        app.shutdown()

    streams = [asyncio.create_task(drain(request_id)) for request_id in streaming]
    shutdown = None
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in streaming.values())), timeout=5)
        for state in app.request_states.values():
            observe_queue(state.queue)
        monkeypatch.setattr(loop, "call_soon_threadsafe", schedule)
        monkeypatch.setattr(engine, "shutdown", teardown)

        shutdown = loop.run_in_executor(None, launcher_shutdown)
        await asyncio.wait_for(frontend_scheduled.wait(), timeout=5)
        # Give the executor time to reach teardown while the frontend callback
        # is held. An implementation that waits for the callback cannot enter.
        with suppress(TimeoutError):
            await asyncio.wait_for(engine_started.wait(), timeout=0.25)
        release_frontend.set()

        await asyncio.wait_for(shutdown, timeout=5)
        results = await asyncio.wait_for(asyncio.gather(*streams, return_exceptions=True), timeout=5)
        assert all(isinstance(result, OmniEngineDeadError) for result in results)
        assert fatal_at_teardown == [set(streaming)]
        assert not app.request_states
    finally:
        release_frontend.set()
        if shutdown is not None:
            await asyncio.wait_for(asyncio.gather(shutdown, return_exceptions=True), timeout=5)
        for stream in streams:
            stream.cancel()
        await asyncio.gather(*streams, *pending_frontend, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
async def test_executor_shutdown_with_full_downstream_stage_queue(monkeypatch: pytest.MonkeyPatch):
    engine = FakeAsyncOmniEngine()
    stage_engine = object.__new__(AsyncOmniEngine)
    requests = janus.Queue(maxsize=1)
    stage_engine.request_queue = requests
    monkeypatch.setattr(engine, "add_next_stage_input_async", stage_engine.add_next_stage_input_async, raising=False)
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    stage_input = NextStageInputMessage(
        request_id="original",
        source_stage_id=0,
        receiver_stage_id=1,
        requests=[],
        submit_kwargs=None,
        stage_output=None,
        prompt="hello",
        sampling_params_list=[],
    )
    requests.sync_q.put_nowait(stage_input)
    # Bound the test even if a synchronous put blocks the entire serving loop.
    watchdog = threading.Timer(5, requests.close)
    watchdog.start()
    stage = asyncio.create_task(app.run_downstream_stage(stage_input, request_id="downstream"))
    try:
        await asyncio.sleep(0)
        assert app.request_states and not stage.done()
        await asyncio.wait_for(asyncio.to_thread(app.shutdown), timeout=2)
        assert engine.shutdown_called
        assert requests.sync_q.get_nowait() is stage_input
        with pytest.raises(OmniEngineDeadError, match="shutting down"):
            await asyncio.wait_for(stage, timeout=2)
        assert not app.request_states
    finally:
        watchdog.cancel()
        await requests.aclose()
        await asyncio.gather(stage, return_exceptions=True)
        app.shutdown()


# ───────── AsyncOmni.shutdown(timeout) drains accepted requests ─────────


@pytest.mark.asyncio
async def test_shutdown_drains_first_in_flight_before_generate(monkeypatch):
    engine = FakeAsyncOmniEngine()
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    draining = asyncio.Event()
    monkeypatch.setattr(app, "_on_drain_start", draining.set)
    try:
        async with app.in_flight():
            assert app._output_loop is asyncio.get_running_loop()
            with pytest.raises(RuntimeError, match="outside the serving event loop"):
                app.shutdown(timeout=5)
            shutdown = asyncio.create_task(asyncio.to_thread(app.shutdown, timeout=5))
            await asyncio.wait_for(draining.wait(), timeout=2)
            app.shutdown(timeout=5)
            app.shutdown()
            assert not app._frontend_shutting_down
            assert not engine.shutdown_called
        await asyncio.wait_for(shutdown, timeout=2)
        assert engine.shutdown_called
    finally:
        app.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("second_timeout", [5, 0, None])
async def test_concurrent_shutdown_waits_for_drain(monkeypatch, mocker, second_timeout):
    engine = FakeAsyncOmniEngine(stage_metadata=DIFFUSION_ONLY_META)
    engine.stage_configs[0].model_config = {"enable_sleep_mode": True}
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    app.enable_idle_sleep(300.0)
    teardown = mocker.spy(engine, "shutdown")
    draining = asyncio.Event()
    monkeypatch.setattr(app, "_on_drain_start", draining.set)
    loop = asyncio.get_running_loop()
    waiting = asyncio.Event()
    wait = app._shutdown_done.wait

    def wait_for_owner():
        loop.call_soon_threadsafe(waiting.set)
        assert wait(timeout=5)
        assert engine.shutdown_called

    monkeypatch.setattr(app._shutdown_done, "wait", wait_for_owner)
    async with app.in_flight():
        first = loop.run_in_executor(None, app.shutdown, 5)
        await asyncio.wait_for(draining.wait(), timeout=2)
        second = loop.run_in_executor(None, app.shutdown, second_timeout)
        await asyncio.wait_for(waiting.wait(), timeout=2)
        assert not first.done() and not second.done()
        assert not app._idle_closed
        assert not app._frontend_shutting_down
        teardown.assert_not_called()

    await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
    assert app._idle_closed and app._frontend_shutting_down
    teardown.assert_called_once_with()


def test_shutdown_closes_engine_when_loop_closes_before_drain(monkeypatch, mocker):
    engine = FakeAsyncOmniEngine()
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    teardown = mocker.spy(engine, "shutdown")
    loop = asyncio.new_event_loop()
    loop.close()
    monkeypatch.setattr(loop, "is_running", lambda: True)
    app._output_loop = loop

    app.shutdown(timeout=5)
    assert app.is_shutting_down
    teardown.assert_called_once_with()


def test_shutdown_owner_signals_completion_on_engine_error(monkeypatch, mocker):
    engine = FakeAsyncOmniEngine()
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni("dummy-model")
    wait = mocker.patch.object(app._shutdown_done, "wait")

    def teardown():
        app.shutdown(timeout=5)
        raise RuntimeError("engine shutdown failed")

    monkeypatch.setattr(engine, "shutdown", teardown)
    with pytest.raises(RuntimeError, match="engine shutdown failed"):
        app.shutdown(timeout=0)
    wait.assert_not_called()
    assert app._shutdown_done.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["finished", "timeout", "shutdown_error"])
async def test_shutdown_drains_streaming_input(monkeypatch, outcome):
    engine = FakeAsyncOmniEngine(stage_metadata=THREE_STAGE_META[:1])
    _patch_engine(monkeypatch, engine)
    monkeypatch.setattr(AsyncOmni, "model_config", SimpleNamespace(is_encoder_decoder=False))
    app = AsyncOmni("dummy-model")
    started = asyncio.Event()
    draining = asyncio.Event()
    monkeypatch.setattr(app, "_on_drain_start", draining.set)
    updates = []

    async def update(*, request_id, prompt, resumable, **kwargs):
        updates.append((prompt, resumable))
        if not resumable:
            if outcome == "shutdown_error":
                raise OmniServerShuttingDownError()
            engine.output_q.put(make_output_msg(request_id, 0, payload="done", output_finished=True))

    monkeypatch.setattr(engine, "add_streaming_update_async", update, raising=False)

    async def inputs():
        started.set()
        await draining.wait()
        yield StreamingInput(prompt="first")
        if outcome == "timeout":
            await asyncio.Event().wait()
        yield StreamingInput(prompt="second")

    async def consume():
        return [out async for out in app.generate(inputs(), request_id="stream")]

    request = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        timeout = 0.1 if outcome == "timeout" else 5
        await asyncio.wait_for(asyncio.to_thread(app.shutdown, timeout=timeout), timeout=2)
        if outcome == "finished":
            assert (await request)[-1].finished
            assert updates == [("second", True), ({"prompt_token_ids": [0]}, False)]
        else:
            with pytest.raises(OmniServerShuttingDownError):
                await request
        assert [msg["prompt"] for msg in engine.submitted] == ["first"]
    finally:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_metadata", [DIFFUSION_ONLY_META, THREE_STAGE_META])
async def test_shutdown_waits_for_final_output_and_in_flight_work(monkeypatch, stage_metadata):
    submitted = asyncio.Event()
    postprocess_started = asyncio.Event()
    release_postprocess = asyncio.Event()
    engine = FakeAsyncOmniEngine(stage_metadata=stage_metadata, on_add_request=lambda *_: submitted.set())
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni(model="dummy-model")

    async def consume():
        async with app.in_flight():
            outputs = [output async for output in app.generate("prompt", request_id="draining")]
            postprocess_started.set()
            await release_postprocess.wait()
            return outputs

    request = asyncio.create_task(consume())
    await asyncio.wait_for(submitted.wait(), timeout=2)
    shutdown = asyncio.create_task(asyncio.to_thread(app.shutdown, timeout=5))
    try:
        await asyncio.sleep(0.05)
        assert not shutdown.done()
        assert not engine.shutdown_called
        with pytest.raises(OmniServerShuttingDownError, match="shutting down") as exc_info:
            await anext(app.generate("prompt", request_id="late"))
        err_resp = create_error_response(exc_info.value)
        assert err_resp.error.code == 503
        assert err_resp.error.type == "ServiceUnavailableError"
        assert len(engine.submitted) == 1

        engine.output_q.put(make_output_msg("draining", len(stage_metadata) - 1, payload="done", output_finished=True))
        await asyncio.wait_for(postprocess_started.wait(), timeout=2)
        assert not shutdown.done()
        assert not engine.shutdown_called

        release_postprocess.set()
        outputs = await asyncio.wait_for(request, timeout=2)
        await asyncio.wait_for(shutdown, timeout=2)
        assert outputs[-1].finished
        assert engine.shutdown_called
        app.shutdown(timeout=5)
    finally:
        release_postprocess.set()
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        await shutdown
        app.shutdown()


@pytest.mark.asyncio
async def test_shutdown_ends_unstarted_lifecycle_diffusion_request(monkeypatch):
    submitted: list[str] = []
    two_submitted = asyncio.Event()

    def on_add(_eng, msg):
        submitted.append(msg["request_id"])
        if len(submitted) == 2:
            two_submitted.set()

    engine = FakeAsyncOmniEngine(stage_metadata=DIFFUSION_ONLY_META, on_add_request=on_add)
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni(model="dummy-model")
    sp = OmniDiffusionSamplingParams(emit_request_lifecycle=True)

    async def consume(req_id: str):
        return [output async for output in app.generate("prompt", request_id=req_id, sampling_params_list=[sp])]

    running = asyncio.create_task(consume("running"))
    queued = asyncio.create_task(consume("queued"))
    await asyncio.wait_for(two_submitted.wait(), timeout=2)
    engine.output_q.put(make_output_msg(submitted[0], 0, payload="started", output_finished=False))
    await asyncio.sleep(0.05)

    shutdown = asyncio.create_task(asyncio.to_thread(app.shutdown, timeout=5))
    try:
        with pytest.raises(OmniServerShuttingDownError, match="shutting down"):
            await asyncio.wait_for(queued, timeout=2)
        assert not shutdown.done()
        engine.output_q.put(make_output_msg(submitted[0], 0, payload="done", output_finished=True))
        outputs = await asyncio.wait_for(running, timeout=2)
        await asyncio.wait_for(shutdown, timeout=2)
        assert outputs[-1].finished
    finally:
        for task in (running, queued):
            task.cancel()
        await asyncio.gather(running, queued, shutdown, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", ["submit", "input", "abort_timeout"])
async def test_shutdown_releases_pending_request(monkeypatch, pending):
    started = asyncio.Event()
    blocked = asyncio.Event()
    engine = FakeAsyncOmniEngine(on_add_request=lambda *_: started.set())
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni(model="dummy-model")

    async def blocked_submit(**_kwargs):
        started.set()
        await blocked.wait()

    async def blocked_abort(*_args, **_kwargs):
        await blocked.wait()

    async def input_stream():
        started.set()
        await blocked.wait()
        yield StreamingInput(prompt="unused")

    if pending == "submit":
        monkeypatch.setattr(engine, "add_request_async", blocked_submit)
    elif pending == "abort_timeout":
        monkeypatch.setattr(engine, "abort_async", blocked_abort)
        monkeypatch.setattr("vllm_omni.entrypoints.async_omni.ABORT_TIMEOUT_S", 0.02)
        monkeypatch.setattr("vllm_omni.entrypoints.async_omni_base.ABORT_TIMEOUT_S", 0.02)

    async def consume():
        prompt = input_stream() if pending == "input" else "prompt"
        return [output async for output in app.generate(prompt, request_id="pending")]

    request = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), timeout=2)
    try:
        await asyncio.wait_for(asyncio.to_thread(app.shutdown, timeout=0.01), timeout=2)
        with pytest.raises(OmniServerShuttingDownError, match="shutting down"):
            await asyncio.wait_for(request, timeout=2)
        assert not app.request_states
        assert not app._pending_submits
        assert engine.shutdown_called
    finally:
        blocked.set()
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
async def test_shutdown_rejects_request_waiting_for_resume(monkeypatch):
    engine = FakeAsyncOmniEngine(stage_metadata=DIFFUSION_ONLY_META)
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni(model="dummy-model")
    await app.pause_generation()
    request = asyncio.create_task(anext(app.generate("prompt", request_id="paused")))
    await asyncio.sleep(0)
    try:
        await asyncio.wait_for(asyncio.to_thread(app.shutdown, timeout=5), timeout=1)
        with pytest.raises(OmniServerShuttingDownError, match="shutting down"):
            await asyncio.wait_for(request, timeout=1)
        assert not engine.submitted
    finally:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, 0.05])
@pytest.mark.parametrize("stage_metadata", [DIFFUSION_ONLY_META, THREE_STAGE_META])
async def test_shutdown_aborts_unfinished_request(monkeypatch, timeout, stage_metadata):
    submitted = asyncio.Event()
    engine = FakeAsyncOmniEngine(stage_metadata=stage_metadata, on_add_request=lambda *_: submitted.set())
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni(model="dummy-model")

    async def consume():
        return [output async for output in app.generate("prompt", request_id="unfinished")]

    request = asyncio.create_task(consume())
    await asyncio.wait_for(submitted.wait(), timeout=2)
    try:
        started = time.monotonic()
        await asyncio.wait_for(asyncio.to_thread(app.shutdown, timeout=timeout), timeout=2)
        assert time.monotonic() - started >= timeout
        with pytest.raises(OmniServerShuttingDownError, match="shutting down"):
            await asyncio.wait_for(request, timeout=2)
        assert engine.shutdown_called
        assert not app.request_states
    finally:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
async def test_shutdown_drain_keeps_idle_sleep_open_until_drain_finishes(monkeypatch):
    submitted = asyncio.Event()
    engine = FakeAsyncOmniEngine(stage_metadata=DIFFUSION_ONLY_META, on_add_request=lambda *_: submitted.set())
    engine.stage_configs[0].model_config = {"enable_sleep_mode": True}
    monkeypatch.setattr(engine, "check_health_async", lambda: asyncio.sleep(0), raising=False)
    _patch_engine(monkeypatch, engine)
    app = AsyncOmni(model="dummy-model")
    app.enable_idle_sleep(300.0)

    async def consume():
        return [output async for output in app.generate("prompt", request_id="draining-idle")]

    request = asyncio.create_task(consume())
    await asyncio.wait_for(submitted.wait(), timeout=2)
    shutdown = asyncio.create_task(asyncio.to_thread(app.shutdown, timeout=5))
    try:
        await asyncio.sleep(0.05)
        await app.check_health()
        engine.output_q.put(make_output_msg("draining-idle", 0, payload="done", output_finished=True))
        await asyncio.wait_for(request, timeout=2)
        await asyncio.wait_for(shutdown, timeout=2)
        with pytest.raises(OmniEngineDeadError, match="Idle sleep closed"):
            await app.check_health()
    finally:
        request.cancel()
        await asyncio.gather(request, shutdown, return_exceptions=True)
        app.shutdown()
