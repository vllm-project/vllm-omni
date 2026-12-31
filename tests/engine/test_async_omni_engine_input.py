# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import janus
import pytest
import torch
from pytest_mock import MockerFixture
from transformers import LlamaConfig
from vllm.config import ModelConfig, VllmConfig
from vllm.inputs.engine import tokens_input
from vllm.pooling_params import PoolingParams
from vllm.renderers import renderer_from_config
from vllm.sampling_params import SamplingParams
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.input_processor import InputProcessor

from tests.model_executor.models.chatterbox.helpers import DEPLOY, random_voice, stage_vllm_config, write_model_dir
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import STREAMING_UPDATE_TRANSFORM_ATTR, on_streaming_updates
from vllm_omni.data_entry_keys import returns_stage_payload
from vllm_omni.distributed.omni_coordinator import ReplicaInfo, ReplicaStatus
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.engine.async_engine_utils import scope_stage_replica_mm_uuids
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine, StageRuntimeInfo
from vllm_omni.engine.messages import AddCompanionRequestMessage, StageSubmissionMessage
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.engine.stage_init_utils import build_stage0_input_processor
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.chatterbox.conditioning import build_prompt
from vllm_omni.model_executor.models.chatterbox.pipeline import CHATTERBOX_ORIGINAL_PIPELINE
from vllm_omni.model_executor.stage_input_processors.bagel import ExpandedPrompt
from vllm_omni.transformers_utils.configs.chatterbox import ChatterboxConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def original_admission_engine(tmp_path: Path) -> Iterator[AsyncOmniEngine]:
    """Admission as the engine runs it, short of the engine's processes.

    ``AsyncOmniEngine.__init__`` launches the orchestrator and every stage, so
    the engine gets what that sets up for admission instead: the input
    processor built from the deploy file's stage 0 config, the deploy file's
    default budget, the pipeline's admission hooks, and the request queue.
    """
    engine = object.__new__(AsyncOmniEngine)
    engine.default_sampling_params_list = [SamplingParams(max_tokens=1000)]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)
    engine.input_processor = build_stage0_input_processor(
        stage_vllm_config(write_model_dir(tmp_path), DEPLOY["original"], 0)
    )
    engine.request_queue = janus.Queue()
    for name in ("prompt_transform_func", "prompt_expand_func"):
        setattr(engine, name, resolve_obj_by_qualname(getattr(CHATTERBOX_ORIGINAL_PIPELINE.stages[0], name)))
    yield engine
    engine.request_queue.close()


def original_admission_prompt(weight: float) -> dict:
    voice = random_voice(2, 2)
    return build_prompt([12, 13, 14], voice, ChatterboxConfig("original"), exaggeration=0.5, cfg_weight=weight)


# A guided request gets its companion whatever stage it ends at: the atomic
# CFG scheduler admits a cfg_group member only together with its twin.
@pytest.mark.parametrize("weight,final_stage_id", [(0.0, 0), (0.0, 1), (0.5, 0), (0.5, 1)])
@pytest.mark.parametrize("max_tokens", [None, 64])
def test_original_offline_admission_preserves_the_requests_budget(
    original_admission_engine, weight, final_stage_id, max_tokens
):
    engine = original_admission_engine
    params = None if max_tokens is None else [SamplingParams(max_tokens=max_tokens, min_tokens=max_tokens)]
    engine.add_request(
        "original", original_admission_prompt(weight), sampling_params_list=params, final_stage_id=final_stage_id
    )
    message = engine.request_queue.sync_q.get_nowait()
    assert message.sampling_params_list[0].max_tokens == (1000 if params is None else 64)
    assert message.sampling_params_list[0].min_tokens == (0 if params is None else 64)
    assert engine.request_queue.sync_q.qsize() == int(weight != 0)
    parent_info = deserialize_additional_information(message.prompt.additional_information)
    assert parent_info["omni_final_stage_id"] == final_stage_id
    if weight != 0:
        companion = engine.request_queue.sync_q.get_nowait()
        companion_info = deserialize_additional_information(companion.prompt.additional_information)
        assert parent_info["cfg_group"]["role"] == "cond"
        assert companion_info["cfg_group"]["role"] == "uncond"
        assert companion_info["omni_final_stage_id"] == 0
        assert companion.parent_id == "original"
        assert companion.companion_id == "original__cfg_uncond"


def test_unguided_stage0_only_request_is_not_expanded(original_admission_engine):
    """Without a cfg_group the stage-0-only gate keeps the expansion hook idle.

    The prompt carries a guidance weight, so the pipeline's expansion hook
    would add a companion if it were called.
    """
    engine = original_admission_engine
    prompt = original_admission_prompt(0.5)
    del prompt["additional_information"]["cfg_group"]
    engine.add_request("plain", prompt, final_stage_id=0)
    message = engine.request_queue.sync_q.get_nowait()
    assert message.request_id == "plain"
    assert engine.request_queue.sync_q.empty()


class _SyntheticSyncQueueShutDownError(Exception):
    pass


def test_abort_is_noop_for_empty_request_ids(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = False
    engine.request_queue = mocker.Mock()

    engine.abort([])

    engine.request_queue.sync_q.put.assert_not_called()


def test_abort_is_noop_after_shutdown_starts(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = True
    engine.request_queue = mocker.Mock()

    engine.abort(["req-1"])

    engine.request_queue.sync_q.put.assert_not_called()


def test_abort_tolerates_queue_close_race_during_shutdown(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = False
    engine.request_queue = mocker.Mock()
    mocker.patch(
        "vllm_omni.engine.async_engine_utils._JANUS_SYNC_QUEUE_SHUTDOWN",
        _SyntheticSyncQueueShutDownError,
    )

    def close_queue_during_abort(*args, **kwargs):
        del args, kwargs
        engine._shutdown_called = True
        raise _SyntheticSyncQueueShutDownError

    engine.request_queue.sync_q.put.side_effect = close_queue_during_abort

    engine.abort(["req-1"])


def test_abort_tolerates_legacy_janus_close_error_during_shutdown(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = False
    engine.request_queue = mocker.Mock()
    mocker.patch(
        "vllm_omni.engine.async_engine_utils._JANUS_SYNC_QUEUE_SHUTDOWN",
        None,
    )

    def close_queue_during_abort(*args, **kwargs):
        del args, kwargs
        engine._shutdown_called = True
        raise RuntimeError("Operation on the closed queue is forbidden")

    engine.request_queue.sync_q.put.side_effect = close_queue_during_abort

    engine.abort(["req-1"])


def test_abort_surfaces_unrelated_legacy_runtime_error_during_shutdown(
    mocker: MockerFixture,
):
    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = False
    engine.request_queue = mocker.Mock()
    mocker.patch(
        "vllm_omni.engine.async_engine_utils._JANUS_SYNC_QUEUE_SHUTDOWN",
        None,
    )

    def fail_during_abort(*args, **kwargs):
        del args, kwargs
        engine._shutdown_called = True
        raise RuntimeError("unrelated queue failure")

    engine.request_queue.sync_q.put.side_effect = fail_during_abort

    with pytest.raises(RuntimeError, match="unrelated queue failure"):
        engine.abort(["req-1"])


def test_abort_surfaces_unexpected_closed_queue(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = False
    engine.request_queue = mocker.Mock()
    mocker.patch(
        "vllm_omni.engine.async_engine_utils._JANUS_SYNC_QUEUE_SHUTDOWN",
        _SyntheticSyncQueueShutDownError,
    )
    engine.request_queue.sync_q.put.side_effect = _SyntheticSyncQueueShutDownError

    with pytest.raises(_SyntheticSyncQueueShutDownError):
        engine.abort(["req-1"])


def _make_engine_core_request(request_id: str = "req-1") -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 1, 1],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def test_build_add_request_message_normalizes_watermark_opt_out():
    """Ensure disabling watermark is handled consistently across multistage pipelines."""
    engine = object.__new__(AsyncOmniEngine)
    engine.stage_metadata = [
        StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm"),
        StageRuntimeInfo(final_output=True, final_output_type="audio", stage_type="diffusion"),
        StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm"),
    ]
    params = [SamplingParams(watermarking=False), OmniDiffusionSamplingParams(watermarking=True), PoolingParams()]

    msg = engine._build_add_request_message(
        request_id="req-1",
        prompt=_make_engine_core_request(),
        sampling_params_list=params,
        final_stage_id=1,
    )

    # Since we disabled watermarking on one stage, all stages should disabled watermark, but the
    # original request params should not be mutated, since doing so could mutate model default
    # sampling params and leak into future requests. Pooling stages never watermark.
    llm_params, diffusion_params, pooling_params = msg.sampling_params_list
    assert not llm_params.watermarking and not diffusion_params.watermarking
    assert pooling_params is params[2]
    assert [params[0].watermarking, params[1].watermarking] == [False, True]


def test_unsupported_mrv2_sampling_is_rejected_before_queue_and_does_not_poison_engine(
    mocker: MockerFixture,
):
    """A rejected request must not prevent the next valid request from landing."""
    engine = object.__new__(AsyncOmniEngine)
    engine.default_sampling_params_list = [SamplingParams(max_tokens=8)]
    engine.stage_metadata = [
        StageRuntimeInfo(
            final_output=False,
            final_output_type=None,
            stage_type="llm",
            mrv2_unsupported_sampling_params=("repetition_penalty",),
        )
    ]
    engine.request_queue = mocker.Mock()
    engine.prompt_expand_func = None

    with pytest.raises(ValueError, match="repetition_penalty"):
        engine.add_request(
            request_id="unsupported",
            prompt=_make_engine_core_request("unsupported"),
            sampling_params_list=[SamplingParams(max_tokens=8, repetition_penalty=1.2)],
        )
    engine.request_queue.sync_q.put.assert_not_called()

    engine.add_request(
        request_id="valid",
        prompt=_make_engine_core_request("valid"),
        sampling_params_list=[SamplingParams(max_tokens=8)],
    )
    engine.request_queue.sync_q.put.assert_called_once()


def test_build_add_request_message_preserves_additional_information(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("speech",)

    input_processor = mocker.Mock()
    input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.input_processor = input_processor

    output_processor = mocker.Mock()
    engine.output_processors = [output_processor]

    prompt = {
        "prompt_token_ids": [1, 1, 1],
        "additional_information": {
            "text": ["hello world"],
            "speaker": ["vivian"],
        },
    }

    msg = engine._build_add_request_message(
        request_id="req-1",
        prompt=prompt,
        sampling_params_list=[params],
        final_stage_id=0,
        arrival_time=0.0,
    )

    request = msg.prompt
    assert isinstance(request, OmniEngineCoreRequest)
    assert request.external_req_id == "req-1"
    assert request.additional_information is not None
    assert request.additional_information.entries["text"].list_data == ["hello world"]
    assert request.additional_information.entries["speaker"].list_data == ["vivian"]
    output_processor.add_request.assert_not_called()


def test_build_add_request_message_preserves_kv_hints_after_omni_payload_upgrade(mocker):
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.kv_hints import KvHintsEnvelope

    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)
    processor = mocker.create_autospec(InputProcessor, instance=True)
    hints = KvHintsEnvelope("1", "hint-message", [])

    def process(**kwargs):
        request = _make_engine_core_request()
        request.kv_hints = kwargs["kv_hints"]
        return request

    processor.process_inputs.side_effect = process
    engine.input_processor = processor
    msg = engine._build_add_request_message(
        request_id="req-1",
        prompt={"prompt_token_ids": [1], "additional_information": {"speaker": "voice"}},
        sampling_params_list=[params],
        kv_hints=hints,
    )
    assert processor.process_inputs.call_args.kwargs["kv_hints"] is hints
    assert isinstance(msg.prompt, OmniEngineCoreRequest)
    assert msg.prompt.kv_hints is hints
    assert msg.prompt.additional_information is not None


def test_build_add_request_message_injects_global_id_before_prompt_transform(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("speech",)

    input_processor = mocker.Mock()
    input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.input_processor = input_processor
    engine.output_processors = [mocker.Mock()]

    seen_global_ids: list[list[str]] = []

    def transform(prompt, _sampling_params):
        seen_global_ids.append(prompt["additional_information"]["global_request_id"])
        return prompt

    engine.prompt_transform_func = transform
    prompt = {"prompt_token_ids": [1, 1, 1]}

    message = engine._build_add_request_message(
        request_id="req-1",
        prompt=prompt,
        sampling_params_list=[params],
        final_stage_id=0,
        arrival_time=0.0,
    )

    assert seen_global_ids == [["req-1"]]
    assert message.original_prompt["additional_information"]["global_request_id"] == ["req-1"]


def test_build_add_request_message_prepares_mooncake_prefill_params(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    decode_params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params, decode_params]
    engine._pd_pair = (0, 1)
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)

    input_processor = mocker.Mock()
    input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.input_processor = input_processor
    engine.output_processors = [mocker.Mock()]

    msg = engine._build_add_request_message(
        request_id="req-pd",
        prompt={"prompt_token_ids": [1, 2, 3]},
        sampling_params_list=[params, decode_params],
        final_stage_id=2,
    )

    prefill_params = msg.sampling_params_list[0]
    kv_params = prefill_params.extra_args["kv_transfer_params"]
    assert prefill_params.max_tokens == 1
    assert kv_params["do_remote_decode"] is True
    assert kv_params["do_remote_prefill"] is False
    assert kv_params["transfer_id"] == "xfer-req-pd"
    assert input_processor.process_inputs.call_args.kwargs["params"] is prefill_params
    assert params.max_tokens == 8
    assert params.extra_args is None
    assert msg.sampling_params_list[1] is decode_params
    assert decode_params.max_tokens == 8 and decode_params.extra_args is None


def test_build_add_request_message_prepares_nonzero_pd_prefill_stage(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    stage0_params = SamplingParams(max_tokens=8)
    decode_default = SamplingParams(max_tokens=16, temperature=0.0, extra_args={"pd_resume_from_prefill": True})
    engine.default_sampling_params_list = [stage0_params, decode_default, decode_default]
    engine._pd_pair = (1, 2)
    engine.stage_metadata = [
        StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm"),
        StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm"),
        StageRuntimeInfo(final_output=True, final_output_type="image", stage_type="llm"),
    ]
    engine.supported_tasks = ("generate",)

    input_processor = mocker.Mock()
    input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.input_processor = input_processor
    engine.output_processors = [mocker.Mock(), mocker.Mock(), mocker.Mock()]

    msg = engine._build_add_request_message(
        request_id="req-pd-nonzero",
        prompt={"prompt_token_ids": [1, 2, 3]},
        sampling_params_list=[stage0_params, decode_default, decode_default],
        final_stage_id=2,
    )

    prefill = msg.sampling_params_list[1]
    decode = msg.sampling_params_list[2]
    assert prefill.max_tokens == 16
    assert prefill.stop == [] and prefill.detokenize is False
    assert prefill.extra_args["pd_prefill_one_token"] is True
    assert prefill.extra_args["kv_transfer_params"]["do_remote_decode"] is True
    assert decode.max_tokens == 16
    assert decode.extra_args["pd_resume_from_prefill"] is True
    assert msg.sampling_params_list[0] is stage0_params


@pytest.mark.parametrize("intent_carrier", ["prefill", "decode"])
def test_build_add_request_message_applies_pd_sampling_intent_before_prefill(mocker: MockerFixture, intent_carrier):
    engine = object.__new__(AsyncOmniEngine)
    prefill_params = SamplingParams(max_tokens=8, temperature=0.0, seed=42)
    decode_params = SamplingParams(
        max_tokens=8,
        temperature=1.0,
        seed=42,
        extra_args={"pd_resume_from_prefill": True},
    )
    if intent_carrier == "prefill":
        prefill_params.extra_args = {"temperature": 0.7}
    else:
        decode_params.extra_args["temperature"] = 0.7
    engine.default_sampling_params_list = [prefill_params, decode_params]
    engine._pd_pair = (0, 1)
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)

    input_processor = mocker.Mock()
    input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.input_processor = input_processor
    engine.output_processors = [mocker.Mock()]

    msg = engine._build_add_request_message(
        request_id="req-pd-temp",
        prompt={"prompt_token_ids": [1, 2, 3]},
        sampling_params_list=[prefill_params, decode_params],
        final_stage_id=2,
    )

    prefill = msg.sampling_params_list[0]
    decode = msg.sampling_params_list[1]
    assert prefill.temperature == 0.7
    assert decode.temperature == 0.7
    assert prefill.seed == 42
    assert decode.seed == 42
    assert prefill.extra_args["pd_prefill_one_token"] is True
    assert prefill.extra_args["pd_resume_from_prefill"] is True
    assert decode.extra_args["pd_resume_from_prefill"] is True
    # The caller-owned request objects are not mutated by the intent pass.
    assert prefill_params.temperature == 0.0
    assert decode_params.temperature == 1.0


def test_build_add_request_message_preserves_model_intermediate_buffer(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("speech",)

    input_processor = mocker.Mock()
    input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.input_processor = input_processor

    output_processor = mocker.Mock()
    engine.output_processors = [output_processor]

    hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    prompt = {
        "prompt_token_ids": [1, 1, 1],
        "model_intermediate_buffer": {
            "ids": {"tts": [11, 12]},
            "hidden_states": {"tts": hidden},
        },
    }

    msg = engine._build_add_request_message(
        request_id="req-1",
        prompt=prompt,
        sampling_params_list=[params],
        final_stage_id=0,
        arrival_time=0.0,
    )

    request = msg.prompt
    assert isinstance(request, OmniEngineCoreRequest)
    assert request.additional_information is not None
    assert request.additional_information.entries["global_request_id"].list_data == ["req-1"]
    assert request.additional_information.entries["omni_final_stage_id"].scalar_data == 0
    assert isinstance(request.model_intermediate_buffer, dict)
    info = request.model_intermediate_buffer
    assert info["ids"]["tts"] == [11, 12]
    assert torch.equal(info["hidden_states"]["tts"], hidden)


def test_cfg_companion_suppresses_payload_but_forces_kv_transfer(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    engine.prompt_expand_func = lambda *_args: [
        ExpandedPrompt(
            prompt={"prompt": "negative"},
            role="cfg_text",
            request_id_suffix="__cfg_text",
        )
    ]
    engine.supported_tasks = ("generate",)
    engine.input_processor = mocker.Mock()
    engine.input_processor.process_inputs.return_value = _make_engine_core_request("req__cfg_text")
    engine.request_queue = mocker.Mock()

    engine._enqueue_cfg_companions(
        parent_id="req",
        original_prompt={"prompt": "positive"},
        stage0_params=params,
        sampling_params_list=[params],
    )

    message = engine.request_queue.sync_q.put.call_args.args[0]
    metadata = deserialize_additional_information(message.prompt.additional_information)
    assert metadata["omni_final_stage_id"] == 0
    assert metadata["omni_force_kv_transfer"] is True


def test_build_add_request_message_with_resumable_streaming(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)

    input_processor = mocker.Mock()
    input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.input_processor = input_processor

    output_processor = mocker.Mock()
    engine.output_processors = [output_processor]

    msg = engine._build_add_request_message(
        request_id="req-stream",
        prompt={"prompt_token_ids": [1, 2, 3]},
        sampling_params_list=[params],
        final_stage_id=0,
        resumable=True,
        message_type="streaming_update",
    )

    assert msg.type == "streaming_update"
    input_processor.process_inputs.assert_called_once()
    assert input_processor.process_inputs.call_args.kwargs["resumable"] is True


@pytest.mark.parametrize("message_type", ["add_request", "streaming_update"])
@pytest.mark.parametrize("update_mark", ["unmarked", "skip", "other"])
def test_prompt_transform_on_streaming_updates_follows_its_mark(
    mocker: MockerFixture, message_type: str, update_mark: str
):
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)
    engine.input_processor = mocker.Mock()
    engine.input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.output_processors = [mocker.Mock()]

    calls = []

    def transform(prompt, sampling_params_list):
        calls.append("transform")
        return prompt

    def update_transform(prompt, sampling_params_list):
        calls.append("update_transform")
        return prompt

    if update_mark != "unmarked":
        on_streaming_updates(update_transform if update_mark == "other" else None)(transform)
    engine.prompt_transform_func = transform

    engine._build_add_request_message(
        request_id="req-stream",
        prompt={"prompt_token_ids": [1, 2, 3]},
        sampling_params_list=[params],
        final_stage_id=0,
        resumable=True,
        message_type=message_type,
    )

    # Unmarked transforms keep running on every message, as before.
    if message_type == "add_request" or update_mark == "unmarked":
        assert calls == ["transform"]
    else:
        assert calls == (["update_transform"] if update_mark == "other" else [])


_QWEN3_TTS_CHECKS = "vllm_omni.model_executor.models.qwen3_tts.prompt_checks"


def test_only_the_qwen3_tts_check_changes_its_streaming_update_transform():
    # Every other stage-0 transform keeps running itself on streaming updates.
    pipelines = [resolve_pipeline_config(key) for key in OMNI_PIPELINES]
    hooks = {
        stage.prompt_transform_func
        for pipeline in pipelines
        if pipeline is not None
        for stage in pipeline.stages
        if stage.prompt_transform_func
    }
    marked = {
        path: getattr(resolve_obj_by_qualname(path), STREAMING_UPDATE_TRANSFORM_ATTR)
        for path in hooks
        if hasattr(resolve_obj_by_qualname(path), STREAMING_UPDATE_TRANSFORM_ATTR)
    }
    assert marked == {
        f"{_QWEN3_TTS_CHECKS}.check_tts_prompt": resolve_obj_by_qualname(f"{_QWEN3_TTS_CHECKS}.check_tts_update")
    }


class _FakeStageClient:
    stage_type = "llm"
    final_output = False

    def __init__(self, input_address: str | None = None):
        if input_address is not None:
            self.client_addresses = {"input_address": input_address}


class _FakeHub:
    def __init__(self, replicas: list[ReplicaInfo]):
        self._replicas = replicas

    def get_replicas_for_stage(self, stage_id: int):
        return type(
            "ReplicaList",
            (),
            {"replicas": [rep for rep in self._replicas if rep.stage_id == stage_id]},
        )()


class _RoundRobinLB:
    def __init__(self):
        self._next = 0

    def select(self, task, replicas):  # noqa: ARG002
        idx = self._next % len(replicas)
        self._next += 1
        return idx


def _replica(input_addr: str) -> ReplicaInfo:
    return ReplicaInfo(
        input_addr=input_addr,
        output_addr=input_addr.replace("input", "output"),
        stage_id=0,
        status=ReplicaStatus.UP,
        queue_length=0,
        last_heartbeat=0.0,
        registered_at=0.0,
    )


@pytest.mark.parametrize(
    ("stage1_vllm_config", "returns_payload"),
    [
        (None, False),  # Currently this is the case for diffusion
        (SimpleNamespace(model_config=SimpleNamespace(stage_id=1, requires_full_payload_input=True)), True),
    ],
)
def test_run_request_entry_stage_returns_payload_only_for_a_full_payload_next_stage(
    mocker: MockerFixture, stage1_vllm_config: SimpleNamespace | None, returns_payload: bool
):
    """Ensure a run request's entry stage returns its payload only when the next stage takes a full payload."""
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params, params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)
    engine.stage_pools = [
        StagePool(0, [_FakeStageClient()]),
        StagePool(1, [_FakeStageClient()], stage_vllm_config=stage1_vllm_config),
    ]
    input_processor = mocker.Mock()
    input_processor.process_inputs.return_value = _make_engine_core_request()
    engine.input_processor = input_processor

    msg = engine._build_add_request_message(
        request_id="req-1",
        prompt={"prompt_token_ids": [1, 1, 1]},
        sampling_params_list=[params, params],
        final_stage_id=1,
        yield_stage_id=0,
        requested_replica_id=0,
    )

    assert returns_stage_payload(msg.prompt.additional_information) is returns_payload
    assert msg.requested_replica_id == 0


def test_build_add_request_message_scopes_mm_uuids_to_selected_stage0_replica(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.model = "test-model"
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)
    engine.stage_pools = [StagePool(0, [_FakeStageClient(), _FakeStageClient()])]

    seen_uuids: list[str] = []

    def process_inputs(**kwargs):
        prompt = kwargs["prompt"]
        seen_uuids.append(prompt["multi_modal_uuids"]["image"][0])
        return _make_engine_core_request(kwargs["request_id"])

    input_processor = mocker.Mock()
    input_processor.process_inputs.side_effect = process_inputs
    engine.input_processor = input_processor

    for request_id in ("req-1", "req-2"):
        engine._build_add_request_message(
            request_id=request_id,
            prompt={
                "prompt": "describe",
                "multi_modal_data": {"image": "same-image"},
            },
            sampling_params_list=[params],
            final_stage_id=0,
        )

    assert seen_uuids[0].startswith("stage0:rep0:")
    assert seen_uuids[1].startswith("stage0:rep1:")
    assert seen_uuids[0].removeprefix("stage0:rep0:") == seen_uuids[1].removeprefix("stage0:rep1:")


def test_explicit_replica_scopes_mm_uuids_without_frontend_reservation(mocker: MockerFixture):
    engine, seen_uuids = _two_replica_engine_recording_uuids(mocker)
    params = SamplingParams(max_tokens=8)
    pool = engine.stage_pools[0]
    select_replica = mocker.patch.object(
        pool,
        "select_replica_id",
        side_effect=AssertionError("explicit routing must not run frontend replica selection"),
    )

    msg = engine._build_add_request_message(
        request_id="req-explicit",
        prompt={"prompt": "describe", "multi_modal_data": {"image": "image-a"}},
        sampling_params_list=[params],
        final_stage_id=0,
        requested_replica_id=1,
    )

    assert msg.requested_replica_id == 1
    assert len(seen_uuids) == 1
    assert seen_uuids[0].startswith("stage0:rep1:")
    select_replica.assert_not_called()
    assert pool._requested_replica_ids == {}
    assert pool.get_bound_replica_id("req-explicit") is None


@pytest.mark.parametrize("requested_replica_id", [99, 1])
def test_invalid_explicit_replica_rejected_before_multimodal_preprocess(
    mocker: MockerFixture,
    requested_replica_id: int,
):
    engine, seen_uuids = _two_replica_engine_recording_uuids(mocker)
    params = SamplingParams(max_tokens=8)
    pool = engine.stage_pools[0]
    if requested_replica_id == 1:
        pool.mark_replica_unavailable(1)
    prompt = {"prompt": "describe", "multi_modal_data": {"image": "image-a"}}

    with pytest.raises(
        OmniClientError,
        match=rf"replica_id {requested_replica_id} does not exist or is not available",
    ):
        engine._build_add_request_message(
            request_id="req-invalid-explicit",
            prompt=prompt,
            sampling_params_list=[params],
            final_stage_id=0,
            requested_replica_id=requested_replica_id,
        )

    engine.input_processor.process_inputs.assert_not_called()
    assert seen_uuids == []
    assert "multi_modal_uuids" not in prompt
    assert pool._requested_replica_ids == {}


def _two_replica_engine_recording_uuids(mocker: MockerFixture) -> tuple[AsyncOmniEngine, list[str]]:
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.model = "test-model"
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)
    engine.stage_pools = [StagePool(0, [_FakeStageClient(), _FakeStageClient()])]

    seen_uuids: list[str] = []

    def process_inputs(**kwargs):
        seen_uuids.append(kwargs["prompt"]["multi_modal_uuids"]["image"][0])
        return _make_engine_core_request(kwargs["request_id"])

    engine.input_processor = mocker.Mock()
    engine.input_processor.process_inputs.side_effect = process_inputs
    return engine, seen_uuids


def test_mm_uuid_scoping_leaves_caller_prompt_untouched(mocker: MockerFixture):
    engine, seen_uuids = _two_replica_engine_recording_uuids(mocker)
    params = SamplingParams(max_tokens=8)
    prompt = {
        "prompt": "describe",
        "multi_modal_data": {"image": "image-a"},
        "multi_modal_uuids": {"image": ["user-uuid"]},
    }

    engine._build_add_request_message(
        request_id="req-1", prompt=prompt, sampling_params_list=[params], final_stage_id=0
    )

    assert seen_uuids == ["stage0:rep0:user-uuid"]
    assert prompt["multi_modal_uuids"] == {"image": ["user-uuid"]}


def test_mm_uuid_scoping_keys_reused_prompt_by_its_own_media(mocker: MockerFixture):
    # Callers may build each request from a dict that already went through the
    # engine. Every request must still be keyed by its own media, otherwise the
    # sender cache omits the new media and the replica serves the old one.
    engine, seen_uuids = _two_replica_engine_recording_uuids(mocker)
    params = SamplingParams(max_tokens=8)
    template = {"prompt": "describe", "multi_modal_data": {"image": "image-a"}}

    engine._build_add_request_message(
        request_id="req-0", prompt=template, sampling_params_list=[params], final_stage_id=0
    )
    for i, image in enumerate(("image-b", "image-c", "image-d"), start=1):
        prompt = dict(template)
        prompt["multi_modal_data"] = {"image": image}
        engine._build_add_request_message(
            request_id=f"req-{i}", prompt=prompt, sampling_params_list=[params], final_stage_id=0
        )

    assert "multi_modal_uuids" not in template
    # Round-robin: requests 0/2 land on replica 0, requests 1/3 on replica 1.
    assert [uuid.split(":")[1] for uuid in seen_uuids] == ["rep0", "rep1", "rep0", "rep1"]
    assert len(set(seen_uuids)) == 4
    assert all(uuid.count("stage0:") == 1 for uuid in seen_uuids)


def test_shared_mm_uuid_scoping_preserves_media_and_user_uuids(mocker: MockerFixture):
    hash_kwargs = mocker.patch("vllm.multimodal.hasher.MultiModalHasher.hash_kwargs", return_value="audio-hash")
    audio = ([0.1, 0.2], 16000)
    prompt = {
        "multi_modal_data": {"audio": audio, "image": [None, None], "video": None},
        "multi_modal_uuids": {"image": ["cached-image", None], "other": ["untouched"]},
    }

    scoped = scope_stage_replica_mm_uuids(
        prompt, stage_id=2, replica_id=3, model_id="stage-model", mm_hasher_algorithm="sha256"
    )

    hash_kwargs.assert_called_once_with("sha256", model_id="stage-model", audio=audio)
    assert scoped is not prompt
    assert scoped["multi_modal_data"] is prompt["multi_modal_data"]
    assert scoped["multi_modal_uuids"] == {
        "audio": ["stage2:rep3:audio-hash"],
        "image": ["stage2:rep3:cached-image", None],
        "other": ["untouched"],
    }
    assert prompt["multi_modal_uuids"] == {"image": ["cached-image", None], "other": ["untouched"]}


def test_shared_mm_uuid_scoping_reuses_cache_only_within_one_receiver(mocker: MockerFixture):
    mocker.patch("vllm.multimodal.hasher.MultiModalHasher.hash_kwargs", return_value="same-media")
    prompt = {"multi_modal_data": {"audio": "same-audio"}}
    sender_cache: set[str] = set()
    cache_hits = []
    for stage_id, replica_id in [(0, 0), (0, 1), (0, 0), (1, 0)]:
        scoped = scope_stage_replica_mm_uuids(
            prompt, stage_id=stage_id, replica_id=replica_id, model_id="model", mm_hasher_algorithm="blake3"
        )
        key = scoped["multi_modal_uuids"]["audio"][0]
        cache_hits.append(key in sender_cache)
        sender_cache.add(key)

    assert cache_hits == [False, False, True, False]
    assert "multi_modal_uuids" not in prompt


@pytest.mark.parametrize(
    "prompt", ["plain text", {}, {"multi_modal_data": {}}, {"multi_modal_data": {"image": "image"}}]
)
def test_async_mm_uuid_wrapper_delegates_all_prompts(mocker: MockerFixture, prompt):
    engine = object.__new__(AsyncOmniEngine)
    engine.model = "engine-model"
    helper = mocker.patch("vllm_omni.engine.async_omni_engine.scope_stage_replica_mm_uuids")
    mocker.patch.object(engine, "_resolve_mm_hasher_algorithm", return_value="sha256")

    scoped = engine._ensure_stage_replica_mm_uuids(prompt, stage_id=0, replica_id=1)

    assert scoped is helper.return_value
    helper.assert_called_once_with(
        prompt, stage_id=0, replica_id=1, model_id="engine-model", mm_hasher_algorithm="sha256"
    )


def test_async_mm_uuid_wrapper_preserves_stage0_hash_config(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine.model = "engine-model"
    engine.stage_vllm_configs = [
        SimpleNamespace(model_config=SimpleNamespace(multimodal_config=SimpleNamespace(mm_hasher_algorithm="sha256")))
    ]
    hash_kwargs = mocker.patch("vllm.multimodal.hasher.MultiModalHasher.hash_kwargs", return_value="image-hash")

    scoped = engine._ensure_stage_replica_mm_uuids({"multi_modal_data": {"image": "image"}}, stage_id=0, replica_id=1)

    hash_kwargs.assert_called_once_with("sha256", model_id="engine-model", image="image")
    assert scoped["multi_modal_uuids"] == {"image": ["stage0:rep1:image-hash"]}


@pytest.mark.asyncio
async def test_build_add_request_message_scopes_mm_uuids_to_distributed_stage0_replica(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.model = "test-model"
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)

    addr0 = "tcp://host-a:1000/input"
    addr1 = "tcp://host-b:1000/input"
    stage_pool = StagePool(0, [_FakeStageClient(addr0), _FakeStageClient(addr1)])
    stage_pool.attach_hub(_FakeHub([_replica(addr0), _replica(addr1)]))
    stage_pool.attach_load_balancer(_RoundRobinLB())
    engine.stage_pools = [stage_pool]

    seen_uuids: list[str] = []

    def process_inputs(**kwargs):
        prompt = kwargs["prompt"]
        seen_uuids.append(prompt["multi_modal_uuids"]["image"][0])
        return _make_engine_core_request(kwargs["request_id"])

    input_processor = mocker.Mock()
    input_processor.process_inputs.side_effect = process_inputs
    engine.input_processor = input_processor

    for request_id in ("req-1", "req-2"):
        engine._build_add_request_message(
            request_id=request_id,
            prompt={
                "prompt": "describe",
                "multi_modal_data": {"image": "same-image"},
            },
            sampling_params_list=[params],
            final_stage_id=0,
        )

    assert seen_uuids[0].startswith("stage0:rep0:")
    assert seen_uuids[1].startswith("stage0:rep1:")
    assert stage_pool.get_bound_replica_id("req-1") == 0
    assert stage_pool.get_bound_replica_id("req-2") == 1
    assert await stage_pool.pick("req-1") == 0
    assert await stage_pool.pick("req-2") == 1

    # Replica 0 leaves the hub after req-1's keys were scoped to it: a submit pinned to
    # those keys fails instead of sending them to replica 1, while routing moves on.
    stage_pool.attach_hub(_FakeHub([_replica(addr1)]))
    with pytest.raises(StageUnavailableError):
        await stage_pool.submit_initial(
            "req-1", mocker.Mock(sampling_params_list=[params]), _make_engine_core_request(), expected_replica_id=0
        )
    assert stage_pool.get_bound_replica_id("req-1") is None
    assert await stage_pool.pick("req-1") == 1


def test_build_add_request_message_skips_distributed_mm_scope_when_no_replica(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.model = "test-model"
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)

    addr0 = "tcp://host-a:1000/input"
    addr1 = "tcp://host-b:1000/input"
    stage_pool = StagePool(0, [_FakeStageClient(addr0), _FakeStageClient(addr1)])
    stage_pool.attach_hub(_FakeHub([]))
    stage_pool.attach_load_balancer(_RoundRobinLB())
    engine.stage_pools = [stage_pool]

    seen_prompt: dict | None = None

    def process_inputs(**kwargs):
        nonlocal seen_prompt
        seen_prompt = kwargs["prompt"]
        return _make_engine_core_request(kwargs["request_id"])

    input_processor = mocker.Mock()
    input_processor.process_inputs.side_effect = process_inputs
    engine.input_processor = input_processor

    engine._build_add_request_message(
        request_id="req-no-replica",
        prompt={
            "prompt": "describe",
            "multi_modal_data": {"image": "same-image"},
        },
        sampling_params_list=[params],
        final_stage_id=0,
    )

    assert seen_prompt is not None
    assert "multi_modal_uuids" not in seen_prompt
    assert stage_pool.get_bound_replica_id("req-no-replica") is None


def test_stage_pool_replica_count_falls_back_to_clients():
    class PoolWithoutLiveNumReplicas:
        clients = [object(), None, object()]

    assert AsyncOmniEngine._stage_pool_replica_count(PoolWithoutLiveNumReplicas()) == 2


def test_stage_pool_is_distributed_falls_back_to_hub():
    class PoolWithoutIsDistributed:
        _hub = object()

    assert AsyncOmniEngine._stage_pool_is_distributed(PoolWithoutIsDistributed()) is True


def test_build_add_request_message_releases_preselected_replica_on_preprocess_error(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._pd_pair = None
    params = SamplingParams(max_tokens=8)
    engine.model = "test-model"
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("generate",)
    stage_pool = StagePool(0, [_FakeStageClient(), _FakeStageClient()])
    engine.stage_pools = [stage_pool]

    input_processor = mocker.Mock()
    input_processor.process_inputs.side_effect = RuntimeError("boom")
    engine.input_processor = input_processor

    with pytest.raises(RuntimeError, match="boom"):
        engine._build_add_request_message(
            request_id="req-error",
            prompt={
                "prompt": "describe",
                "multi_modal_data": {"image": "same-image"},
            },
            sampling_params_list=[params],
            final_stage_id=0,
        )

    assert stage_pool.get_bound_replica_id("req-error") is None


def test_cfg_companion_build_failure_admits_nothing(mocker: MockerFixture):
    """A guided request is all-or-nothing.

    Admitting the parent before its companion is built leaves an orphan: a
    model whose guidance is mandatory never completes the pair, so the request
    holds scheduler and KV capacity for the scheduler's whole hold budget and
    then produces no audio. The build has to raise before anything is enqueued.
    """
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    engine.prompt_expand_func = mocker.Mock(side_effect=ValueError("cannot build the null twin"))
    engine.supported_tasks = ("generate",)
    engine.input_processor = mocker.Mock()
    engine.request_queue = mocker.Mock()

    with pytest.raises(ValueError, match="null twin"):
        engine._build_cfg_companions(
            parent_id="req",
            original_prompt={"prompt": "positive"},
            stage0_params=params,
            sampling_params_list=[params],
        )

    engine.request_queue.sync_q.put.assert_not_called()


def test_cfg_companion_processing_failure_admits_nothing(mocker: MockerFixture):
    """The same holds when expansion succeeds but input processing does not."""
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    engine.prompt_expand_func = lambda *_args: [
        ExpandedPrompt(
            prompt={"prompt": "negative"},
            role="cfg_text",
            request_id_suffix="__cfg_text",
        )
    ]
    engine.supported_tasks = ("generate",)
    engine.input_processor = mocker.Mock()
    engine.input_processor.process_inputs.side_effect = RuntimeError("tokenizer rejected the prompt")
    engine.request_queue = mocker.Mock()

    with pytest.raises(RuntimeError, match="tokenizer rejected"):
        engine._build_cfg_companions(
            parent_id="req",
            original_prompt={"prompt": "positive"},
            stage0_params=params,
            sampling_params_list=[params],
        )

    engine.request_queue.sync_q.put.assert_not_called()


def test_cfg_companion_build_returns_messages_without_enqueueing(mocker: MockerFixture):
    """Construction and admission are separate steps."""
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    engine.prompt_expand_func = lambda *_args: [
        ExpandedPrompt(
            prompt={"prompt": "negative"},
            role="cfg_text",
            request_id_suffix="__cfg_text",
        )
    ]
    engine.supported_tasks = ("generate",)
    engine.input_processor = mocker.Mock()
    engine.input_processor.process_inputs.return_value = _make_engine_core_request("req__cfg_text")
    engine.request_queue = mocker.Mock()

    companions = engine._build_cfg_companions(
        parent_id="req",
        original_prompt={"prompt": "positive"},
        stage0_params=params,
        sampling_params_list=[params],
    )

    assert len(companions) == 1
    assert companions[0].companion_id == "req__cfg_text"
    assert companions[0].parent_id == "req"
    engine.request_queue.sync_q.put.assert_not_called()


def test_add_request_announces_cfg_companions_with_parent(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    parent = StageSubmissionMessage(
        type="add_request",
        request_id="req",
        prompt=_make_engine_core_request("req"),
        original_prompt={"prompt": "positive"},
        output_prompt_text=None,
        sampling_params_list=[SamplingParams(max_tokens=8)],
        final_stage_id=1,
        preprocess_ms=0,
        request_timestamp=0,
        enqueue_ts=0,
    )
    companion = AddCompanionRequestMessage(
        companion_id="req__cfg_text",
        parent_id="req",
        role="cfg_text",
        prompt=_make_engine_core_request("req__cfg_text"),
        companion_prompt_text=None,
        sampling_params_list=parent.sampling_params_list,
    )
    engine.prompt_expand_func = object()
    engine.request_queue = mocker.Mock()
    mocker.patch.object(engine, "_build_add_request_message", return_value=parent)
    mocker.patch.object(engine, "_build_cfg_companions", return_value=[companion])

    engine.add_request("req", {"prompt": "positive"}, final_stage_id=1)

    queued = [call.args[0] for call in engine.request_queue.sync_q.put.call_args_list]
    assert queued == [parent, companion]
    assert parent.cfg_companion_ids == {"cfg_text": "req__cfg_text"}


def test_cfg_expansion_returning_nothing_is_not_an_error(mocker: MockerFixture):
    """An unguided request expands to no companions and admits normally."""
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    engine.prompt_expand_func = lambda *_args: []
    engine.supported_tasks = ("generate",)
    engine.input_processor = mocker.Mock()
    engine.request_queue = mocker.Mock()

    assert (
        engine._build_cfg_companions(
            parent_id="req",
            original_prompt={"prompt": "positive"},
            stage0_params=params,
            sampling_params_list=[params],
        )
        == []
    )
    engine.request_queue.sync_q.put.assert_not_called()


def test_input_processor_preserves_request_id(tmp_path: Path):
    """Ensure stage requests keep the orchestrator request id; this ensures that requests
    going through paths hitting vLLM's process_inputs, e.g., _build_next_stage_request,
    don't change the request ID, which is important for keeping the orchestrator and engine
    request IDs aligned.
    """
    req_id = "req-1"
    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    vllm_config = VllmConfig(model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True))
    processor = InputProcessor(vllm_config, renderer_from_config(vllm_config))
    request = processor.process_inputs(
        req_id,
        tokens_input([1, 2, 3]),
        SamplingParams(max_tokens=1),
        ("generate",),
    )

    assert request.request_id == req_id
