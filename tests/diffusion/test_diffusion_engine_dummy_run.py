# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_omni.diffusion import io_support
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest
from vllm_omni.diffusion.models.helios.pipeline_helios import HeliosPipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("model_class_name", ["DreamZeroPipeline", "LingBotWorldCausalDMDPipeline"])
def test_observation_conditioned_startup_skips_generic_warmup(model_class_name: str) -> None:
    """Observation-conditioned pipelines must not receive generic text requests."""
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig.__new__(OmniDiffusionConfig)
    engine.od_config.model_class_name = model_class_name
    engine.od_config.diffusion_load_format = "default"
    engine.add_req_and_wait_for_response = Mock(side_effect=AssertionError("generic text warmup submitted"))
    engine.collective_rpc = Mock()
    engine.close = Mock()

    engine.run_startup_warmup()

    engine.add_req_and_wait_for_response.assert_not_called()
    engine.collective_rpc.assert_not_called()
    engine.close.assert_not_called()


@pytest.mark.parametrize("step_execution", [False, True])
def test_dummy_run_uses_enough_steps_for_execution_mode(
    monkeypatch: pytest.MonkeyPatch,
    step_execution: bool,
) -> None:
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine.od_config = type(
        "Config",
        (),
        {"model_class_name": "mock_model", "diffusion_load_format": "default"},
    )()
    engine.step_execution = step_execution
    engine.pre_process_func = None
    captured_requests = []

    monkeypatch.setattr(
        "vllm_omni.diffusion.diffusion_engine.supports_multimodal_input",
        lambda od_config: (False, False),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.diffusion_engine.get_dummy_run_num_frames",
        lambda model_class_name, supports_audio_input: 1,
    )

    def run_request(request):
        captured_requests.append(request)
        return type("Output", (), {"error": None})()

    engine.add_req_and_wait_for_response = run_request

    engine._dummy_run()

    assert len(captured_requests) == 1
    assert captured_requests[0].sampling_params.num_inference_steps == 2


def test_startup_runs_vae_warmup_after_generic_dummy():
    events = []
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig.__new__(OmniDiffusionConfig)
    engine.od_config.additional_config = {"helios_vae_warmup_profiles": [{"height": 384, "width": 640}]}
    engine._dummy_run = lambda: events.append("dummy_run")
    engine.collective_rpc = Mock(side_effect=lambda method: events.append("vae_warmup"))
    engine.close = Mock()

    engine.run_startup_warmup()

    assert events == ["dummy_run", "vae_warmup"]
    engine.collective_rpc.assert_called_once_with(method="run_helios_vae_warmup")
    engine.close.assert_not_called()


@pytest.mark.parametrize(
    "additional_config",
    [
        pytest.param({}, id="missing"),
        pytest.param({"helios_vae_warmup_profiles": None}, id="none"),
        pytest.param({"helios_vae_warmup_profiles": []}, id="empty-list"),
        pytest.param({"helios_vae_warmup_profiles": ()}, id="empty-tuple"),
    ],
)
def test_startup_skips_vae_warmup_when_profiles_are_disabled(additional_config: dict[str, object], mocker) -> None:
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig.__new__(OmniDiffusionConfig)
    engine.od_config.additional_config = additional_config
    engine._dummy_run = mocker.Mock()
    engine.collective_rpc = mocker.Mock()
    engine.close = mocker.Mock()

    engine.run_startup_warmup()

    engine._dummy_run.assert_called_once_with()
    engine.collective_rpc.assert_not_called()
    engine.close.assert_not_called()


@pytest.mark.parametrize(
    "profiles",
    [
        pytest.param({}, id="empty-mapping"),
        pytest.param("", id="empty-string"),
        pytest.param(b"", id="empty-bytes"),
        pytest.param(False, id="false"),
        pytest.param(0, id="zero"),
        pytest.param("384x640", id="string"),
    ],
)
def test_startup_malformed_profiles_reach_pipeline_validation(profiles: object, mocker) -> None:
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig.__new__(OmniDiffusionConfig)
    engine.od_config.additional_config = {"helios_vae_warmup_profiles": profiles}
    engine._dummy_run = mocker.Mock()
    engine.close = mocker.Mock()
    runner = object.__new__(DiffusionModelRunner)
    runner.od_config = engine.od_config
    runner.pipeline = object.__new__(HeliosPipeline)

    def run_warmup(method: str) -> None:
        assert method == "run_helios_vae_warmup"
        runner.run_helios_vae_warmup()

    engine.collective_rpc = mocker.Mock(side_effect=run_warmup)

    with pytest.raises(TypeError, match="helios_vae_warmup_profiles must be a sequence of profile mappings"):
        engine.run_startup_warmup()

    engine._dummy_run.assert_called_once_with()
    engine.collective_rpc.assert_called_once_with(method="run_helios_vae_warmup")
    engine.close.assert_called_once_with()


def test_startup_skips_vae_warmup_when_generic_dummy_fails():
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig.__new__(OmniDiffusionConfig)
    engine.od_config.additional_config = {"helios_vae_warmup_profiles": [{"height": 384, "width": 640}]}
    engine._dummy_run = Mock(side_effect=RuntimeError("dummy failed"))
    engine.collective_rpc = Mock()
    engine.close = Mock()

    with pytest.raises(RuntimeError, match="dummy failed"):
        engine.run_startup_warmup()

    engine.collective_rpc.assert_not_called()
    engine.close.assert_called_once_with()


def test_startup_closes_engine_when_vae_warmup_fails():
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig.__new__(OmniDiffusionConfig)
    engine.od_config.additional_config = {"helios_vae_warmup_profiles": [{"height": 384, "width": 640}]}
    engine._dummy_run = Mock()
    engine.collective_rpc = Mock(side_effect=RuntimeError("vae warmup failed"))
    engine.close = Mock()

    with pytest.raises(RuntimeError, match="vae warmup failed"):
        engine.run_startup_warmup()

    engine._dummy_run.assert_called_once_with()
    engine.collective_rpc.assert_called_once_with(method="run_helios_vae_warmup")
    engine.close.assert_called_once_with()


def test_allgather_startup_runs_broadcast_dummy_request() -> None:
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
        parallel_config=SimpleNamespace(data_parallel_size=2, sequence_parallel_size=1),
    )
    engine._dummy_run = Mock()
    engine.collective_rpc = Mock()

    engine.run_startup_warmup()

    engine._dummy_run.assert_called_once_with()
    engine.collective_rpc.assert_not_called()


def test_dummy_run_num_frames_uses_explicit_model_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    class JointAudioVideoModel:
        dummy_run_num_frames = 2

    monkeypatch.setattr(
        io_support.DiffusionModelRegistry,
        "_try_load_model_cls",
        lambda model_class_name: JointAudioVideoModel,
    )

    assert io_support.get_dummy_run_num_frames("joint_audio_video", supports_audio_input=False) == 2


def test_dummy_run_num_frames_keeps_audio_output_default(monkeypatch: pytest.MonkeyPatch) -> None:
    class AudioOutputModel:
        support_audio_output = True

    monkeypatch.setattr(
        io_support.DiffusionModelRegistry,
        "_try_load_model_cls",
        lambda model_class_name: AudioOutputModel,
    )

    assert io_support.get_dummy_run_num_frames("audio_output", supports_audio_input=False) == 2


def test_dummy_run_num_frames_defaults_to_single_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    class VideoOnlyModel:
        pass

    monkeypatch.setattr(
        io_support.DiffusionModelRegistry,
        "_try_load_model_cls",
        lambda model_class_name: VideoOnlyModel,
    )

    assert io_support.get_dummy_run_num_frames("video_only", supports_audio_input=False) == 1


def test_dummy_run_num_frames_uses_audio_input_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        io_support.DiffusionModelRegistry,
        "_try_load_model_cls",
        lambda model_class_name: None,
    )

    assert io_support.get_dummy_run_num_frames("unknown", supports_audio_input=True) == 2


def test_dummy_run_image_count_resolves_hunyuan_architecture_alias() -> None:
    assert io_support.get_dummy_run_num_image_inputs("HunyuanImage3ForCausalMM") == 3
    assert io_support.get_dummy_run_num_image_inputs("unknown") == 1


def test_dense_mode_does_not_build_kv_profile_request() -> None:
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY)
    engine._make_dummy_request = Mock(side_effect=AssertionError("dense mode must not profile"))

    assert engine._prepare_diffusion_kv_profile_requests() is None
    engine._make_dummy_request.assert_not_called()


def test_explicit_profile_frames_preserve_warmup_skip(monkeypatch):
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig.__new__(OmniDiffusionConfig)
    engine.od_config.model_class_name = "HunyuanImage3ForCausalMM"
    monkeypatch.setattr("vllm_omni.diffusion.diffusion_engine.supports_multimodal_input", lambda _: (True, False))
    monkeypatch.setattr("vllm_omni.diffusion.diffusion_engine.image_color_format", lambda _: "RGB")
    monkeypatch.setattr("vllm_omni.diffusion.diffusion_engine.get_dummy_run_num_frames", lambda *_: 0)
    kwargs = dict(height=1024, width=1024, guidance_scale=5.0, num_image_inputs=3)

    assert engine._make_dummy_request(**kwargs) is None
    request = engine._make_dummy_request(**kwargs, num_frames=1)

    assert request is not None
    assert request.sampling_params.num_frames == 1
    assert request.sampling_params.num_inference_steps == 1
    assert len(request.prompt["multi_modal_data"]["image"]) == 3


def test_dummy_request_disables_attention_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Warmup and KV-profile requests run a fixed short step count, so they opt out of the service schedule."""
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig.__new__(OmniDiffusionConfig)
    engine.od_config.model_class_name = "mock_model"
    monkeypatch.setattr("vllm_omni.diffusion.diffusion_engine.supports_multimodal_input", lambda _: (False, False))

    request = engine._make_dummy_request(height=64, width=64, guidance_scale=1.0, num_frames=1)

    assert request is not None
    assert request.sampling_params.attention_schedule == ()
    assert request.sampling_params.attention_sigma_schedule == ()


@pytest.mark.parametrize(
    ("execution_mode", "uses_dlo_dp", "max_num_seqs", "expected_profile_requests"),
    [
        (DiffusionExecutionMode.STEP_BATCH, False, 2, 2),
        (DiffusionExecutionMode.REQUEST_BATCH, True, 4, 1),
        (DiffusionExecutionMode.STEP_BATCH, True, 3, 3),
    ],
)
def test_paged_kv_profile_requests_match_per_rank_batch(
    execution_mode: DiffusionExecutionMode,
    uses_dlo_dp: bool,
    max_num_seqs: int,
    expected_profile_requests: int,
) -> None:
    engine = object.__new__(DiffusionEngine)
    engine.execution_mode = execution_mode
    engine.od_config = SimpleNamespace(
        diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER,
        model_class_name="HunyuanImage3ForCausalMM",
        max_num_seqs=max_num_seqs,
        parallel_config=SimpleNamespace(data_parallel_size=max_num_seqs if uses_dlo_dp else 1),
        enable_distributed_layerwise_offload=uses_dlo_dp,
        dlo_use_allgather=True,
    )
    request = OmniDiffusionRequest(
        prompt="profile",
        request_id="profile-request",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
    )
    engine._make_dummy_request = Mock(return_value=request)
    prepared_layout = object()
    scheduler_kv_state = (
        DiffusionKVRequest(
            "profile-request/diffusion-kv/0",
            sequence_id=0,
            prefix_len=3,
            target_len=8,
            seq_len=12,
        ),
        DiffusionKVRequest(
            "profile-request/diffusion-kv/1",
            sequence_id=1,
            prefix_len=4,
            target_len=8,
            seq_len=13,
        ),
    )

    def preprocess(req: OmniDiffusionRequest) -> OmniDiffusionRequest:
        req.prepared_layout = prepared_layout
        req.diffusion_kv_requests = scheduler_kv_state
        return req

    engine._prepare_request_for_admission = Mock(side_effect=preprocess)

    result = engine._prepare_diffusion_kv_profile_requests()

    assert result is not None
    assert len(result) == expected_profile_requests
    assert len({profile_request.request_id for profile_request in result}) == expected_profile_requests
    assert all(profile_request.is_dummy_run() for profile_request in result)
    assert all(profile_request.prepared_layout is prepared_layout for profile_request in result)
    assert all(profile_request.diffusion_kv_requests is None for profile_request in result)
    assert len({id(profile_request.sampling_params) for profile_request in result}) == expected_profile_requests
    assert engine._diffusion_kv_profile_limits == (2, 13, 8)
    assert len(result) * engine._diffusion_kv_profile_limits[0] == expected_profile_requests * 2
    engine._make_dummy_request.assert_called_once_with(
        height=1024,
        width=1024,
        guidance_scale=5.0,
        num_image_inputs=3,
        num_frames=1,
    )
    engine._prepare_request_for_admission.assert_called_once_with(request)


@pytest.mark.parametrize(
    ("num_sequences", "seq_len", "target_len"),
    [
        (3, 16, 8),
        (1, 17, 8),
        (1, 16, 9),
    ],
)
def test_paged_kv_admission_rejects_shape_beyond_profile_envelope(
    num_sequences: int,
    seq_len: int,
    target_len: int,
) -> None:
    engine = object.__new__(DiffusionEngine)
    engine._diffusion_kv_profile_limits = (2, 16, 8)
    engine.pre_process_func = lambda request: request
    request = OmniDiffusionRequest(
        prompt="too large",
        request_id="too-large",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
        diffusion_kv_requests=tuple(
            DiffusionKVRequest(
                f"too-large/diffusion-kv/{sequence_id}",
                sequence_id=sequence_id,
                prefix_len=0,
                target_len=target_len,
                seq_len=seq_len,
            )
            for sequence_id in range(num_sequences)
        ),
    )

    with pytest.raises(ValueError, match="exceeds the startup memory-profile envelope"):
        engine._prepare_request_for_admission(request)


def test_paged_kv_admission_accepts_shape_at_profile_envelope() -> None:
    engine = object.__new__(DiffusionEngine)
    engine._diffusion_kv_profile_limits = (2, 16, 8)
    engine.pre_process_func = lambda request: request
    request = OmniDiffusionRequest(
        prompt="fits",
        request_id="fits",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
        diffusion_kv_requests=tuple(
            DiffusionKVRequest(
                f"fits/diffusion-kv/{sequence_id}",
                sequence_id=sequence_id,
                prefix_len=8,
                target_len=8,
                seq_len=16,
            )
            for sequence_id in range(2)
        ),
    )

    assert engine._prepare_request_for_admission(request) is request


def test_strategy_dummy_run_explicitly_warms_all_layouts():
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(diffusion_attention_config=SimpleNamespace(strategy=object()))
    request = object()
    engine._make_dummy_request = Mock(return_value=request)
    engine.warmup_attention_strategy = Mock()
    engine._dummy_run()
    engine.warmup_attention_strategy.assert_called_once_with([request])
    assert engine._make_dummy_request.call_args.kwargs["num_inference_steps"] == 2


@pytest.mark.parametrize("failure", [None, "kernel failed"])
def test_explicit_strategy_warmup_restores_serving_policy(failure):
    engine = object.__new__(DiffusionEngine)
    events = []
    status = [{"transformer": {"layouts_exercised": ("dense", "sparse")}}]

    def rpc(*, method, args):
        assert method == "attention_strategy_warmup"
        events.append(args[0])
        return status

    engine.collective_rpc = rpc
    engine.add_req_and_wait_for_response = Mock(return_value=SimpleNamespace(error=failure))
    if failure:
        with pytest.raises(RuntimeError, match="kernel failed"):
            engine.warmup_attention_strategy([object()])
    else:
        assert engine.warmup_attention_strategy([object()]) == status
    assert events == [True, False]


def test_startup_warmup_skip_env_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(diffusion_attention_config=None, additional_config={})
    engine._dummy_run = Mock()
    engine.collective_rpc = Mock()
    engine.close = Mock()
    monkeypatch.setenv("VLLM_OMNI_SKIP_STARTUP_WARMUP", "1")

    engine.run_startup_warmup()

    engine._dummy_run.assert_not_called()
    engine.collective_rpc.assert_not_called()
    engine.close.assert_not_called()


@pytest.mark.parametrize("value", [None, "", "0", "false", "no", "off", "maybe"])
def test_startup_warmup_runs_dummy_unless_opted_in(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(diffusion_attention_config=None, additional_config={})
    engine._dummy_run = Mock()
    engine.collective_rpc = Mock()
    engine.close = Mock()
    if value is None:
        monkeypatch.delenv("VLLM_OMNI_SKIP_STARTUP_WARMUP", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_SKIP_STARTUP_WARMUP", value)

    engine.run_startup_warmup()

    engine._dummy_run.assert_called_once_with()
    engine.collective_rpc.assert_not_called()
    engine.close.assert_not_called()


def test_startup_warmup_skip_rejects_attention_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(
        diffusion_attention_config=SimpleNamespace(strategy=object()),
        additional_config={},
    )
    engine._dummy_run = Mock()
    engine.collective_rpc = Mock()
    engine.close = Mock()
    monkeypatch.setenv("VLLM_OMNI_SKIP_STARTUP_WARMUP", "1")

    with pytest.raises(ValueError, match="VLLM_OMNI_SKIP_STARTUP_WARMUP"):
        engine.run_startup_warmup()

    engine._dummy_run.assert_not_called()
    engine.collective_rpc.assert_not_called()
    engine.close.assert_called_once_with()


def test_startup_warmup_with_attention_strategy_warms_without_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(
        diffusion_attention_config=SimpleNamespace(strategy=object()),
        additional_config={},
    )
    engine._dummy_run = Mock()
    engine.collective_rpc = Mock()
    engine.close = Mock()
    monkeypatch.delenv("VLLM_OMNI_SKIP_STARTUP_WARMUP", raising=False)

    engine.run_startup_warmup()

    engine._dummy_run.assert_called_once_with()
    engine.collective_rpc.assert_not_called()
    engine.close.assert_not_called()
