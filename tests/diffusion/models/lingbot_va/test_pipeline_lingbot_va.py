# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from tests.diffusion.models.lingbot_va.fakes import FakeLingBotBackend, camera_observation, native_actions
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.models.lingbot_va.actions import native_actions_to_openpi
from vllm_omni.diffusion.models.lingbot_va.pipeline_lingbot_va import (
    REQUIRED_POLICY_SERVER_CONFIG,
    LingBotVAPipeline,
)
from vllm_omni.diffusion.models.lingbot_va.session import LingBotSlotPhase
from vllm_omni.diffusion.registry import resolve_diffusion_pipeline_cls
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.entrypoints.openpi.action_contract import validate_action_config, validate_action_output
from vllm_omni.entrypoints.openpi.serving import PolicyServerConfig, ServingRealtimeRobotOpenPI
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SESSION = "openpi-test:task-0"
PROMPT = "put both the alphabet soup and the tomato sauce in the basket"


def _handshake() -> dict[str, object]:
    return copy.deepcopy(REQUIRED_POLICY_SERVER_CONFIG)


def _od_config(handshake: object = "default", extra: dict[str, object] | None = None) -> SimpleNamespace:
    model_config: dict[str, object] = {}
    if handshake == "default":
        model_config["policy_server_config"] = _handshake()
    elif handshake is not None:
        model_config["policy_server_config"] = handshake
    if extra:
        model_config.update(extra)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(world_size=1),
        model="/models/lingbot-va",
        dtype="bfloat16",
        model_config=model_config,
    )


def _pipeline(handshake: object = "default") -> tuple[LingBotVAPipeline, FakeLingBotBackend]:
    backend = FakeLingBotBackend()
    pipeline = LingBotVAPipeline(od_config=_od_config(handshake), backend=backend)
    return pipeline, backend


def _request(extra_args: dict[str, object] | None, *, request_id: str = "req-1", seed: int | None = None):
    params = OmniDiffusionSamplingParams()
    params.extra_args = dict(extra_args) if extra_args is not None else None
    if seed is not None:
        params.seed = seed
    request = OmniDiffusionRequest(prompt=PROMPT, sampling_params=params, request_id=request_id)
    return DiffusionRequestBatch([request])


def _reset_obs() -> dict[str, object]:
    return {**camera_observation(), "prompt": PROMPT, "session_id": SESSION}


def _feedback_obs(wire_actions: np.ndarray) -> dict[str, object]:
    return {
        "key_frames": [camera_observation(i, i + 1) for i in range(12)],
        "state": wire_actions,
        "prompt": PROMPT,
        "session_id": SESSION,
    }


def test_registry_and_metadata_expose_pipeline() -> None:
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES

    od_config = SimpleNamespace(
        custom_pipeline_args=None,
        diffusion_load_format="default",
        model_class_name="LingBotVAPipeline",
    )
    assert resolve_diffusion_pipeline_cls(od_config) is LingBotVAPipeline
    metadata = get_diffusion_model_metadata("LingBotVAPipeline")
    assert metadata.final_output_type == "actions"
    pipeline_config = OMNI_PIPELINES["lingbot_va"]
    assert pipeline_config.model_arch == "LingBotVAPipeline"
    assert pipeline_config.stages[0].final_output_type == "actions"
    assert pipeline_config.stages[0].final_output is True


def test_framework_weight_loader_hook_keeps_checkpoint_owned_by_backend() -> None:
    pipeline, backend = _pipeline()
    assert pipeline.load_weights(iter(())) is None
    assert pipeline.load_weights([("ignored.weight", object())]) is None
    assert backend.ops == []


def test_forward_reset_then_feedback_matches_native_actions() -> None:
    pipeline, backend = _pipeline()

    first_output = pipeline.forward(
        _request(
            {"session_id": SESSION, "reset": True, "robot_obs": _reset_obs()},
            request_id="req-1",
            seed=100,
        )
    )
    first_wire = first_output.output["actions"]

    assert first_output.error is None
    assert first_wire.shape == (16, 7)
    assert first_wire.dtype == np.float32
    assert np.array_equal(first_wire, native_actions_to_openpi(native_actions()))
    assert backend.ops[0] == {"op": "reset", "prompt": PROMPT, "seed": 100}

    second_output = pipeline.forward(
        _request(
            {"session_id": SESSION, "reset": False, "robot_obs": _feedback_obs(first_wire)},
            request_id="req-2",
            seed=999,
        )
    )
    second_wire = second_output.output["actions"]

    assert second_output.error is None
    assert np.array_equal(second_wire, native_actions_to_openpi(native_actions(1000)))
    assert [op["op"] for op in backend.ops] == ["reset", "infer", "update", "infer"]
    state = backend.ops[2]["state"]
    assert isinstance(state, np.ndarray)
    assert state.shape == (7, 4, 4)
    assert np.array_equal(state, native_actions())


def test_forward_diagnostics_include_native_chunk() -> None:
    pipeline, _ = _pipeline()
    output = pipeline.forward(
        _request(
            {
                "session_id": SESSION,
                "reset": True,
                "robot_obs": _reset_obs(),
                "return_diagnostics": True,
            },
            seed=100,
        )
    )
    diagnostics = output.output["trajectory"]
    assert diagnostics["session_id"] == SESSION
    assert diagnostics["generation"] == 1
    assert diagnostics["chunk_index"] == 0
    assert diagnostics["context_updated"] is False
    assert np.array_equal(diagnostics["native_actions"], native_actions())


def test_forward_dummy_run_returns_valid_shape_without_backend_work() -> None:
    pipeline, backend = _pipeline()
    output = pipeline.forward(_request(None, request_id=DUMMY_DIFFUSION_REQUEST_ID))

    assert output.output["actions"].shape == (16, 7)
    assert output.output["actions"].dtype == np.float32
    assert not output.output["actions"].any()
    assert backend.ops == []


@pytest.mark.parametrize(
    ("flag", "match"),
    [
        ("return_video", "video output"),
        ("output_video", "video output"),
        ("logprobs", "log-prob output"),
        ("log_probs", "log-prob output"),
        ("return_logprobs", "log-prob output"),
        ("return_log_probs", "log-prob output"),
        ("live_weight_update", "live weight update"),
        ("weight_update", "live weight update"),
        ("update_weights", "live weight update"),
    ],
)
@pytest.mark.parametrize("source", ["robot_obs", "extra_args"])
def test_pipeline_rejects_unsupported_mode_flags_before_native_work(flag: str, match: str, source: str) -> None:
    pipeline, backend = _pipeline()
    obs = _reset_obs()
    extra = {"session_id": SESSION, "reset": True, "robot_obs": obs}
    if source == "robot_obs":
        obs[flag] = True
    else:
        extra[flag] = True
    with pytest.raises(ValueError, match=match):
        pipeline.forward(_request(extra, seed=100))
    assert backend.ops == []
    assert pipeline._adapter.snapshot().phase is LingBotSlotPhase.EMPTY


@pytest.mark.parametrize(
    "field",
    ["return_frames", "return_trajectory_decoded", "return_trajectory_latents"],
)
def test_pipeline_rejects_unsupported_video_sampling_fields(field: str) -> None:
    pipeline, backend = _pipeline()
    batch = _request({"session_id": SESSION, "reset": True, "robot_obs": _reset_obs()}, seed=100)
    setattr(batch.sampling_params, field, True)
    with pytest.raises(ValueError, match="video output"):
        pipeline.forward(batch)
    assert backend.ops == []
    assert pipeline._adapter.snapshot().phase is LingBotSlotPhase.EMPTY


def test_unsupported_mode_rejection_does_not_mutate_existing_session() -> None:
    pipeline, backend = _pipeline()
    first = pipeline.forward(_request({"session_id": SESSION, "reset": True, "robot_obs": _reset_obs()}, seed=100))
    snapshot = pipeline._adapter.snapshot()
    ops = list(backend.ops)
    obs = _feedback_obs(first.output["actions"])
    obs["return_video"] = True
    with pytest.raises(ValueError, match="video output"):
        pipeline.forward(_request({"session_id": SESSION, "reset": False, "robot_obs": obs}))
    assert pipeline._adapter.snapshot() == snapshot
    assert backend.ops == ops
    second = pipeline.forward(
        _request({"session_id": SESSION, "reset": False, "robot_obs": _feedback_obs(first.output["actions"])})
    )
    assert second.output["actions"].shape == (16, 7)


def test_weight_update_is_rejected_when_deploy_config_disables_transfer() -> None:
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    pipeline_config = OMNI_PIPELINES["lingbot_va"]
    assert all(getattr(stage, "weight_transfer_config", None) is None for stage in pipeline_config.stages)
    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        stage_configs=pipeline_config.stages,
        stage_pools=(SimpleNamespace(stage_vllm_config=None, stage_client=None),),
    )
    assert omni.weight_transfer_enabled is False
    with pytest.raises(RuntimeError, match="No stage has weight transfer enabled"):
        asyncio.run(omni.start_weight_update("lingbot-update-1"))


def test_forward_close_session_returns_empty_chunk_and_clears_worker() -> None:
    pipeline, backend = _pipeline()
    first = pipeline.forward(_request({"session_id": SESSION, "reset": True, "robot_obs": _reset_obs()}, seed=100))
    assert first.output["actions"].shape == (16, 7)

    closed = pipeline.forward(_request({"session_id": SESSION, "reset": False, "close_session": True, "robot_obs": {}}))

    assert closed.output["actions"].shape == (0, 7)
    assert backend.closed is True
    assert pipeline._adapter.snapshot().phase is LingBotSlotPhase.EMPTY


def test_forward_requires_session_id_and_robot_obs() -> None:
    pipeline, _ = _pipeline()
    with pytest.raises(ValueError, match="session_id"):
        pipeline.forward(_request({"reset": True, "robot_obs": _reset_obs()}))
    with pytest.raises(ValueError, match="robot_obs"):
        pipeline.forward(_request({"session_id": SESSION, "reset": True}))


def test_pipeline_rejects_multi_request_batch() -> None:
    pipeline, _ = _pipeline()
    params_a = OmniDiffusionSamplingParams()
    params_b = OmniDiffusionSamplingParams()
    batch = DiffusionRequestBatch(
        [
            OmniDiffusionRequest(prompt=PROMPT, sampling_params=params_a, request_id="a"),
            OmniDiffusionRequest(prompt=PROMPT, sampling_params=params_b, request_id="b"),
        ]
    )
    with pytest.raises(ValueError, match="one observation"):
        pipeline.forward(batch)


def test_pipeline_rejects_non_single_worker_and_unknown_config() -> None:
    backend = FakeLingBotBackend()
    with pytest.raises(ValueError, match="one worker"):
        LingBotVAPipeline(
            od_config=SimpleNamespace(
                parallel_config=SimpleNamespace(world_size=2),
                model_config={"policy_server_config": _handshake()},
            ),
            backend=backend,
        )
    with pytest.raises(ValueError, match="Unknown LingBot-VA model_config"):
        LingBotVAPipeline(od_config=_od_config(extra={"unexpected_key": 1}), backend=backend)


@pytest.mark.parametrize("missing_key", sorted(REQUIRED_POLICY_SERVER_CONFIG))
def test_pipeline_rejects_incomplete_handshake(missing_key: str) -> None:
    handshake = _handshake()
    del handshake[missing_key]
    with pytest.raises(ValueError, match=f"policy_server_config\\.{missing_key}"):
        _pipeline(handshake)


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("action_horizon", 4),
        ("action_dim", 4),
        ("action_space", "joint_position"),
        ("first_chunk_skip_steps", 0),
        ("needs_session_id", 1),
        ("supports_close_session", False),
        ("image_resolution", [256, 256]),
        ("needs_wrist_camera", False),
        ("n_external_cameras", 2),
    ],
)
def test_pipeline_rejects_wrong_handshake_value(key: str, bad_value: object) -> None:
    handshake = _handshake()
    handshake[key] = bad_value
    with pytest.raises(ValueError, match=f"policy_server_config\\.{key}"):
        _pipeline(handshake)


def test_pipeline_requires_checkpoint_path_for_real_backend() -> None:
    config = _od_config()
    config.model = None
    with pytest.raises(ValueError, match="requires --model"):
        LingBotVAPipeline(od_config=config)


def test_pipeline_constructs_checkpoint_backend_from_od_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.lingbot_va import checkpoint_backend

    backend = FakeLingBotBackend()
    calls: list[dict[str, object]] = []

    def factory(**kwargs: object) -> FakeLingBotBackend:
        calls.append(kwargs)
        return backend

    monkeypatch.setattr(checkpoint_backend, "LingBotCheckpointBackend", factory)
    pipeline = LingBotVAPipeline(od_config=_od_config())
    assert pipeline.backend is backend
    assert calls[0]["checkpoint"] == "/models/lingbot-va"
    assert calls[0]["dtype"] == "bfloat16"
    assert calls[0]["attention_backend"] == "auto"


def test_openpi_action_contract_accepts_wire_and_rejects_native_shape() -> None:
    handshake = _handshake()
    validate_action_config(handshake)
    wire = native_actions_to_openpi(native_actions())

    validate_action_output(wire, None, handshake)
    with pytest.raises(ValueError, match="horizon"):
        validate_action_output(native_actions(), None, handshake)


def test_openpi_extract_actions_reads_pipeline_wire_output() -> None:
    pipeline, _ = _pipeline()
    output = pipeline.forward(_request({"session_id": SESSION, "reset": True, "robot_obs": _reset_obs()}, seed=100))
    serving = object.__new__(ServingRealtimeRobotOpenPI)
    serving.policy_server_config = PolicyServerConfig(_handshake())
    result = SimpleNamespace(multimodal_output=output.output)

    extracted = serving._extract_actions(result)

    assert extracted.shape == (16, 7)
    assert extracted.dtype == np.float32
    assert np.array_equal(extracted, output.output["actions"])
