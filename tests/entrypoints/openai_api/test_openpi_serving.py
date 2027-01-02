# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, WebSocket
from omegaconf import OmegaConf
from starlette.testclient import TestClient
from vllm import SamplingParams

from vllm_omni.entrypoints.openpi import connection as openpi_connection
from vllm_omni.entrypoints.openpi import serving as openpi_serving
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TEST_POLICY_SERVER_CONFIG = {
    "image_resolution": (180, 320),
    "n_external_cameras": 2,
    "needs_wrist_camera": True,
    "needs_stereo_camera": False,
    "needs_session_id": True,
    "action_space": "joint_position",
}


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_pack(obj):
    return json.dumps(obj, default=_json_default).encode()


def _json_unpack(data):
    return json.loads(data.decode())


def _engine_with_policy_config(policy_config=None):
    if policy_config is None:
        policy_config = TEST_POLICY_SERVER_CONFIG
    od_config = SimpleNamespace(model_config={"policy_server_config": policy_config})
    return SimpleNamespace(get_diffusion_od_config=lambda: od_config)


class RecordingEngine:
    stage_configs: list = []

    def __init__(self):
        self.od_config = SimpleNamespace(model_config={"policy_server_config": TEST_POLICY_SERVER_CONFIG})
        self.generate_calls = []

    def get_diffusion_od_config(self):
        return self.od_config

    def generate(self, *, prompt, request_id, sampling_params_list):
        async def _generate():
            self.generate_calls.append(
                {
                    "prompt": prompt,
                    "request_id": request_id,
                    "sampling_params_list": sampling_params_list,
                }
            )
            yield SimpleNamespace(multimodal_output={"actions": [0.0]})

        return _generate()


class ConcurrentRecordingEngine(RecordingEngine):
    def __init__(self, *, expected_calls: int):
        super().__init__()
        self.expected_calls = expected_calls
        self.condition = threading.Condition()
        self.saw_overlap = False

    def _wait_for_expected_calls(self):
        with self.condition:
            completed = self.condition.wait_for(
                lambda: len(self.generate_calls) >= self.expected_calls,
                timeout=5.0,
            )
            self.saw_overlap = self.saw_overlap or completed

    def generate(self, *, prompt, request_id, sampling_params_list):
        async def _generate():
            with self.condition:
                self.generate_calls.append(
                    {
                        "prompt": prompt,
                        "request_id": request_id,
                        "sampling_params_list": sampling_params_list,
                    }
                )
                if len(self.generate_calls) >= self.expected_calls:
                    self.saw_overlap = True
                    self.condition.notify_all()

            await asyncio.to_thread(self._wait_for_expected_calls)
            yield SimpleNamespace(multimodal_output={"actions": [0.0]})

        return _generate()


def test_policy_server_config_reads_diffusion_model_config():
    policy_config = {
        "image_resolution": [64, 64],
        "n_external_cameras": 1,
        "custom_model_key": {"nested": True},
    }
    od_config = SimpleNamespace(model_config={"policy_server_config": policy_config})
    engine_client = SimpleNamespace(get_diffusion_od_config=lambda: od_config)

    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    assert serving.policy_server_config.to_dict() == policy_config


def test_policy_server_config_reads_stage_config_model_config():
    policy_config = {"custom_model_key": "from-stage-config"}
    engine_client = SimpleNamespace(
        get_diffusion_od_config=lambda: None,
        stage_configs=[
            SimpleNamespace(
                stage_type="diffusion",
                engine_args=SimpleNamespace(model_config={"policy_server_config": policy_config}),
            )
        ],
    )

    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    assert serving.policy_server_config.to_dict() == policy_config


@pytest.mark.parametrize("inline", [False, True], ids=["out_of_process", "inline"])
def test_policy_server_config_reads_typed_runtime(inline):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.diffusion.models.pi0_pipeline_config import PI0_PIPELINE
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    typed_stage = VllmOmniConfig.from_pipeline_config(
        PI0_PIPELINE, deploy_config_path=get_deploy_config_path("pi0.yaml")
    ).stage_configs[0]
    policy_config = typed_stage.diffusion_config.model_config["policy_server_config"]
    stage_client = SimpleNamespace(stage_type="diffusion")
    if inline:
        # Worker-enriched inline metadata remains authoritative over the
        # startup stage config; only the process client needs the fallback.
        policy_config = {**policy_config, "worker_metadata": "loaded"}
        stage_client.od_config = SimpleNamespace(model_config={"policy_server_config": policy_config})
    engine_client = AsyncOmni.__new__(AsyncOmni)
    engine_client.engine = SimpleNamespace(
        stage_clients=[stage_client],
        stage_configs=[typed_stage],
        stage_vllm_configs=[None],
        get_diffusion_od_config=lambda: SimpleNamespace(model_class_name="Pi0Pipeline"),
    )

    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    assert serving.policy_server_config.to_dict() == policy_config


def test_policy_server_config_reads_omegaconf_stage_config():
    engine_client = SimpleNamespace(
        get_diffusion_od_config=lambda: None,
        stage_configs=[
            SimpleNamespace(
                stage_type="diffusion",
                engine_args=SimpleNamespace(
                    model_config=OmegaConf.create({"policy_server_config": {"custom_model_key": "from-omegaconf"}})
                ),
            )
        ],
    )

    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    assert serving.policy_server_config.to_dict() == {"custom_model_key": "from-omegaconf"}


@pytest.mark.parametrize(
    "config,message",
    [
        ({"action_horizon": 50, "max_action_horizon": 30}, "exceeds"),
        ({"action_horizon": 0}, "action_horizon"),
        ({"max_action_horizon": True}, "max_action_horizon"),
        ({"action_dim": 3.0}, "action_dim"),
        ({"action_keys": "arm"}, "list of strings"),
        ({"action_keys": ["arm", 1]}, "list of strings"),
        ({"action_keys": ["arm", "arm"]}, "duplicate"),
        ({"action_keys": ["arm", "gripper"], "action_dim": 3}, "ambiguous"),
        ({"action_space": " "}, "action_space"),
    ],
)
@pytest.mark.parametrize("factory", ["__init__", "create_policy_server"])
def test_invalid_action_config_fails_before_serving(config, message, factory):
    engine = _engine_with_policy_config(config)
    # Also exercise the factory: invalid capabilities must raise, not silently
    # disable the endpoint as a missing policy_server_config would.
    build = openpi_serving.ServingRealtimeRobotOpenPI
    if factory == "create_policy_server":
        build = build.create_policy_server
    with pytest.raises(ValueError, match=message):
        build(engine_client=engine)


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"action_keys": ["default"], "action_dim": 80},
        {"action_keys": ["arm", "gripper"], "custom": "preserved"},
    ],
)
def test_valid_action_config_is_preserved_at_startup(config):
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=_engine_with_policy_config(config))
    assert serving.policy_server_config.to_dict() == config


def test_policy_server_config_is_required():
    od_config = SimpleNamespace(model_config={})
    engine_client = SimpleNamespace(get_diffusion_od_config=lambda: od_config)

    with pytest.raises(ValueError) as exc_info:
        openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    assert "policy_server_config" in str(exc_info.value)


def test_create_policy_server_returns_none_without_policy_config():
    od_config = SimpleNamespace(model_config={})
    engine_client = SimpleNamespace(get_diffusion_od_config=lambda: od_config)

    serving = openpi_serving.ServingRealtimeRobotOpenPI.create_policy_server(
        engine_client=engine_client,
        model_name="generic-model",
    )

    assert serving is None


def test_legacy_policy_request_defaults_key_no_longer_controls_serving():
    od_config = SimpleNamespace(
        model_config={
            "policy_server_config": {},
            "policy_request_defaults": "malformed legacy value",
        }
    )

    serving = openpi_serving.ServingRealtimeRobotOpenPI.create_policy_server(
        engine_client=SimpleNamespace(get_diffusion_od_config=lambda: od_config),
        model_name="generic-policy",
    )

    assert serving is not None


def test_policy_server_config_allows_explicit_empty_config():
    serving = openpi_serving.ServingRealtimeRobotOpenPI(
        engine_client=_engine_with_policy_config(policy_config={}),
        model_name="nvidia/Cosmos3-Nano-Policy-DROID",
    )

    assert serving.policy_server_config.to_dict() == {}


def test_policy_server_config_reads_engine_model_config():
    policy_config = {"custom_model_key": "custom-value"}
    engine_client = SimpleNamespace(model_config=SimpleNamespace(policy_server_config=policy_config))

    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    assert serving.policy_server_config.to_dict() == policy_config


def test_build_request_uses_unique_engine_request_id_per_inference():
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=_engine_with_policy_config())

    request_a = serving._build_request(
        {"prompt": "pick up the object"},
        session_id="session-a",
        reset=True,
    )
    request_b = serving._build_request(
        {"prompt": "pick up the object"},
        session_id="session-a",
        reset=False,
    )

    assert request_a.sampling_params.extra_args["reset"] is True
    assert request_b.sampling_params.extra_args["reset"] is False
    assert request_a.sampling_params.extra_args["session_id"] == "session-a"
    assert request_b.sampling_params.extra_args["session_id"] == "session-a"
    assert request_a.sampling_params.extra_args["robot_obs"]["prompt"] == "pick up the object"
    assert request_b.sampling_params.extra_args["robot_obs"]["prompt"] == "pick up the object"

    assert request_a.request_id == "robot-session-a-0"
    assert request_b.request_id == "robot-session-a-1"
    assert request_a.request_id != request_b.request_id


def test_build_request_clones_stage_defaults_before_protocol_fields():
    default_params = OmniDiffusionSamplingParams(
        num_inference_steps=12,
        output_type="latent",
        extra_args={
            "format_prompt_as_json": True,
            "session_id": "configured-session-must-not-win",
            "reset": False,
            "nested": {"values": []},
        },
    )
    od_config = SimpleNamespace(model_config={"policy_server_config": {}})
    engine_client = SimpleNamespace(
        get_diffusion_od_config=lambda: od_config,
        default_sampling_params_list=[default_params],
    )
    serving = openpi_serving.ServingRealtimeRobotOpenPI(
        engine_client=engine_client,
        model_name="custom-policy",
    )

    request_a = serving._build_request(
        {"prompt": "pick up the object"},
        session_id="wire-session",
        reset=True,
    )
    request_b = serving._build_request(
        {"prompt": "pick up the object"},
        session_id="wire-session",
        reset=False,
    )
    request_c = serving._build_request(
        {"prompt": "pick up the object", "sampling_params": {"num_inference_steps": 4}},
        session_id="wire-session",
        reset=False,
    )

    assert request_a.sampling_params.extra_args["format_prompt_as_json"] is True
    assert request_a.sampling_params.extra_args["session_id"] == "wire-session"
    assert request_a.sampling_params.extra_args["reset"] is True
    assert request_a.sampling_params.num_inference_steps == 12
    assert request_a.sampling_params.output_type == "latent"
    assert request_c.sampling_params.num_inference_steps == 4
    request_a.sampling_params.extra_args["nested"]["values"].append("request-a")
    assert request_b.sampling_params.extra_args["nested"] == {"values": []}
    assert default_params.extra_args["nested"] == {"values": []}


def test_build_request_forwards_seed_to_sampling_params():
    """``seed`` in the inference message is the engine-level seed; omitted, the request auto-seeds."""
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=_engine_with_policy_config())

    seeded = serving._build_request({"prompt": "pick up the object", "seed": 42}, session_id="s", reset=True)
    unseeded = serving._build_request({"prompt": "pick up the object"}, session_id="s", reset=False)

    assert seeded.sampling_params.seed == 42
    assert "seed" not in seeded.sampling_params.extra_args["robot_obs"]
    assert isinstance(unseeded.sampling_params.seed, int)


# Per-request inference parameters live in their own namespace so robot feature
# names stay open-ended. Unknown keys inside it are ignored rather than rejected.
def test_build_request_forwards_num_inference_steps():
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=_engine_with_policy_config())

    request = serving._build_request(
        {"prompt": "pick up the object", "sampling_params": {"num_inference_steps": 4}},
        session_id="session-a",
        reset=True,
    )

    assert request.sampling_params.num_inference_steps == 4
    # The namespace is an engine concern; the pipeline must not see it as a feature.
    assert "sampling_params" not in request.sampling_params.extra_args["robot_obs"]


def test_build_request_omits_num_inference_steps_when_not_sent():
    """Absent must stay absent: the pipeline reads None as "use the configured
    default", so materialising a null here would be a different request."""
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=_engine_with_policy_config())

    request = serving._build_request({"prompt": "x"}, session_id="s", reset=True)

    assert request.sampling_params.num_inference_steps is None


def test_build_request_does_not_forward_arbitrary_observation_keys():
    """A robot observation may carry any feature name; none of them become
    engine parameters."""
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=_engine_with_policy_config())

    request = serving._build_request(
        {"prompt": "x", "state": np.zeros(32), "guidance_scale": 7.5}, session_id="s", reset=True
    )

    extra_args = request.sampling_params.extra_args
    assert set(extra_args) == {"reset", "session_id", "robot_obs"}
    assert extra_args["robot_obs"]["guidance_scale"] == 7.5


def test_infer_keeps_session_state_but_uses_unique_engine_request_ids():
    engine = RecordingEngine()
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine)

    async def run_requests():
        await serving.infer({"prompt": "pick up the object"}, session_id="session-a", reset=True)
        await serving.infer({"prompt": "pick up the object"}, session_id="session-a", reset=False)

    asyncio.run(run_requests())

    assert [call["request_id"] for call in engine.generate_calls] == [
        "robot-session-a-0",
        "robot-session-a-1",
    ]
    assert engine.generate_calls[0]["request_id"] != engine.generate_calls[1]["request_id"]

    sampling_params_a = engine.generate_calls[0]["sampling_params_list"][0]
    sampling_params_b = engine.generate_calls[1]["sampling_params_list"][0]
    assert sampling_params_a.extra_args["session_id"] == "session-a"
    assert sampling_params_b.extra_args["session_id"] == "session-a"
    assert sampling_params_a.extra_args["reset"] is True
    assert sampling_params_b.extra_args["reset"] is False


def test_infer_yields_event_loop_while_engine_is_running():
    class DelayedEngine(RecordingEngine):
        def generate(self, *, prompt, request_id, sampling_params_list):
            async def _generate():
                await asyncio.sleep(0.03)
                yield SimpleNamespace(multimodal_output={"actions": [0.0]})

            return _generate()

    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=DelayedEngine())

    async def run_test():
        infer_task = asyncio.create_task(serving.infer({"prompt": "pick"}, session_id="session-a", reset=True))
        ticks = 0
        while not infer_task.done():
            await asyncio.sleep(0.005)
            ticks += 1
        await infer_task
        return ticks

    assert asyncio.run(run_test()) >= 2


def test_two_websocket_clients_with_identical_session_ids_are_isolated(monkeypatch):
    monkeypatch.setattr(openpi_connection, "_pack", _json_pack)
    monkeypatch.setattr(openpi_connection, "_unpack", _json_unpack)

    engine = ConcurrentRecordingEngine(expected_calls=2)
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine)
    app = FastAPI()

    @app.websocket("/v1/realtime/robot/openpi")
    async def openpi_endpoint(websocket: WebSocket):
        connection = openpi_connection.RobotRealtimeConnection(websocket, serving)
        await connection.handle_connection()

    def run_client(prompt: str):
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/robot/openpi") as websocket:
                metadata = _json_unpack(websocket.receive_bytes())
                assert metadata["needs_session_id"] is True

                websocket.send_bytes(_json_pack({"prompt": prompt, "session_id": "shared"}))
                actions = _json_unpack(websocket.receive_bytes())
                np.testing.assert_array_equal(
                    np.asarray(actions, dtype=np.float32),
                    np.asarray([0.0], dtype=np.float32),
                )

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(run_client, "first client"),
            executor.submit(run_client, "second client"),
        ]
        for future in futures:
            future.result(timeout=10.0)

    request_ids = [call["request_id"] for call in engine.generate_calls]
    assert len(request_ids) == 2
    assert len(set(request_ids)) == 2
    assert all(request_id.startswith("robot-openpi-") for request_id in request_ids)
    assert engine.saw_overlap is True

    sampling_params = [call["sampling_params_list"][0] for call in engine.generate_calls]
    ids = [params.extra_args["session_id"] for params in sampling_params]
    assert len(set(ids)) == 2 and all(s.endswith(":shared") for s in ids)
    assert [params.extra_args["reset"] for params in sampling_params] == [True, True]


def test_infer_extracts_actions_from_generic_multimodal_output():
    class FakeEngineClient:
        def get_diffusion_od_config(self):
            return SimpleNamespace(model_config={"policy_server_config": TEST_POLICY_SERVER_CONFIG})

        async def generate(self, **kwargs):
            self.generate_kwargs = kwargs
            yield SimpleNamespace(multimodal_output={"actions": [[1.0, 2.0, 3.0]]})

    engine_client = FakeEngineClient()
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    actions = asyncio.run(serving.infer({"prompt": "pick up"}, session_id="session-a", reset=True))

    np.testing.assert_allclose(actions, np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    assert engine_client.generate_kwargs["prompt"] == "pick up"
    assert engine_client.generate_kwargs["request_id"] == "robot-session-a-0"


def test_infer_preserves_dict_actions_from_multimodal_output():
    class FakeEngineClient:
        def get_diffusion_od_config(self):
            return SimpleNamespace(model_config={"policy_server_config": TEST_POLICY_SERVER_CONFIG})

        async def generate(self, **kwargs):
            self.generate_kwargs = kwargs
            yield SimpleNamespace(
                multimodal_output={
                    "actions": {
                        "left_arm": [[1.0, 2.0]],
                        "right_arm": np.array([[3.0, 4.0]], dtype=np.float64),
                    }
                }
            )

    engine_client = FakeEngineClient()
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    actions = asyncio.run(serving.infer({"prompt": "pick up"}, session_id="session-a", reset=True))

    assert isinstance(actions, dict)
    assert set(actions) == {"left_arm", "right_arm"}
    np.testing.assert_allclose(actions["left_arm"], np.array([[1.0, 2.0]], dtype=np.float32))
    np.testing.assert_allclose(actions["right_arm"], np.array([[3.0, 4.0]], dtype=np.float32))
    assert actions["left_arm"].dtype == np.float32
    assert actions["right_arm"].dtype == np.float32


class FakePromptBuilder:
    def __init__(self, model_config, policy_server_config):
        self.model_config = model_config
        self.policy_server_config = policy_server_config

    def build_prompt(self, obs):
        return {"prompt_token_ids": [1, 2], "obs_keys": sorted(obs)}


class MultiStageEngine:
    """Autoregressive stage 0, diffusion stage 1 that returns the actions."""

    def __init__(self, model_config=None):
        if model_config is None:
            model_config = {
                "policy_server_config": TEST_POLICY_SERVER_CONFIG,
                "openpi_prompt_builder": "tests.fake.FakePromptBuilder",
            }
        self.od_config = SimpleNamespace(model_config=model_config)
        self.model_config = SimpleNamespace(model="reasoning-model")
        self.stage_configs = [SimpleNamespace(stage_type="llm"), SimpleNamespace(stage_type="diffusion")]
        self.default_sampling_params_list = [
            SamplingParams(temperature=0.6, max_tokens=8),
            OmniDiffusionSamplingParams(),
        ]
        self.generate_calls = []

    def get_diffusion_od_config(self):
        return self.od_config

    def generate(self, *, prompt, request_id, sampling_params_list):
        async def _generate():
            self.generate_calls.append({"prompt": prompt, "sampling_params_list": sampling_params_list})
            yield SimpleNamespace(multimodal_output={"actions": [1.0, 2.0]})
            # The reasoning stage's final output can arrive after the actions.
            yield SimpleNamespace(multimodal_output={})

        return _generate()


def test_multi_stage_policy_gets_prompt_and_params_for_every_stage(monkeypatch):
    monkeypatch.setattr(openpi_serving, "resolve_obj_by_qualname", lambda path: FakePromptBuilder)
    engine = MultiStageEngine()
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine)
    assert serving.prompt_builder.model_config is engine.model_config
    assert serving.prompt_builder.policy_server_config == serving.policy_server_config.to_dict()

    actions = asyncio.run(serving.infer({"state": np.zeros(2), "seed": 7}, session_id="s", reset=False))

    np.testing.assert_array_equal(actions, np.array([1.0, 2.0], dtype=np.float32))
    (call,) = engine.generate_calls
    assert call["prompt"] == {"prompt_token_ids": [1, 2], "obs_keys": ["state"]}
    reasoning, diffusion = call["sampling_params_list"]
    assert isinstance(reasoning, SamplingParams) and reasoning.temperature == 0.6 and reasoning.seed == 7
    assert isinstance(diffusion, OmniDiffusionSamplingParams) and diffusion.seed == 7
    assert sorted(diffusion.extra_args["robot_obs"]) == ["state"]
    # Stage defaults are cloned, not mutated.
    assert engine.default_sampling_params_list[0].seed is None


def test_multi_stage_policy_samples_n_on_the_first_stage(monkeypatch):
    monkeypatch.setattr(openpi_serving, "resolve_obj_by_qualname", lambda path: FakePromptBuilder)
    engine = MultiStageEngine()
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine)

    asyncio.run(
        serving.infer({"state": np.zeros(2), "seed": 7, "sampling_params": {"n": 3}}, session_id="s", reset=False)
    )

    (call,) = engine.generate_calls
    reasoning, diffusion = call["sampling_params_list"]
    assert reasoning.n == 3 and reasoning.seed == 7 and diffusion.seed == 7
    assert sorted(diffusion.extra_args["robot_obs"]) == ["state"]
    assert engine.default_sampling_params_list[0].n == 1  # stage defaults are not mutated


@pytest.mark.parametrize("n", [0, -1, 1.5, "2", True])
def test_infer_rejects_an_invalid_n(n):
    engine = MultiStageEngine(model_config={"policy_server_config": TEST_POLICY_SERVER_CONFIG})
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine)

    with pytest.raises(ValueError, match="sampling_params.n"):
        asyncio.run(serving.infer({"sampling_params": {"n": n}}, session_id="s", reset=False))
    assert not engine.generate_calls


def test_single_stage_policy_rejects_n():
    engine = MultiStageEngine(model_config={"policy_server_config": TEST_POLICY_SERVER_CONFIG})
    engine.stage_configs = [SimpleNamespace(stage_type="diffusion")]
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine)

    with pytest.raises(ValueError, match="multi-stage"):
        asyncio.run(serving.infer({"sampling_params": {"n": 2}}, session_id="s", reset=False))
    assert not engine.generate_calls


def test_multi_stage_policy_without_prompt_builder_keeps_observation_prompt():
    engine = MultiStageEngine(model_config={"policy_server_config": TEST_POLICY_SERVER_CONFIG})
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine)

    asyncio.run(serving.infer({"prompt": "pick up the cube"}, session_id="s", reset=False))

    (call,) = engine.generate_calls
    assert call["prompt"] == "pick up the cube"
    reasoning, diffusion = call["sampling_params_list"]
    # Without an observation seed every stage shares the request's random seed.
    assert diffusion.seed is not None and reasoning.seed == diffusion.seed


def test_unloadable_prompt_builder_names_the_setting():
    engine = MultiStageEngine(
        model_config={"policy_server_config": TEST_POLICY_SERVER_CONFIG, "openpi_prompt_builder": "no.such.Builder"}
    )
    with pytest.raises(RuntimeError, match="openpi_prompt_builder"):
        openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine)


def test_extract_actions_does_not_iterate_result_object():
    class IterableResult:
        multimodal_output = {"actions": [[1.0, 2.0, 3.0]]}

        def __iter__(self):
            raise AssertionError("result object should not be iterated")

    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=_engine_with_policy_config())

    actions = serving._extract_actions(IterableResult())

    np.testing.assert_allclose(actions, np.array([[1.0, 2.0, 3.0]], dtype=np.float32))


@pytest.mark.parametrize("metadata", [{"actions": {"horizon": 2}}, {"actions": []}, []])
def test_extract_actions_rejects_invalid_action_metadata(metadata):
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=_engine_with_policy_config())
    result = OmniRequestOutput.from_diffusion(
        request_id="contract-test", images=[], multimodal_output={"actions": [[1.0, 2.0]], "metadata": metadata}
    )
    with pytest.raises(ValueError):
        serving._extract_actions(result)


def test_extract_actions_checks_handshake_constraints():
    serving = openpi_serving.ServingRealtimeRobotOpenPI(
        engine_client=_engine_with_policy_config({"action_horizon": 2, "action_dim": 2})
    )
    with pytest.raises(ValueError, match="horizon"):
        serving._extract_actions(
            OmniRequestOutput.from_diffusion(
                request_id="contract-test", images=[], multimodal_output={"actions": [[1.0, 2.0]]}
            )
        )


@pytest.mark.parametrize("horizon", [2, 3])
def test_websocket_action_contract_preserves_response_and_generic_errors(monkeypatch, horizon):
    monkeypatch.setattr(openpi_connection, "_pack", _json_pack)
    monkeypatch.setattr(openpi_connection, "_unpack", _json_unpack)

    class ContractEngine(RecordingEngine):
        async def generate(self, **kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id=kwargs["request_id"],
                images=[],
                multimodal_output={
                    "actions": [[1.0, 2.0], [3.0, 4.0]],
                    "metadata": {"actions": {"horizon": horizon, "valid_steps": 1}},
                },
            )

    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=ContractEngine())
    app = FastAPI()

    @app.websocket("/v1/realtime/robot/openpi")
    async def endpoint(websocket: WebSocket):
        await openpi_connection.RobotRealtimeConnection(websocket, serving).handle_connection()

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/robot/openpi") as websocket:
        assert _json_unpack(websocket.receive_bytes()) == serving.policy_server_config.to_dict()
        websocket.send_bytes(_json_pack({"prompt": "pick"}))
        response = _json_unpack(websocket.receive_bytes())
        if horizon == 2:
            # Keep all generated steps and the existing actions-only wire response.
            assert response == [[1.0, 2.0], [3.0, 4.0]]
        else:
            assert response == {"type": "error", "message": "Internal inference error"}


def test_drop_session_calls_dreamzero_close_hook():
    closed: list[str] = []
    pipeline = SimpleNamespace(close_ar_diffusion_session=lambda session_id: closed.append(session_id))
    engine_client = SimpleNamespace(
        model_config={"policy_server_config": TEST_POLICY_SERVER_CONFIG},
        model_runner=SimpleNamespace(pipeline=pipeline),
    )
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine_client=engine_client)

    serving.drop_session("rollout-1")

    assert closed == ["rollout-1"]


@pytest.mark.parametrize(
    ("bad_observation", "expected_resets"),
    [
        pytest.param({"sampling_params": {"n": 0}}, [True, False], id="invalid_n"),
        pytest.param({"prompt": "missing_actions"}, [True, True, False, False], id="missing_actions"),
    ],
)
def test_openpi_retry_resets_until_first_successful_observation(bad_observation, expected_resets):
    class RetryEngine(RecordingEngine):
        async def generate(self, *, prompt, request_id, sampling_params_list):
            async for result in super().generate(
                prompt=prompt, request_id=request_id, sampling_params_list=sampling_params_list
            ):
                yield SimpleNamespace(multimodal_output={}) if prompt == "missing_actions" else result

    engine = RetryEngine()
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine)
    app = FastAPI()

    @app.websocket("/policy")
    async def policy(websocket: WebSocket):
        await openpi_connection.RobotRealtimeConnection(websocket, serving).handle_connection()

    obs = {"session_id": "episode"}
    with TestClient(app) as client, client.websocket_connect("/policy") as ws:
        assert openpi_connection._unpack(ws.receive_bytes()) == serving.policy_server_config.to_dict()
        for _ in range(2):
            ws.send_bytes(openpi_connection._pack({**obs, **bad_observation}))
            assert openpi_connection._unpack(ws.receive_bytes())["type"] == "error"
            ws.send_bytes(openpi_connection._pack(obs))
            assert isinstance(openpi_connection._unpack(ws.receive_bytes()), np.ndarray)

    resets = [call["sampling_params_list"][0].extra_args["reset"] for call in engine.generate_calls]
    assert resets == expected_resets


@pytest.mark.parametrize("ending", ["disconnect", "reset", "timeout", "failure", "missing_actions"])
def test_owned_sessions_release_worker_slots_across_reconnections(ending):
    fail = ending in ("failure", "missing_actions")

    class StatefulEngine(RecordingEngine):
        def __init__(self):
            super().__init__()
            self.od_config.model_config["policy_server_config"] = {
                **TEST_POLICY_SERVER_CONFIG,
                "supports_close_session": True,
            }
            self.live = set()
            self.closed = []

        async def generate(self, *, prompt, request_id, sampling_params_list):
            extra = sampling_params_list[0].extra_args
            session_id = extra["session_id"]
            if extra.get("close_session"):
                self.live.discard(session_id)
                self.closed.append(session_id)
            else:
                assert not self.live
                self.live.add(session_id)
                if ending == "failure":
                    raise RuntimeError("inference failed after allocating state")
                if ending == "missing_actions":
                    yield SimpleNamespace(multimodal_output={})
                    return
            yield SimpleNamespace(multimodal_output={"actions": np.zeros((1, 13), np.float32)})

    class TimeoutAfterFirstRequest(openpi_connection.RobotRealtimeConnection):
        def _unpack_request(self, data):
            request = super()._unpack_request(data)
            self._idle_timeout = 0.01
            return request

    engine = StatefulEngine()
    serving = openpi_serving.ServingRealtimeRobotOpenPI(engine)
    app = FastAPI()

    @app.websocket("/policy")
    async def policy(websocket: WebSocket):
        connection_cls = TimeoutAfterFirstRequest if ending == "timeout" else openpi_connection.RobotRealtimeConnection
        await connection_cls(websocket, serving, idle_timeout=None).handle_connection()

    with TestClient(app) as client:
        for _ in range(6):
            with client.websocket_connect("/policy") as ws:
                openpi_connection._unpack(ws.receive_bytes())
                ws.send_bytes(openpi_connection._pack({"session_id": "same-client-id"}))
                result = openpi_connection._unpack(ws.receive_bytes())
                assert isinstance(result, dict) if fail else isinstance(result, np.ndarray)
                if ending == "reset":
                    ws.send_bytes(openpi_connection._pack({"endpoint": "reset"}))
                    assert openpi_connection._unpack(ws.receive_bytes())["status"] == "reset successful"
                elif ending == "timeout":
                    from starlette.websockets import WebSocketDisconnect

                    with pytest.raises(WebSocketDisconnect) as closed:
                        ws.receive_bytes()
                    assert closed.value.code == 1000
            assert not engine.live
    assert len(set(engine.closed)) == 6


def test_single_worker_requires_resolved_topology():
    assert not openpi_serving.ServingRealtimeRobotOpenPI(_engine_with_policy_config()).has_single_worker()


@pytest.mark.parametrize("deployment,dim", [("praxis1", 13), ("praxis1_yam", 26)])
@pytest.mark.parametrize("horizon", [21, 24])
def test_praxis_deployment_accepts_first_and_later_action_chunks(deployment, dim, horizon):
    """Validate native chunk lengths against the actual deployment handshake."""
    from pathlib import Path

    import yaml

    path = Path(__file__).resolve().parents[3] / "vllm_omni/deploy" / f"{deployment}.yaml"
    config = yaml.safe_load(path.read_text())["stages"][0]["model_config"]["policy_server_config"]
    serving = openpi_serving.ServingRealtimeRobotOpenPI(_engine_with_policy_config(config))
    result = OmniRequestOutput.from_diffusion(
        request_id="praxis", images=[], multimodal_output={"actions": np.zeros((horizon, dim))}
    )
    assert serving._extract_actions(result).shape == (horizon, dim)
    for shape, message in [((25, dim), "exceeds"), ((horizon, dim + 1), "dimension")]:
        result.multimodal_output["actions"] = np.zeros(shape)
        with pytest.raises(ValueError, match=message):
            serving._extract_actions(result)
