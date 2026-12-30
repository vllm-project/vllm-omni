# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from contextlib import asynccontextmanager

import httpx
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException

from tests.entrypoints.test_async_omni import get_async_omni_instance
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.output_formatter import _build_multimodal_output, normalize_diffusion_postprocess_output
from vllm_omni.diffusion.request import PolicyRolloutInputs
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.entrypoints.serve.policy_batch_api import _build_sampling_params, _Policy, register_routes
from vllm_omni.entrypoints.serve.weight_transfer_api import router as weight_router
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


_SPEC = {
    "vocab_size": 2,
    "tokenizer_max_length": 2,
    "action_shape": (1, 1),
    "image_resolution": (1, 1),
    "max_cameras": 1,
    "num_inference_steps": 2,
}


def _inputs():
    return {"lang_tokens": [[1]], "lang_masks": [[True]], "images": [[[[[0]], [[0]], [[0]]]]], "image_masks": [[True]]}


@asynccontextmanager
async def _policy_client(engine):
    app = FastAPI()
    app.include_router(weight_router)
    app.state.engine_client = engine
    await register_routes(app, engine, engine.get_diffusion_od_config())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.mark.asyncio
async def test_async_policy_version_resolved_at_admission(mocker, tmp_path):
    submit = mocker.AsyncMock()
    engine = get_async_omni_instance(fake_add_request=submit)
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    engine.get_weight_version = mocker.AsyncMock(side_effect=["7", "8"])
    async with _policy_client(engine) as client:
        assert (await client.get("/v1/rl/capabilities")).json()["weight_version"] == "7"
        body = {"expected_policy_version": "7", "items": [{"robot_obs": {}}]}
        response = await client.post("/v1/realtime/batch_step", json=body)
    assert response.status_code == 409
    assert response.json()["actual_policy_version"] == "8"
    assert engine.get_weight_version.await_count == 2
    assert engine._admitting == 0
    submit.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancel_during_version_lookup_releases_reader(mocker, tmp_path):
    reading = asyncio.Event()

    async def get_version():
        reading.set()
        await asyncio.Event().wait()

    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    engine.get_weight_version = get_version
    engine._weight_transfer_targets = lambda _: ((0, 0, 1, ()),)
    engine._weight_transfer_rpc = mocker.AsyncMock()
    async with _policy_client(engine) as client:
        body: dict = {"items": [{"robot_obs": {}}]}
        request = asyncio.create_task(client.post("/v1/realtime/batch_step", json=body))
        await asyncio.wait_for(reading.wait(), 5)
        assert (await client.post("/start_weight_update", json={"update_id": "next"})).status_code == 409
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert (await client.post("/start_weight_update", json={"update_id": "next"})).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(("slots", "views"), [(3, 2), (3, 4), (3, 3), (2, 2)])
async def test_pi05_camera_slots_before_dispatch(slots, views, mocker, tmp_path):
    from vllm_omni.diffusion.models.pi.pi05.config import Pi05Config
    from vllm_omni.diffusion.models.pi.pi05.pipeline_pi05 import Pi05Pipeline

    pipeline = object.__new__(Pi05Pipeline)
    pipeline.config = Pi05Config(max_cameras=slots, image_resolution=(1, 1))
    pipeline.model = mocker.Mock(action_horizon=1, action_dim=1, num_inference_steps=2)
    pipeline.model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.num_embeddings = 2
    submit = mocker.AsyncMock()

    async def outputs(*args):
        yield OmniRequestOutput.from_diffusion("rollout", images=[], multimodal_output={"actions": [[1]]})

    engine = get_async_omni_instance(fake_add_request=submit)
    engine._process_orchestrator_results = outputs
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=pipeline.policy_rollout_spec())
    data = {
        "lang_tokens": [[1]],
        "lang_masks": [[True]],
        "images": [[[[[0]], [[0]], [[0]]]]] * views,
        "image_masks": [[i < 2] for i in range(views)],
    }
    async with _policy_client(engine) as client:
        response = await client.post("/v1/realtime/batch_step", json={"preprocessed_inputs": data})
    if views != slots:
        assert response.status_code == 400
        assert "camera slots" in response.text
        submit.assert_not_awaited()
    else:
        assert response.status_code == 200, response.text
        submit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("expected", ["7", None])
async def test_batch_step_checks_version_after_pause(expected, mocker, tmp_path):
    parked = asyncio.Event()
    versions = []

    async def submit(**kwargs):
        versions.append(await engine.get_weight_version())
        replay = await client.post("/start_weight_update", json={"update_id": "committed"})
        assert replay.status_code == 200 and replay.json()["outcome"] == "COMMITTED"
        update = await client.post("/start_weight_update", json={"update_id": "next"})
        assert update.status_code == 409, update.text

    async def outputs(*args):
        payload = normalize_diffusion_postprocess_output({"actions": [[1]], "model_actions": [[2]]})
        yield OmniRequestOutput.from_diffusion(
            "rollout", images=[], multimodal_output=_build_multimodal_output(payload, None)
        )

    engine = get_async_omni_instance(fake_add_request=submit)
    engine._paused = True
    engine._committed_update_ids["committed"] = "7"
    engine._weight_version = "7"
    engine._check_frontend_admission = parked.set
    engine._process_orchestrator_results = outputs
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    body = {"items": [{"item_id": "left", "robot_obs": {}}], "batched_response": True}
    if expected is not None:
        body["expected_policy_version"] = expected
    async with _policy_client(engine) as client:
        request = asyncio.create_task(client.post("/v1/realtime/batch_step", json=body))
        await asyncio.wait_for(parked.wait(), 5)
        async with engine._pause_cond:
            engine._weight_version = "8"
            engine._paused = False
            engine._pause_cond.notify_all()
        response = await asyncio.wait_for(request, 5)
    assert response.json()["actual_policy_version"] == "8"
    assert engine._admitting == 0
    if expected is not None:
        assert response.status_code == 409
        assert versions == []
    else:
        assert response.status_code == 200
        assert response.json()["model_actions"] == [[2]]
        assert response.json()["actions"] == [[1]]
        assert versions == ["8"]


@pytest.mark.parametrize("with_batch", [True, False])
def test_raw_single_observation_preserves_pipeline_contract(with_batch):
    obs = {"prompt": "open"}
    params, ids = _build_sampling_params(
        {"items": [{"item_id": "left", "robot_obs": obs}]}, _Policy(PolicyRolloutInputs(raw=True, raw_batch=with_batch))
    )
    assert ids == ["left"]
    assert params.extra_args["robot_obs"] == ([obs] if with_batch else obs)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["json", "msgpack"])
@pytest.mark.parametrize("rows", [1, 2])
async def test_gr00t_single_observation(transport, rows, mocker, tmp_path):
    import msgpack

    from vllm_omni.entrypoints.serve.policy_batch_api import _pack_tensor, _unpack_tensor

    async def outputs(*args):
        actions = {"arm": np.array([[[0.5]]], dtype=np.float32)}
        yield OmniRequestOutput.from_diffusion("rollout", images=[], multimodal_output={"actions": actions})

    submit = mocker.AsyncMock()
    engine = get_async_omni_instance(fake_add_request=submit)
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(
        model=str(tmp_path), model_class_name="Gr00tN1d7Pipeline"
    )
    engine._process_orchestrator_results = outputs
    video = np.array([[[[[0, 127, 255]]]]] * rows, dtype=np.uint8)
    state = np.array([[[0.25]]] * rows, dtype=np.float32)
    obs = {
        "video": {"front": video.tolist() if transport == "json" else video},
        "state": {"eef": state.tolist() if transport == "json" else state},
        "language": {"instruction": [["pick"]] * rows},
    }
    body = {"items": [{"item_id": "left", "robot_obs": obs}], "seed": 17}
    async with _policy_client(engine) as client:
        if transport == "json":
            response = await client.post("/v1/realtime/batch_step", json=body)
        else:
            response = await client.post(
                "/v1/realtime/batch_step",
                content=msgpack.packb(body, default=_pack_tensor),
                headers={"Content-Type": "application/msgpack"},
            )
    if rows > 1:
        assert response.status_code == 400
        assert "single" in response.text
        submit.assert_not_awaited()
        return
    assert response.status_code == 200, response.text
    submit.assert_awaited_once()
    params = submit.await_args.kwargs["sampling_params_list"][0]
    assert params.seed == 17
    sent = params.extra_args["robot_obs"]
    np.testing.assert_array_equal(sent["video"]["front"], video, strict=True)
    np.testing.assert_array_equal(sent["state"]["eef"], state, strict=True)
    result = response.json() if transport == "json" else _unpack_tensor(msgpack.unpackb(response.content))
    item = result["items"][0]
    assert item["item_id"] == "left"
    np.testing.assert_array_equal(item["actions"]["arm"], [[0.5]])


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [["pick"], [[]], [["pick", "place"]], [[1]]])
async def test_gr00t_rejects_malformed_language_before_dispatch(language, mocker, tmp_path):
    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(
        model=str(tmp_path), model_class_name="Gr00tN1d7Pipeline"
    )
    engine.generate = mocker.Mock(side_effect=AssertionError("invalid input executed"))
    obs = {
        "video": {"front": [[[[[0, 127, 255]]]]]},
        "state": {"eef": [[[0.25]]]},
        "language": {"instruction": language},
    }
    async with _policy_client(engine) as client:
        response = await client.post("/v1/realtime/batch_step", json={"items": [{"robot_obs": obs}]})
    assert response.status_code == 400
    assert "language" in response.text
    engine.generate.assert_not_called()


def test_preprocessed_row_ids_match_the_batch():
    from vllm_omni.diffusion.models.pi.pi05.pipeline_pi05 import Pi05Pipeline

    data = {
        "lang_tokens": [[2, 4], [2, 9]],
        "lang_masks": [[True, True]] * 2,
        "images": np.zeros((1, 2, 3, 1, 1)),
        "image_masks": [[True, True]],
    }
    body = {"preprocessed_inputs": data, "item_ids": ["right", "left"]}
    policy = _Policy(Pi05Pipeline.policy_rollout_inputs, {**_SPEC, "vocab_size": 10})
    _, ids = _build_sampling_params(body, policy)
    assert ids == ["right", "left"]
    with pytest.raises(HTTPException, match="one ID per input row"):
        _build_sampling_params({**body, "item_ids": ["left"]}, policy)


@pytest.mark.parametrize("items", [[{}], [{"robot_obs": []}], [{"robot_obs": {}, "noise": [1]}, {"robot_obs": {}}]])
def test_invalid_raw_batch_is_a_client_error(items):
    with pytest.raises(HTTPException) as exc:
        _build_sampling_params({"items": items}, _Policy(PolicyRolloutInputs(raw=True, raw_batch=True)))
    assert exc.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "distilled", "action_gen", "enabled"),
    [
        ("Cosmos3OmniDiffusersPipeline", False, True, True),
        ("Cosmos3OmniDiffusersPipeline", True, True, False),
        ("Cosmos3OmniDiffusersPipeline", False, False, False),
        ("Cosmos3MultiviewPipeline", False, True, False),
        ("Cosmos3NanoSimAutoPipeline", False, True, False),
        ("Cosmos3NanoSimBimanualPipeline", False, True, False),
    ],
)
async def test_cosmos_policy_depends_on_loaded_checkpoint(model, distilled, action_gen, enabled, mocker, tmp_path):
    import torch

    from vllm_omni.diffusion.utils.pipeline_utils import resolve_pipeline_cls
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name=model)
    pipeline = object.__new__(resolve_pipeline_cls(config))
    torch.nn.Module.__init__(pipeline)
    pipeline.is_distilled_model = distilled
    pipeline.transformer = mocker.Mock(action_gen=action_gen)
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = object.__new__(DiffusionModelRunner)
    worker.model_runner.pipeline = pipeline
    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: config
    engine.engine.stage_configs = [mocker.Mock(stage_type="diffusion", weight_transfer_config=None)]
    engine.collective_rpc = mocker.AsyncMock(return_value=[[worker.get_policy_rollout_spec()]])
    engine.generate = mocker.Mock(side_effect=AssertionError("unsupported model executed"))
    async with _policy_client(engine) as client:
        caps = (await client.get("/v1/rl/capabilities")).json()
        assert caps["eval"] is enabled
        if not enabled:
            result = await client.post("/v1/realtime/batch_step", json={"items": [{"robot_obs": {}}]})
            assert result.status_code == 422
            engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
async def test_cosmos_batch_step_preserves_policy_inputs(batched, mocker, tmp_path):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    actions = np.arange(6, dtype=np.float32).reshape(2, 3)

    async def outputs(*args):
        yield OmniRequestOutput.from_diffusion("rollout", images=[], multimodal_output={"actions": actions})

    submit = mocker.AsyncMock()
    engine = get_async_omni_instance(fake_add_request=submit)
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(
        model=str(tmp_path), model_class_name="Cosmos3OmniDiffusersPipeline"
    )
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value={})
    engine._process_orchestrator_results = outputs
    defaults = OmniDiffusionSamplingParams(num_inference_steps=7, extra_args={"format_prompt_as_json": True})
    engine.default_sampling_params_list = [defaults]
    obs = {"prompt": "pick up the cup"}
    body = {"items": [{"item_id": "left", "robot_obs": obs}], "batched_response": batched}
    async with _policy_client(engine) as client:
        response = await client.post("/v1/realtime/batch_step", json=body)
    assert response.status_code == 200, response.text
    submit.assert_awaited_once()
    request = submit.await_args.kwargs
    params = request["sampling_params_list"][0]
    assert params.num_inference_steps == 7
    assert params.extra_args["format_prompt_as_json"] is True
    assert params.extra_args["robot_obs"] == obs
    assert request["prompt"]["prompt"] == obs["prompt"]
    assert defaults.extra_args == {"format_prompt_as_json": True}
    if batched:
        assert response.json()["item_ids"] == ["left"]
        assert response.json()["actions"] == [actions.tolist()]
    else:
        assert response.json()["items"][0]["actions"] == actions.tolist()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("lang_tokens", [[1, 0, 1]]),
        ("lang_tokens", [1]),
        ("lang_tokens", [[]]),
        ("lang_tokens", [[1.5]]),
        ("lang_tokens", [[-1]]),
        ("lang_tokens", [[2]]),
        ("lang_masks", [[True, True]]),
        ("image_masks", [[False, True]]),
        ("images", []),
        ("images", [[[[[0.0]]]]]),
        ("noise", [[[0.0, 0.0]]]),
        ("noise", [[[float("inf")]]]),
        ("step_noises", [[[[0.0]]]]),
        ("sigmas", [-0.1, 0.0]),
        ("sigmas", [0.0, float("nan")]),
        ("sigmas", [0.0, 1e20]),
        ("sigmas", [[1e20, 0.0]]),
        ("sigmas", [[0.0]]),
    ],
)
async def test_bad_training_tensors_rejected_before_generate(key, bad, mocker, tmp_path):
    import msgpack

    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    engine.generate = mocker.Mock(side_effect=AssertionError("invalid input executed"))
    data = _inputs()
    if key == "step_noises":
        data["sigmas"] = [0.0, 0.1]
    data[key] = bad
    async with _policy_client(engine) as client:
        response = await client.post(
            "/v1/realtime/batch_step",
            content=msgpack.packb({"preprocessed_inputs": data}),
            headers={"Content-Type": "application/msgpack"},
        )
        assert response.status_code == 400
        assert key in response.text
        engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "evaluate", "train", "reload"),
    [(None, False, False, False), ("Pi05Pipeline", True, True, True), ("Gr00tN1d7Pipeline", True, False, False)],
)
async def test_capabilities_only_advertise_model_implementations(model, evaluate, train, reload, mocker, tmp_path):
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name=model) if model else None
    engine = mocker.Mock(
        get_policy_rollout_spec=mocker.AsyncMock(return_value=_SPEC),
        get_diffusion_od_config=lambda: config,
        weight_transfer_enabled=True,
        get_weight_version=mocker.AsyncMock(return_value="0"),
    )
    async with _policy_client(engine) as client:
        caps = (await client.get("/v1/rl/capabilities")).json()
        assert (caps["eval"], caps["train_trace"], caps["weight_reload"]) == (evaluate, train, reload)
        assert caps["raw_batch"] is (model == "Pi05Pipeline")
        if not train:
            response = await client.post(
                "/v1/realtime/batch_step", json={"preprocessed_inputs": {"lang_tokens": [[2]]}}
            )
            assert response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", [True, 2.5, 0, -1, "3"])
async def test_invalid_policy_steps_rejected_before_execution(steps, mocker, tmp_path):
    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    async with _policy_client(engine) as client:
        response = await client.post(
            "/v1/realtime/batch_step", json={"items": [{"robot_obs": {}}], "num_inference_steps": steps}
        )
    assert response.status_code == 400
    assert "num_inference_steps" in response.text


@pytest.mark.asyncio
async def test_unconfirmed_update_blocks_rollout_until_recreation(mocker, tmp_path):
    submit = mocker.AsyncMock()
    engine = get_async_omni_instance(fake_add_request=submit)
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    engine._weight_transfer_targets = lambda _: ((0, 0, 1, ()),)
    engine._weight_transfer_rpc = mocker.AsyncMock(side_effect=[True, True, None])
    await engine.start_weight_update("partial")
    await engine.update_weights({"update_id": "partial", "names": ["bias"]})
    await engine.abort_weight_update("partial")
    assert engine.weight_transfer_status()["requires_recovery"] is True
    async with _policy_client(engine) as client:
        body = {"items": [{"robot_obs": {}}], "expected_policy_version": "0"}
        response = await client.post("/v1/realtime/batch_step", json=body)
        assert response.status_code == 503
        assert (await client.post("/start_weight_update", json={"update_id": "retry"})).status_code == 503
    submit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "option"),
    [
        ("Gr00tN1d7Pipeline", "noise"),
        ("Gr00tN1d7Pipeline", "num_inference_steps"),
        ("Cosmos3OmniDiffusersPipeline", "noise"),
        ("Cosmos3OmniDiffusersPipeline", "num_inference_steps"),
        ("Cosmos3OmniDiffusersPipeline", "seed"),
    ],
)
async def test_unsupported_policy_overrides_are_rejected(model, option, mocker, tmp_path):
    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name=model)
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value={})
    engine.generate = mocker.Mock()
    item: dict = {"robot_obs": {}}
    body: dict = {"items": [item]}
    if option == "noise":
        item["noise"] = [[0.1]]
    else:
        body[option] = 2
    async with _policy_client(engine) as client:
        reply = await client.post("/v1/realtime/batch_step", json=body)
    assert reply.status_code == 422
    assert option in reply.text
    engine.generate.assert_not_called()


@pytest.mark.asyncio
async def test_policy_spec_cached_before_idle_worker(mocker, tmp_path):
    async def outputs(*args):
        yield OmniRequestOutput.from_diffusion("rollout", images=[], multimodal_output={"actions": [[1]]})

    engine = get_async_omni_instance()
    engine._process_orchestrator_results = outputs
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    async with _policy_client(engine) as client:
        engine.get_policy_rollout_spec.assert_awaited_once_with()
        engine.get_policy_rollout_spec.side_effect = AssertionError("RPC before generate woke the idle worker")
        assert (await client.get("/v1/rl/capabilities")).json()["raw_batch"]
        data = _inputs()
        data.update(lang_tokens=[[0, 1]], lang_masks=[[True, True]])
        response = await client.post("/v1/realtime/batch_step", json={"preprocessed_inputs": data})
        assert response.status_code == 200, response.text
        assert response.json()["items"][0]["actions"] == [[1]]
        engine.get_policy_rollout_spec.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("specs", [[_SPEC, None], [_SPEC, {**_SPEC, "max_cameras": 3}], []])
async def test_inconsistent_policy_specs_fail_as_server_error(specs, mocker, tmp_path):
    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.engine.stage_configs = [mocker.Mock(stage_type="diffusion", weight_transfer_config=None)]
    engine.collective_rpc = mocker.AsyncMock(return_value=[specs])
    engine.generate = mocker.Mock()
    async with _policy_client(engine) as client:
        assert (await client.get("/v1/rl/capabilities")).status_code == 503
        response = await client.post("/v1/realtime/batch_step", json={"preprocessed_inputs": _inputs()})
        assert response.status_code == 503
        assert "replicas" in response.text
        engine.generate.assert_not_called()
    engine.collective_rpc.assert_awaited_once()


@pytest.mark.asyncio
async def test_inherited_policy_uses_pipeline_batch_schema_and_dict_actions(tmp_path):
    def validate(params, spec):
        rows = params.extra_args["preprocessed_inputs"].get("observations")
        if not rows:
            raise ValueError("Missing observations")
        return len(rows)

    class PolicyBase:
        policy_rollout_inputs = PolicyRolloutInputs(preprocessed=True, validate=validate)

    class CustomPipeline(PolicyBase):
        pass

    async def outputs(*args):
        actions = {"arm": np.arange(4).reshape(2, 1, 2), "gripper": np.array([[1], [2]])}
        yield OmniRequestOutput.from_diffusion(
            "rollout", images=[], multimodal_output={"actions": actions, "model_actions": actions}
        )

    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(
        model=str(tmp_path), custom_pipeline_args={"pipeline_class": CustomPipeline}
    )
    engine._process_orchestrator_results = outputs
    async with _policy_client(engine) as client:
        assert (await client.get("/v1/rl/capabilities")).json()["eval"]
        bad = await client.post("/v1/realtime/batch_step", json={"preprocessed_inputs": {}})
        assert bad.status_code == 400 and "Missing observations" in bad.text
        body = {"preprocessed_inputs": {"observations": [11, 12]}, "item_ids": ["right", "left"]}
        response = await client.post("/v1/realtime/batch_step", json=body)
        assert response.status_code == 200, response.text
        items = response.json()["items"]
        assert [row["item_id"] for row in items] == ["right", "left"]
        for field in ("actions", "model_actions"):
            assert items[0][field] == {"arm": [[0, 1]], "gripper": [1]}
            assert items[1][field] == {"arm": [[2, 3]], "gripper": [2]}


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("missing", ["chains", "transition_logprobs"])
async def test_incomplete_requested_trace_is_not_success(missing, batched, mocker, tmp_path):
    async def outputs(*args):
        payload = {"actions": [[1]], "chains": [[0, 1]], "transition_logprobs": [[0]]}
        del payload[missing]
        yield OmniRequestOutput.from_diffusion("rollout", images=[], multimodal_output=payload)

    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    engine._process_orchestrator_results = outputs
    async with _policy_client(engine) as client:
        body = {"preprocessed_inputs": _inputs(), "return_trajectory_latents": True, "batched_response": batched}
        response = await client.post("/v1/realtime/batch_step", json=body)
        assert response.status_code == 500
        assert missing in response.text


@pytest.mark.asyncio
async def test_step_noises_require_sigmas_before_dispatch(mocker, tmp_path):
    engine = get_async_omni_instance()
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(model=str(tmp_path), model_class_name="Pi05Pipeline")
    engine.get_policy_rollout_spec = mocker.AsyncMock(return_value=_SPEC)
    engine.generate = mocker.Mock()
    data = {**_inputs(), "step_noises": [[[[0.0]]], [[[0.5]]]]}
    async with _policy_client(engine) as client:
        response = await client.post("/v1/realtime/batch_step", json={"preprocessed_inputs": data})
    assert response.status_code == 400
    assert "step_noises require sigmas" in response.text
    engine.generate.assert_not_called()
