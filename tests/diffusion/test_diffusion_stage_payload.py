# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

HANDLE_KEY = DiffusionModelRunner._STAGE_PAYLOAD_HANDLE_KEY


class _FakeConnector:
    def abandon_get(self, get_key):
        pass

    def get_with_deadline(self, from_stage, to_stage, get_key, metadata=None, *, deadline):
        return self.get(from_stage, to_stage, get_key, metadata)

    def __init__(self, payload=None, *, raises=False, put_result=(True, 128, {"schema_version": 1})):
        self._payload = payload
        self._raises = raises
        self._put_result = put_result
        self.calls: list[tuple[str, str, str, object]] = []
        self.put_calls: list[tuple[str, str, str, object]] = []

    def get(self, from_stage, to_stage, get_key, metadata=None):
        self.calls.append((from_stage, to_stage, get_key, metadata))
        if self._raises:
            raise RuntimeError("transfer failed")
        if self._payload is None:
            return None
        return self._payload, 0

    def put(self, from_stage, to_stage, put_key, data):
        self.put_calls.append((from_stage, to_stage, put_key, data))
        if self._raises:
            raise RuntimeError("transfer failed")
        return self._put_result


class _FakeKVTransferManager:
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager

    _resolve_sender_info = OmniKVTransferManager._resolve_sender_info

    def __init__(self, connector, recv_stages=("0", "1"), send_stages=("0", "1")):
        self.config = SimpleNamespace(connector_config=None)
        self.connector = connector
        self.recv_stages = recv_stages
        self.send_stages = send_stages
        self.sender_info_calls: list[tuple[dict, str | None]] = []

    def update_sender_info(self, sender_info, sender_stage_id=None):
        self.sender_info_calls.append((sender_info, sender_stage_id))


def _make_runner(connector, *, payload_keys=("text_encoder_output",), optional_keys=(), recv_stages=("0", "1")):
    runner = object.__new__(DiffusionModelRunner)
    runner.od_config = SimpleNamespace(
        kv_transfer_config=None,
        cfg_kv_collect_func=None,
        stage_input_payload_keys=payload_keys,
        stage_input_optional_payload_keys=optional_keys,
        stage_id=1,
        diffusion_attention_schedule=None,
    )
    runner.device = torch.device("cpu")
    runner._local_rank = 0
    runner.pipeline = None
    runner.kv_transfer_manager = _FakeKVTransferManager(connector, recv_stages=recv_stages)
    runner.init_omni_connectors(runner.od_config, runner.kv_transfer_manager, synchronous=True)
    return runner


def _make_sender(connector, *, payload_keys=("prompt_embeds",), send_stages=("0", "1")):
    runner = object.__new__(DiffusionModelRunner)
    runner.od_config = SimpleNamespace(
        kv_transfer_config=None, cfg_kv_collect_func=None, stage_output_payload_keys=payload_keys, stage_id=0
    )
    runner.device = torch.device("cpu")
    runner.pipeline = None
    runner.kv_transfer_manager = _FakeKVTransferManager(connector, send_stages=send_stages)
    runner.init_omni_connectors(runner.od_config, runner.kv_transfer_manager, synchronous=True)
    return runner


def _make_output(**custom):
    return SimpleNamespace(custom_output=dict(custom))


def _make_request(prompt, *, request_id="req-7", kv_sender_info=None, payload_sender_info=None):
    return SimpleNamespace(
        prompt=prompt,
        request_id=request_id,
        kv_sender_info=kv_sender_info,
        payload_sender_info=payload_sender_info,
        mixfusion_info=None,
    )


def _conditioning():
    return {"text_encoder_output": {"hidden_states": torch.zeros(4, 8), "token_tags": torch.zeros(4)}}


@pytest.mark.parametrize("shard_size,replicate_size", [(4, 1), (1, 4), (2, 2)])
def test_standalone_hsdp_elects_one_payload_consumer(monkeypatch, shard_size, replicate_size):
    from vllm_omni.diffusion.distributed import parallel_state

    leaders = []
    for rank in range(shard_size * replicate_size):
        shard_group = SimpleNamespace(world_size=shard_size, rank_in_group=rank % shard_size)
        replicate_group = SimpleNamespace(world_size=replicate_size, rank_in_group=rank // shard_size)
        monkeypatch.setattr(parallel_state, "get_fs_group", lambda: shard_group)
        monkeypatch.setattr(parallel_state, "get_hsdp_replicate_group", lambda: replicate_group)
        monkeypatch.setattr(parallel_state, "get_sp_group", lambda: None)
        runner = _make_runner(_FakeConnector())
        monkeypatch.setattr(runner, "_get_local_tp_group", lambda: None)
        if runner.is_data_transfer_rank():
            leaders.append(rank)

    assert leaders == [0]


@pytest.mark.parametrize("shard_size,replicate_size", [(4, 1), (1, 4), (2, 2)])
@pytest.mark.parametrize("delivered", [True, False])
def test_standalone_hsdp_payload_fanout(monkeypatch, shard_size, replicate_size, delivered):
    from uuid import uuid4

    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

    packets = {}

    class MeshGroup:
        def __init__(self, dimension, peer_rank, rank, size):
            self.key = (dimension, peer_rank)
            self.rank_in_group = rank
            self.world_size = size

        def broadcast_object(self, value, src=0):
            if self.rank_in_group == src:
                packets[self.key, "delivered"] = value
            return packets[self.key, "delivered"]

        def broadcast_tensor_dict(self, value, src=0):
            if self.rank_in_group == src:
                packets[self.key, "payload"] = value
            return packets[self.key, "payload"]

    connector = SharedMemoryConnector({})
    request_id = f"hsdp-{uuid4().hex}"
    key = f"{request_id}_0_0"
    expected = torch.arange(8).reshape(2, 4)
    calls = []
    original_get = connector.get_with_deadline

    def tracked_get(*args, **kwargs):
        calls.append(rank)
        return original_get(*args, **kwargs)

    monkeypatch.setattr(connector, "get_with_deadline", tracked_get)
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: None)
    try:
        if delivered:
            assert connector.put("0", "1", key, {"encoder_output": expected})[0]
        for rank in range(shard_size * replicate_size):
            shard_rank = rank % shard_size
            replicate_rank = rank // shard_size
            shard_group = MeshGroup("shard", replicate_rank, shard_rank, shard_size)
            replicate_group = MeshGroup("replicate", shard_rank, replicate_rank, replicate_size)
            monkeypatch.setattr(parallel_state, "get_fs_group", lambda: shard_group)
            monkeypatch.setattr(parallel_state, "get_hsdp_replicate_group", lambda: replicate_group)
            runner = _make_runner(connector, payload_keys=("encoder_output",))
            monkeypatch.setattr(runner, "_get_local_tp_group", lambda: None)
            request = _make_request({"prompt": "test"}, request_id=request_id)
            if delivered:
                runner._maybe_recv_stage_payload(request)
                torch.testing.assert_close(request.prompt["additional_information"]["encoder_output"], expected)
            else:
                with pytest.raises(RuntimeError, match="Stage payload unavailable"):
                    runner._maybe_recv_stage_payload(request)
        assert set(calls) == {0}
        if delivered:
            assert calls == [0]
            assert connector.get("0", "1", key) is None
    finally:
        connector.close()


def test_key_convention_fetch_merges_into_additional_information():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector)
    req = _make_request({"prompt": "a cat"})

    runner._maybe_recv_stage_payload(req)

    assert connector.calls == [("0", "1", "req-7_0_0", None)]
    assert set(req.prompt["additional_information"]) == {"text_encoder_output"}
    assert req.prompt["additional_information"]["text_encoder_output"]["hidden_states"].shape == (4, 8)


@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.parametrize("with_embeddings", [False, True])
def test_wan_transport_requires_embeddings_but_defers_conditioning_validation(with_metadata, with_embeddings):
    from vllm_omni.model_executor.models.wan2_2.pipeline import WAN2_2_EG_PIPELINE

    payload = {}
    if with_embeddings:
        payload["prompt_embeds"] = torch.zeros(4, 8)
    if with_metadata:
        payload["wan_conditioning_metadata"] = {"has_image": False}
    connector = _FakeConnector(payload)
    runner = _make_runner(
        connector,
        payload_keys=WAN2_2_EG_PIPELINE.stages[1].stage_input_payload_keys,
        optional_keys=WAN2_2_EG_PIPELINE.stages[1].stage_input_optional_payload_keys,
    )
    req = _make_request({"prompt": "a cat"})

    if not with_embeddings:
        with pytest.raises(RuntimeError, match="prompt_embeds"):
            runner._maybe_recv_stage_payload(req)
    else:
        runner._maybe_recv_stage_payload(req)
        additional = req.prompt["additional_information"]
        torch.testing.assert_close(additional["prompt_embeds"], payload["prompt_embeds"])
        assert ("wan_conditioning_metadata" in additional) is with_metadata


@pytest.mark.parametrize("optional_keys", [(), ("metadata",)])
def test_transport_optional_keys_are_explicit_and_model_independent(optional_keys):
    runner = _make_runner(
        _FakeConnector({"embedding": torch.zeros(2)}),
        payload_keys=("embedding", "metadata"),
        optional_keys=optional_keys,
    )
    request = _make_request({"prompt": "test"})
    if optional_keys:
        runner._maybe_recv_stage_payload(request)
    else:
        with pytest.raises(RuntimeError, match="metadata"):
            runner._maybe_recv_stage_payload(request)


def test_wan_named_payload_keys_are_required_without_optional_declaration():
    runner = _make_runner(
        _FakeConnector({"prompt_embeds": torch.zeros(2)}), payload_keys=("prompt_embeds", "wan_conditioning_metadata")
    )
    with pytest.raises(RuntimeError, match="wan_conditioning_metadata"):
        runner._maybe_recv_stage_payload(_make_request({"prompt": "test"}))


def test_handle_path_uses_its_own_key_and_metadata():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector, payload_keys=())
    handle = {
        "key": "custom-key",
        "from_stage": "3",
        "to_stage": "4",
        "metadata": {"schema_version": 1},
    }
    req = _make_request({"prompt": "a cat", HANDLE_KEY: handle})

    runner._maybe_recv_stage_payload(req)

    assert connector.calls == [("3", "4", "custom-key", {"schema_version": 1})]
    # The handle is transport bookkeeping and must not reach the pipeline.
    assert HANDLE_KEY not in req.prompt
    assert "text_encoder_output" in req.prompt["additional_information"]


def test_receive_retries_until_producer_publishes(monkeypatch):
    connector = _FakeConnector(_conditioning())
    get = connector.get
    attempts = []

    def delayed_get(*args, **kwargs):
        attempts.append(args)
        return get(*args, **kwargs) if len(attempts) == 3 else None

    monkeypatch.setattr(connector, "get", delayed_get)
    runner = _make_runner(connector)
    request = _make_request({"prompt": "a cat"})

    runner._maybe_recv_stage_payload(request)

    assert len(attempts) == 3
    assert "text_encoder_output" in request.prompt["additional_information"]


def test_receive_retry_budget_preserves_inline_payload(monkeypatch):
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport

    clock = [0.0]

    def advance(duration):
        clock[0] += duration

    monkeypatch.setattr(
        omni_connector_payload_transport, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=advance)
    )
    connector = _FakeConnector(None)
    runner = _make_runner(connector)
    inline = _conditioning()
    request = _make_request({"additional_information": inline})

    runner._maybe_recv_stage_payload(request)

    assert 1 < len(connector.calls) <= 41
    assert clock[0] == pytest.approx(2.0)
    assert request.prompt["additional_information"] is inline


def test_stage_without_declared_keys_never_touches_the_connector():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector, payload_keys=())
    req = _make_request({"prompt": "a cat"})

    runner._maybe_recv_stage_payload(req)

    assert connector.calls == []
    assert "additional_information" not in req.prompt


def test_undeclared_payload_keys_are_dropped():
    connector = _FakeConnector({**_conditioning(), "debug_blob": torch.zeros(2)})
    runner = _make_runner(connector)
    req = _make_request({"prompt": "a cat"})

    runner._maybe_recv_stage_payload(req)

    assert set(req.prompt["additional_information"]) == {"text_encoder_output"}


@pytest.mark.parametrize(
    "connector",
    [
        _FakeConnector(None),
        _FakeConnector(raises=True),
        _FakeConnector("not-a-dict"),
    ],
    ids=["missing", "raises", "wrong_type"],
)
def test_failed_transfer_falls_back_to_the_inline_prompt(connector):
    runner = _make_runner(connector)
    inline = {"text_encoder_output": {"hidden_states": torch.ones(2, 8)}}
    req = _make_request({"prompt": "a cat", "additional_information": dict(inline)})

    runner._maybe_recv_stage_payload(req)

    assert torch.equal(
        req.prompt["additional_information"]["text_encoder_output"]["hidden_states"],
        inline["text_encoder_output"]["hidden_states"],
    )


def test_legacy_sender_info_is_passed_as_request_metadata():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector)
    req = _make_request({"prompt": "a cat"}, kv_sender_info={0: {"host": "10.0.0.1", "zmq_port": 50171}})

    runner._maybe_recv_stage_payload(req)

    assert runner.kv_transfer_manager.sender_info_calls == []
    assert connector.calls[0][3] == {"source_host": "10.0.0.1", "source_port": 50171}


def test_payload_sender_info_overrides_kv_sender_info_for_full_payloads():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector)
    req = _make_request(
        {"prompt": "a cat"},
        kv_sender_info={0: {"host": "10.0.0.1", "zmq_port": 50171}},
        payload_sender_info={"host": "10.0.0.1", "zmq_port": 50071},
    )

    runner._maybe_recv_stage_payload(req)

    assert runner.kv_transfer_manager.sender_info_calls == []
    assert connector.calls[0][3] == {"source_host": "10.0.0.1", "source_port": 50071}


def test_synchronous_receive_keeps_endpoints_request_scoped_and_uses_external_ids():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector, recv_stages=("2", "5"))
    for index in range(2):
        request = _make_request(
            {},
            request_id=f"internal-{index}",
            payload_sender_info={"host": f"10.0.0.{index + 1}", "zmq_port": 50071 + index},
        )
        request.external_req_id = f"external-{index}"
        runner._maybe_recv_stage_payload(request)
        assert "text_encoder_output" in request.prompt["additional_information"]
    assert connector.calls == [
        ("2", "5", "external-0_2_0", {"source_host": "10.0.0.1", "source_port": 50071}),
        ("2", "5", "external-1_2_0", {"source_host": "10.0.0.2", "source_port": 50072}),
    ]
    assert runner.kv_transfer_manager.sender_info_calls == []
    assert runner._pending_load_reqs == {}
    assert runner._get_req_chunk == {}


@pytest.mark.parametrize("stage_key", [2, "2"])
@pytest.mark.parametrize("use_handle", [False, True])
def test_sender_map_selects_actual_source_stage(stage_key, use_handle):
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector, recv_stages=("0" if use_handle else "2", "5"))
    prompt = {}
    if use_handle:
        prompt[HANDLE_KEY] = {"key": "explicit", "from_stage": "2", "to_stage": "5"}
    request = _make_request(
        prompt,
        payload_sender_info={
            "0": {"host": "wrong", "zmq_port": 50000},
            stage_key: {"host": "right", "zmq_port": 50002},
        },
    )
    runner._maybe_recv_stage_payload(request)
    assert connector.calls[0][0:2] == ("2", "5")
    assert connector.calls[0][3] == {"source_host": "right", "source_port": 50002}


def test_tp_payload_is_fetched_once_by_leader_and_broadcast_to_followers():
    connector = _FakeConnector(_conditioning())
    state = {}

    class _FakeTPGroup:
        world_size = 4

        def __init__(self, rank):
            self.rank_in_group = rank

        def broadcast_object(self, value, src=0):
            if self.rank_in_group == src:
                state["delivered"] = value
            return state["delivered"]

        def broadcast_tensor_dict(self, value, src=0):
            if self.rank_in_group == src:
                state["payload"] = value
            return state["payload"]

    leader = _make_runner(connector)
    leader._local_rank = 0
    leader._get_local_tp_group = lambda: _FakeTPGroup(0)
    follower = _make_runner(connector)
    follower._local_rank = 1
    follower._get_local_tp_group = lambda: _FakeTPGroup(1)

    leader_req = _make_request({"prompt": "a cat"})
    follower_req = _make_request({"prompt": "a cat"})
    leader._maybe_recv_stage_payload(leader_req)
    follower._maybe_recv_stage_payload(follower_req)

    assert len(connector.calls) == 1
    leader_output = leader_req.prompt["additional_information"]["text_encoder_output"]["hidden_states"]
    follower_output = follower_req.prompt["additional_information"]["text_encoder_output"]["hidden_states"]
    assert torch.equal(leader_output, follower_output)


def test_tp_payload_miss_is_broadcast_without_follower_connector_access():
    connector = _FakeConnector(None)
    state = {}

    class _FakeTPGroup:
        world_size = 2

        def __init__(self, rank):
            self.rank_in_group = rank

        def broadcast_object(self, value, src=0):
            if self.rank_in_group == src:
                state["delivered"] = value
            return state["delivered"]

        def broadcast_tensor_dict(self, value, src=0):
            raise AssertionError("missing payload must not be broadcast")

    leader = _make_runner(connector)
    leader._get_local_tp_group = lambda: _FakeTPGroup(0)
    follower = _make_runner(connector)
    follower._local_rank = 1
    follower._get_local_tp_group = lambda: _FakeTPGroup(1)

    with pytest.raises(RuntimeError, match="Stage payload unavailable"):
        leader._maybe_recv_stage_payload(_make_request({"prompt": "a cat"}))
    with pytest.raises(RuntimeError, match="Stage payload unavailable"):
        follower._maybe_recv_stage_payload(_make_request({"prompt": "a cat"}))

    assert 1 < len(connector.calls) <= 41


def test_sp_payload_is_fetched_once_by_leader_and_broadcast_to_followers():
    connector = _FakeConnector(_conditioning())
    state = {}

    class _FakeSPGroup:
        world_size = 4

        def __init__(self, rank):
            self.rank_in_group = rank

        def broadcast_object(self, value, src=0):
            if self.rank_in_group == src:
                state["delivered"] = value
            return state["delivered"]

        def broadcast_tensor_dict(self, value, src=0):
            if self.rank_in_group == src:
                state["payload"] = value
            return state["payload"]

    leader = _make_runner(connector)
    leader._get_local_tp_group = lambda: None
    leader._stage_payload_broadcast_groups = lambda: (_FakeSPGroup(0),)
    follower = _make_runner(connector)
    follower._local_rank = 1
    follower._get_local_tp_group = lambda: None
    follower._stage_payload_broadcast_groups = lambda: (_FakeSPGroup(1),)

    leader_req = _make_request({"prompt": "a cat"})
    follower_req = _make_request({"prompt": "a cat"})
    leader._maybe_recv_stage_payload(leader_req)
    follower._maybe_recv_stage_payload(follower_req)

    assert len(connector.calls) == 1
    leader_output = leader_req.prompt["additional_information"]["text_encoder_output"]["hidden_states"]
    follower_output = follower_req.prompt["additional_information"]["text_encoder_output"]["hidden_states"]
    assert torch.equal(leader_output, follower_output)


def test_missing_incoming_edge_is_reported_not_fetched():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector, recv_stages=(None, None))
    req = _make_request({"prompt": "a cat"})

    with pytest.raises(RuntimeError, match="no incoming edge"):
        runner._maybe_recv_stage_payload(req)

    assert connector.calls == []
    assert "additional_information" not in req.prompt


@pytest.mark.parametrize("delivered", [True, False])
def test_payload_reaches_full_tp_sp_grid_once(monkeypatch, delivered):
    from vllm_omni.diffusion.distributed import parallel_state

    connector = _FakeConnector(_conditioning() if delivered else None)
    packets = {}

    class GridGroup:
        world_size = 2

        def __init__(self, dimension, peer_rank, rank):
            self.key = (dimension, peer_rank)
            self.rank_in_group = rank

        def broadcast_object(self, value, src=0):
            if self.rank_in_group == src:
                packets[self.key, "delivered"] = value
            return packets[self.key, "delivered"]

        def broadcast_tensor_dict(self, value, src=0):
            if self.rank_in_group == src:
                packets[self.key, "payload"] = value
            return packets[self.key, "payload"]

    for sp_rank in range(2):
        for tp_rank in range(2):
            runner = _make_runner(connector)
            tp_group = GridGroup("tp", sp_rank, tp_rank)
            sp_group = GridGroup("sp", tp_rank, sp_rank)
            monkeypatch.setattr(runner, "_get_local_tp_group", lambda: tp_group)
            monkeypatch.setattr(parallel_state, "get_sp_group", lambda: sp_group)
            request = _make_request({"prompt": "a cat"})

            if delivered:
                runner._maybe_recv_stage_payload(request)
                output = request.prompt["additional_information"]["text_encoder_output"]
                assert torch.equal(output["hidden_states"], connector._payload["text_encoder_output"]["hidden_states"])
            else:
                with pytest.raises(RuntimeError, match="Stage payload unavailable"):
                    runner._maybe_recv_stage_payload(request)
    if delivered:
        assert len(connector.calls) == 1
    else:
        assert 1 < len(connector.calls) <= 41


def test_native_kv_runner_keeps_synchronous_payload_transport(monkeypatch):
    from unittest.mock import Mock

    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_module

    connector = _FakeConnector(_conditioning())
    manager = _FakeKVTransferManager(connector)
    config = SimpleNamespace(
        cfg_kv_collect_func=None,
        stage_input_payload_keys=("text_encoder_output",),
        stage_input_optional_payload_keys=(),
        stage_id=1,
        kv_transfer_config=object(),
    )
    monkeypatch.setattr(runner_module.OmniKVTransferManager, "from_od_config", lambda config: manager)
    monkeypatch.setattr(runner_module, "DiffusionKVModelRunnerBackend", Mock())
    runner = DiffusionModelRunner(SimpleNamespace(), config, torch.device("cpu"))
    runner._initialize_generator = Mock()
    request = _make_request({"prompt": "a cat"})
    request.sampling_params = SimpleNamespace()

    runner._prepare_request_for_forward(request, od_config=config)

    assert runner.kv_transfer_manager is None
    assert runner._kv_transfer_manager is manager
    assert runner._kv_connector is None
    assert not runner._kv_prefetch_enabled
    assert len(connector.calls) == 1
    assert "text_encoder_output" in request.prompt["additional_information"]
    runner._initialize_generator.assert_called_once_with(request.sampling_params)


def test_step_mode_receives_payload_before_kv_and_reuses_cached_state():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector)
    runner.state_cache = {}
    request = _make_request({"prompt": "a cat"})
    request.sampling_params = SimpleNamespace(attention_schedule=None, attention_sigma_schedule=None)
    kv_calls = []

    def receive_kv(state_request, **kwargs):
        assert "text_encoder_output" in state_request.prompt["additional_information"]
        kv_calls.append(state_request.request_id)

    runner.kv_transfer_manager.receive_multi_kv_cache_distributed = receive_kv
    scheduled = DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    states, new_ids = runner._update_states(scheduled)
    assert new_ids == [request.request_id]
    assert states[0].prompt is request.prompt
    assert len(connector.calls) == 1
    assert kv_calls == [request.request_id]

    scheduled = DiffusionSchedulerOutput(
        step_id=1,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(request_ids=[request.request_id]),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    cached_states, new_ids = runner._update_states(scheduled)
    assert cached_states == states
    assert new_ids == []
    assert len(connector.calls) == 1
    assert kv_calls == [request.request_id]


def test_non_dict_prompt_is_left_alone():
    connector = _FakeConnector(_conditioning())
    runner = _make_runner(connector)
    req = _make_request("a cat")

    runner._maybe_recv_stage_payload(req)

    assert connector.calls == []
    assert req.prompt == "a cat"


@pytest.mark.parametrize("request_id", ["dummy_req_id", "dummy_req_id/profile"])
def test_warmup_never_receives_or_publishes_payload(request_id):
    connector = _FakeConnector(raises=True)
    request = _make_request({}, request_id=request_id)
    receiver = _make_runner(connector)
    receiver._maybe_recv_stage_payload(request)
    sender = _make_sender(connector)
    sender._maybe_send_stage_payload([request], [_make_output(prompt_embeds=torch.ones(1))])
    assert connector.calls == []
    assert connector.put_calls == []


def test_dlo_warmup_bypasses_dp_payload_routing(monkeypatch):
    from contextlib import nullcontext

    from vllm_omni.diffusion.data import DiffusionOutput, DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
    from vllm_omni.diffusion.worker import diffusion_worker
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    config = OmniDiffusionConfig(
        parallel_config=DiffusionParallelConfig(data_parallel_size=2),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
        stage_input_payload_keys=["encoded"],
    )
    request = OmniDiffusionRequest("warmup", OmniDiffusionSamplingParams(), DUMMY_DIFFUSION_REQUEST_ID)
    runner = _make_runner(_FakeConnector(raises=True))

    def execute_model(req, **kwargs):
        runner._maybe_recv_stage_payload(req)
        return DiffusionOutput()

    def unexpected_dp_group():
        pytest.fail("A pure warmup request entered DP payload routing")

    monkeypatch.setattr(diffusion_worker, "get_dp_group", unexpected_dp_group)
    worker = object.__new__(diffusion_worker.DiffusionWorker)
    worker.model_runner = SimpleNamespace(execute_model=execute_model)
    worker.lora_manager = None
    worker._flashinfer_autotune_context = lambda requests: nullcontext()

    assert worker.execute_model(request, config).error is None


@pytest.mark.parametrize("inline", [{}, {"text_encoder_output": None}])
def test_failed_transfer_requires_complete_inline_payload(inline):
    runner = _make_runner(_FakeConnector(raises=True))
    with pytest.raises(RuntimeError, match="missing keys.*text_encoder_output"):
        runner._maybe_recv_stage_payload(_make_request({"additional_information": inline}))


def test_send_puts_declared_keys_and_attaches_a_handle():
    connector = _FakeConnector()
    runner = _make_sender(connector)
    req = _make_request({"prompt": "a cat"})
    output = _make_output(prompt_embeds=torch.zeros(2, 8), latents=torch.zeros(1, 4))

    runner._maybe_send_stage_payload([req], [output])

    from_stage, to_stage, put_key, data = connector.put_calls[0]
    assert (from_stage, to_stage, put_key) == ("0", "1", "req-7_0_0")
    # Only declared keys travel over the connector.
    assert isinstance(data, dict)
    assert set(data) == {"prompt_embeds"}
    handle = output.custom_output[HANDLE_KEY]
    assert handle["key"] == "req-7_0_0"
    assert handle["metadata"] == {"schema_version": 1}
    assert handle["payload_keys"] == ["prompt_embeds"]
    assert handle["size_bytes"] == 128
    # Transferred keys must not also travel inline through the orchestrator.
    assert "prompt_embeds" not in output.custom_output
    # Undeclared keys are untouched.
    assert "latents" in output.custom_output


def test_send_key_matches_the_receive_key_convention():
    sender_connector = _FakeConnector()
    sender = _make_sender(sender_connector)
    req = _make_request({"prompt": "a cat"})
    sender._maybe_send_stage_payload([req], [_make_output(prompt_embeds=torch.zeros(2, 8))])

    recv_connector = _FakeConnector(_conditioning())
    receiver = _make_runner(recv_connector)
    receiver._maybe_recv_stage_payload(_make_request({"prompt": "a cat"}))

    assert sender_connector.put_calls[0][2] == recv_connector.calls[0][2]


@pytest.mark.parametrize("has_image", [False, True])
def test_wan_conditioning_and_metadata_share_connector_lifecycle(has_image):
    from vllm_omni.model_executor.models.wan2_2.pipeline import WAN2_2_EGD_PIPELINE

    keys = WAN2_2_EGD_PIPELINE.stages[0].stage_output_payload_keys
    payload = {
        "prompt_embeds": torch.zeros(2, 8),
        "wan_conditioning_metadata": {"version": 1, "has_image": has_image},
    }
    if has_image:
        payload["wan_image_condition"] = torch.ones(1, 4, 1, 2, 4)
    sender_connector = _FakeConnector()
    sender = _make_sender(sender_connector, payload_keys=keys)
    output = _make_output(**payload)
    sender._maybe_send_stage_payload([_make_request({"prompt": "a cat"})], [output])

    sent = sender_connector.put_calls[0][3]
    assert isinstance(sent, dict)
    assert set(sent) == set(payload)
    assert set(output.custom_output) == {HANDLE_KEY}
    receiver = _make_runner(
        _FakeConnector(sent),
        payload_keys=keys,
        optional_keys=WAN2_2_EGD_PIPELINE.stages[1].stage_input_optional_payload_keys,
    )
    request = _make_request({"prompt": "a cat", HANDLE_KEY: output.custom_output[HANDLE_KEY]})
    receiver._maybe_recv_stage_payload(request)
    received = request.prompt["additional_information"]
    assert set(received) == set(payload)
    assert received["wan_conditioning_metadata"] == payload["wan_conditioning_metadata"]
    if has_image:
        torch.testing.assert_close(received["wan_image_condition"], payload["wan_image_condition"])
    assert HANDLE_KEY not in request.prompt


def test_stage_without_declared_output_keys_never_puts():
    connector = _FakeConnector()
    runner = _make_sender(connector, payload_keys=())
    output = _make_output(prompt_embeds=torch.zeros(2, 8))

    runner._maybe_send_stage_payload([_make_request({"prompt": "a cat"})], [output])

    assert connector.put_calls == []
    assert HANDLE_KEY not in output.custom_output


def test_missing_outgoing_edge_is_reported_not_sent():
    connector = _FakeConnector()
    runner = _make_sender(connector, send_stages=(None, None))
    output = _make_output(prompt_embeds=torch.zeros(2, 8))

    runner._maybe_send_stage_payload([_make_request({"prompt": "a cat"})], [output])

    assert connector.put_calls == []
    assert HANDLE_KEY not in output.custom_output


def test_output_without_the_declared_keys_is_skipped():
    connector = _FakeConnector()
    runner = _make_sender(connector)
    output = _make_output(latents=torch.zeros(1, 4))

    runner._maybe_send_stage_payload([_make_request({"prompt": "a cat"})], [output])

    assert connector.put_calls == []
    assert HANDLE_KEY not in output.custom_output


@pytest.mark.parametrize("custom", [None, ["prompt_embeds"]])
def test_repeat_rank_leaves_non_dict_custom_output_untouched(custom):
    from vllm_omni.diffusion.worker.stage_payload import DPStagePayloadRoute

    connector = _FakeConnector()
    runner = _make_sender(connector)
    output = SimpleNamespace(custom_output=custom)

    with DPStagePayloadRoute(source_rank=0, repeat_ranks=range(0), receives_input=False).bind():
        runner._maybe_send_stage_payload([_make_request({})], [output])

    assert output.custom_output is custom
    assert connector.put_calls == []


@pytest.mark.parametrize(
    "connector",
    [
        _FakeConnector(raises=True),
        _FakeConnector(put_result=(False, 0, None)),
    ],
    ids=["raises", "rejected"],
)
def test_failed_send_leaves_the_inline_payload_unannotated(connector):
    runner = _make_sender(connector)
    output = _make_output(prompt_embeds=torch.zeros(2, 8))

    runner._maybe_send_stage_payload([_make_request({"prompt": "a cat"})], [output])

    assert HANDLE_KEY not in output.custom_output
    assert "prompt_embeds" in output.custom_output


class _FakeTPGroup:
    def __init__(self, rank_in_group, world_size=2):
        self.rank_in_group = rank_in_group
        self.world_size = world_size
        self.broadcast_calls: list[object] = []
        self.leader_packet: object = None

    def broadcast_object(self, obj, src=0):
        self.broadcast_calls.append(obj)
        return obj if self.rank_in_group == src else self.leader_packet


@pytest.mark.parametrize("rank_in_group", [0, 1], ids=["leader", "follower"])
def test_send_puts_only_on_the_tp_leader(monkeypatch, rank_in_group):
    connector = _FakeConnector()
    runner = _make_sender(connector)
    tp_group = _FakeTPGroup(rank_in_group)
    expected_handle = {
        "key": "req-7_0_0",
        "from_stage": "0",
        "to_stage": "1",
        "size_bytes": 128,
        "metadata": {"schema_version": 1},
        "payload_keys": ["prompt_embeds"],
    }
    tp_group.leader_packet = {"req-7": expected_handle}
    monkeypatch.setattr(DiffusionModelRunner, "_get_local_tp_group", staticmethod(lambda: tp_group))
    output = _make_output(prompt_embeds=torch.zeros(2, 8))

    runner._maybe_send_stage_payload([_make_request({"prompt": "a cat"})], [output])

    assert len(connector.put_calls) == (1 if rank_in_group == 0 else 0)
    # Every rank ends up reporting the same handle, leader or not.
    assert output.custom_output[HANDLE_KEY] == expected_handle
    # ...and every rank drops the inline copy, not just the sender.
    assert "prompt_embeds" not in output.custom_output
    assert len(tp_group.broadcast_calls) == 1


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("accepted", [True, False])
def test_send_elects_one_tp_sp_leader(monkeypatch, tp_size, accepted):
    from vllm_omni.diffusion.distributed import parallel_state

    connector = _FakeConnector(put_result=(accepted, 128, {"schema_version": 1}))
    packets = {}
    outputs = []

    class GridGroup:
        def __init__(self, dimension, peer_rank, rank, world_size):
            self.key = (dimension, peer_rank)
            self.rank_in_group = rank
            self.world_size = world_size

        def broadcast_object(self, value, src=0):
            if self.rank_in_group == src:
                packets[self.key] = value
            return packets[self.key]

    for sp_rank in range(2):
        for tp_rank in range(tp_size):
            runner = _make_sender(connector)
            tp_group = GridGroup("tp", sp_rank, tp_rank, tp_size)
            sp_group = GridGroup("sp", tp_rank, sp_rank, 2)
            monkeypatch.setattr(runner, "_get_local_tp_group", lambda: tp_group)
            monkeypatch.setattr(parallel_state, "get_sp_group", lambda: sp_group)
            output = _make_output(prompt_embeds=torch.zeros(2, 8))

            runner._maybe_send_stage_payload([_make_request({})], [output])

            outputs.append(output.custom_output)
            assert (HANDLE_KEY in output.custom_output) == accepted
            assert ("prompt_embeds" in output.custom_output) != accepted

    assert len(connector.put_calls) == 1
    if accepted:
        assert all(output[HANDLE_KEY] == outputs[0][HANDLE_KEY] for output in outputs)


def test_dp_stage_payload_consensus_failure_is_fatal(monkeypatch):
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.distributed.errors import DistributedExecutionError
    from vllm_omni.diffusion.worker.stage_payload import DPStagePayloadRoute

    def fail_consensus(*args, **kwargs):
        raise RuntimeError("world group disconnected")

    group = SimpleNamespace(world_size=2, cpu_group=object())
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: group)
    monkeypatch.setattr(torch.distributed, "all_gather_object", fail_consensus)
    runner = _make_runner(_FakeConnector(_conditioning()))
    runner.od_config.dist_timeout = 1
    with DPStagePayloadRoute(None, range(0), True).bind(), pytest.raises(DistributedExecutionError):
        runner._maybe_recv_stage_payload(_make_request({}))


def _dp_connector_worker(rank, directory, prefix, dp_size, tp_size):
    from contextlib import nullcontext
    from datetime import timedelta

    import torch.distributed as dist

    from vllm_omni.diffusion.data import DiffusionOutput, DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.distributed.errors import DistributedExecutionError
    from vllm_omni.diffusion.executor.ray_executor import RayDiffusionWorkerWrapper
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, WorkerProc, WorkerWrapperBase
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.platforms import current_omni_platform

    size = dp_size * tp_size
    dist.init_process_group(
        "gloo", init_method=f"file://{directory}/rdv", rank=rank, world_size=size, timeout=timedelta(seconds=20)
    )
    parallel_state.init_distributed_environment(world_size=size, rank=rank, local_rank=rank, backend="gloo")
    parallel_state.initialize_model_parallel(data_parallel_size=dp_size, tensor_parallel_size=tp_size, backend="gloo")
    dp_rank = parallel_state.get_data_parallel_rank()
    config = OmniDiffusionConfig(
        model=str(directory),
        parallel_config=DiffusionParallelConfig(data_parallel_size=dp_size, tensor_parallel_size=tp_size),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
        dist_timeout=1,
        stage_id=1,
        stage_input_payload_keys=["encoded"],
        stage_output_payload_keys=["decoded"],
        omni_kv_config={
            "stage_id": 1,
            "omni_from_stage": "1",
            "omni_to_stage": "2",
            "engine_input_source": [0],
            "connector_config": {"type": "SharedMemoryConnector"},
        },
    )
    manager = OmniKVTransferManager.from_od_config(config)
    runner = object.__new__(DiffusionModelRunner)
    runner.od_config = config
    runner.device = torch.device("cpu")

    def forward(batch):
        value = batch.prompts[0]["additional_information"]["encoded"]["value"][0]
        return DiffusionOutput(output=value, custom_output={"decoded": value})

    runner.pipeline = SimpleNamespace(
        device=runner.device,
        forward=forward,
    )
    runner.init_omni_connectors(config, manager, synchronous=True)
    runner.kv_transfer_manager = runner.cache_backend = runner.vllm_config = None
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = runner
    worker.lora_manager = None
    worker._get_profiler = lambda: None
    worker._flashinfer_autotune_context = lambda requests: nullcontext()
    wrapper = object.__new__(WorkerWrapperBase)
    wrapper.worker = worker
    actor = RayDiffusionWorkerWrapper(rank)
    actor.worker = wrapper
    producer = SharedMemoryConnector({}) if rank == 0 else None
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(current_omni_platform, "reset_peak_memory_stats", lambda: None)
            patch.setattr(runner, "_sample_peak_memory_mb", lambda: 0.0)
            turns = [(dp_size, False), (1, False), (2, True), (2, False)]
            if dp_size == 4:
                turns.append((3, False))
            for turn, (count, missing) in enumerate(turns):
                requests = []
                for index in range(count):
                    request_id = f"{prefix}-{turn}-{index}"
                    req = OmniDiffusionRequest({"prompt": request_id}, OmniDiffusionSamplingParams(seed=1), request_id)
                    requests.append(NewRequestData(request_id, req))
                    if producer and not (missing and index == 1):
                        payload = {"encoded": {"value": [torch.tensor([turn, index])]}}
                        assert producer.put("0", "1", request_id + "_0_0", payload)[0]
                dist.barrier()
                envelope = requests[0].req if count == 1 else requests
                before = manager.connector.health()
                reply = actor.execute_rpc("execute_model", args=(envelope, config), exec_all_ranks=True)
                output = reply["result"]
                if count > 1:
                    output = output["output"]
                if missing:
                    assert "Stage payload unavailable" in output.error
                    assert (requests[1].request_id in output.error) == (dp_rank % count == 1)
                    assert output.output is None
                    assert manager.connector.health()["puts"] == before["puts"]
                else:
                    after = manager.connector.health()
                    transfers = int(dp_rank < count and runner.is_data_transfer_rank())
                    assert after["gets"] - before["gets"] == transfers
                    assert after["puts"] - before["puts"] == transfers
                    assert output.output.tolist() == [turn, dp_rank % count]
                    if dp_rank < count:
                        handle = output.custom_output[HANDLE_KEY]
                        if runner.is_data_transfer_rank():
                            delivered, _ = manager.connector.get("1", "2", handle["key"], handle["metadata"])
                            assert delivered["decoded"].tolist() == [turn, dp_rank]
                    else:
                        assert HANDLE_KEY not in output.custom_output
                        assert "decoded" not in output.custom_output

            if dp_size == 4:
                dp = parallel_state.get_dp_group()
                send_object = dp.send_object

                def interrupt_transfer(obj, dst, **kwargs):
                    send_object(obj, dst=dst, **kwargs)
                    if dst == 2:
                        raise RuntimeError("interrupted after metadata")

                patch.setattr(dp, "send_object", interrupt_transfer)
                patch.setattr(runner.pipeline, "forward", lambda _: pytest.fail("Forward ran after a failed transfer"))
                request_id = f"{prefix}-interrupted"
                req = OmniDiffusionRequest({"prompt": request_id}, OmniDiffusionSamplingParams(seed=1), request_id)
                if producer:
                    payload = {"encoded": {"value": [torch.tensor([0, 0])]}}
                    assert producer.put("0", "1", request_id + "_0_0", payload)[0]
                dist.barrier()
                proc = object.__new__(WorkerProc)
                proc.worker = wrapper
                proc.gpu_id = rank
                proc.od_config = config
                proc.result_mq = None
                proc._wait_chunk_outputs = lambda: True
                with pytest.raises(DistributedExecutionError, match="interrupted after metadata"):
                    proc._execute_rpc({"method": "execute_model", "args": (req, config), "exec_all_ranks": True})
                dist.barrier()
    finally:
        if producer:
            producer.close()
        manager.connector.close()
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_env()


@pytest.mark.parametrize(("dp_size", "tp_size"), [(4, 1), (2, 2)])
def test_dp_workers_share_one_connector_read_per_dispatched_request(tmp_path, dp_size, tp_size):
    import time
    from uuid import uuid4

    processes = torch.multiprocessing.spawn(
        _dp_connector_worker, args=(tmp_path, uuid4().hex, dp_size, tp_size), nprocs=dp_size * tp_size, join=False
    )
    deadline = time.monotonic() + 150
    try:
        while not processes.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("DP stage-payload workers did not finish within 150 seconds")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
