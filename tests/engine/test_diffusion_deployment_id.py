# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deployment identity survives diffusion orchestration and worker transport."""

import copy
from dataclasses import fields
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace

import msgspec
import pytest
from omegaconf import OmegaConf
from vllm.utils.network_utils import get_open_port

from tests.helpers.stage_metadata import make_stage_metadata
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.engine import stage_engine_startup, stage_init_utils
from vllm_omni.engine.stage_init_utils import ReplicaInitPlan
from vllm_omni.engine.stage_runtime import DistStageRuntime, StageRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_deployment_id_is_internal_and_survives_worker_transport():
    config = OmniDiffusionConfig(model=None)
    assert config.deployment_id is None
    assert fields(config)[-1].name == "deployment_id"
    original = copy.deepcopy(config)
    config.deployment_id = "a" * 32
    assert config == original
    assert "deployment_id" not in repr(config)
    for transported in (copy.deepcopy(config), ForkingPickler.loads(ForkingPickler.dumps(config))):
        assert transported.deployment_id == "a" * 32


@pytest.mark.parametrize(
    ("constructor", "error"),
    [(OmniDiffusionConfig, TypeError), (OmniDiffusionConfig.from_kwargs, ValueError)],
)
def test_deployment_id_rejects_constructor_injection(constructor, error):
    with pytest.raises(error, match="deployment_id"):
        constructor(model=None, deployment_id="a" * 32)


def test_yaml_cannot_supply_internal_identity(tmp_path):
    config_path = tmp_path / "diffusion.yaml"
    config_path.write_text("deployment_id: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n")
    with pytest.raises(ValueError, match="deployment_id"):
        OmniDiffusionConfig.from_kwargs(**OmegaConf.load(config_path))


@pytest.mark.parametrize("runtime_class", [StageRuntime, DistStageRuntime])
@pytest.mark.parametrize("num_replicas", [1, 2])
def test_runtime_identity_is_unique_and_reaches_local_clients(monkeypatch, runtime_class, num_replicas):
    from vllm_omni.diffusion import stage_diffusion_client

    stage_cfg = SimpleNamespace(engine_args={}, runtime={"devices": "0"})
    kwargs = (
        dict(single_stage_id_filter=None, omni_master_address="127.0.0.1", omni_master_port=15000)
        if runtime_class is DistStageRuntime
        else {}
    )
    runtime = runtime_class([stage_cfg], "unused", None, stage_init_timeout=10, async_chunk=False, **kwargs)
    other = runtime_class([stage_cfg], "unused", None, stage_init_timeout=10, async_chunk=False, **kwargs)
    identity = runtime._deployment_id
    assert len(identity) == 32 and set(identity) <= set("0123456789abcdef")
    assert identity != other._deployment_id
    config = OmniDiffusionConfig(model=None)
    monkeypatch.setattr(stage_init_utils, "build_diffusion_config", lambda *args: config)
    observed = []

    def create_client(model, od_config, metadata, timeout, use_inline):
        observed.append((od_config.deployment_id, use_inline))
        return object()

    monkeypatch.setattr(stage_diffusion_client, "create_diffusion_client", create_client)
    for replica_id in range(num_replicas):
        plan = ReplicaInitPlan(
            replica_id=replica_id,
            num_replicas=num_replicas,
            launch_mode="local",
            stage_cfg=stage_cfg,
            metadata=make_stage_metadata(stage_type="diffusion", runtime_cfg=stage_cfg.runtime),
            stage_connector_spec={},
            omni_kv_connector=(None, None, None),
        )
        runtime._initialize_local_diffusion_replica(plan, 10)
    assert observed == [(identity, num_replicas == 1)] * num_replicas
    assert runtime._deployment_id == identity


@pytest.fixture
def master_server(monkeypatch):
    from vllm_omni.distributed import omni_coordinator

    monkeypatch.setattr(
        omni_coordinator, "OmniCoordinatorRuntime", lambda **kwargs: SimpleNamespace(router_address=None)
    )
    runtime = DistStageRuntime(
        [],
        "unused",
        None,
        stage_init_timeout=10,
        async_chunk=False,
        single_stage_id_filter=None,
        omni_master_address="127.0.0.1",
        omni_master_port=get_open_port(),
    )
    identity = runtime._deployment_id
    plans = [SimpleNamespace(stage_id=0, replicas=[SimpleNamespace(replica_id=0, launch_mode="remote")])]
    runtime._start_omni_master_server(plans)
    server = runtime._omni_master_server
    try:
        assert server.deployment_id == identity == runtime._deployment_id
        yield server
    finally:
        server.stop()


def test_local_master_launch_assigns_identity_before_process_construction(monkeypatch, master_server):
    from vllm_omni.diffusion import stage_diffusion_client, stage_diffusion_proc

    config = OmniDiffusionConfig(model=None)
    monkeypatch.setattr(stage_engine_startup, "build_diffusion_config", lambda *args: config)
    monkeypatch.setattr(stage_engine_startup, "acquire_device_locks", lambda *args, **kwargs: [])
    observed = []

    def launch(**kwargs):
        transported = ForkingPickler.loads(ForkingPickler.dumps(kwargs["od_config"]))
        observed.append(transported.deployment_id)
        return SimpleNamespace(addresses=kwargs["addresses"])

    monkeypatch.setattr(stage_diffusion_proc, "StageDiffusionProcManager", launch)
    monkeypatch.setattr(stage_diffusion_client.StageDiffusionClient, "from_addresses", lambda *args, **kwargs: object())
    stage_engine_startup.launch_diffusion_stage_replica(
        model="unused",
        stage_config=None,
        metadata=make_stage_metadata(stage_type="diffusion"),
        stage_init_timeout=10,
        use_inline=False,
        omni_master_server=master_server,
        deployment_id=master_server.deployment_id,
    )
    assert observed == [master_server.deployment_id]


@pytest.mark.parametrize("initial", [None, "matching", "mismatch"])
def test_headless_replicas_adopt_one_registered_identity(monkeypatch, master_server, initial):
    from vllm_omni.diffusion import stage_diffusion_proc

    config = OmniDiffusionConfig(model=None)
    if initial is not None:
        config.deployment_id = master_server.deployment_id if initial == "matching" else "b" * 32
    observed = []

    def launch(**kwargs):
        observed.append(ForkingPickler.loads(ForkingPickler.dumps(kwargs["od_config"])).deployment_id)
        return object()

    monkeypatch.setattr(stage_diffusion_proc.StageDiffusionProcManager, "launch_headless", launch)
    kwargs = dict(
        model="unused",
        od_config=config,
        stage_config=None,
        stage_id=0,
        omni_master_address=master_server.address,
        omni_master_port=master_server.port,
    )
    if initial == "mismatch":
        with pytest.raises(RuntimeError, match="deployment id"):
            stage_engine_startup.launch_headless_diffusion_replica(**kwargs)
        assert config.deployment_id == "b" * 32
        assert observed == []
    else:
        for _ in range(2):
            stage_engine_startup.launch_headless_diffusion_replica(**kwargs)
        assert observed == [master_server.deployment_id] * 2


@pytest.mark.parametrize("reply_id", [None, "a" * 32])
def test_registration_preserves_identity_and_older_replies_are_unscoped(monkeypatch, mocker, reply_id):
    payload = dict(
        handshake_address="tcp://127.0.0.1:26001",
        input_address="tcp://127.0.0.1:26002",
        output_address="tcp://127.0.0.1:26003",
        replica_id=0,
        coordinator_router_address=None,
    )
    if reply_id is not None:
        payload["deployment_id"] = reply_id
    socket = mocker.Mock()
    socket.poll.return_value = True
    socket.recv.return_value = msgspec.msgpack.encode(payload)
    context = mocker.Mock()
    context.socket.return_value = socket
    monkeypatch.setattr(stage_engine_startup.zmq, "Context", lambda: context)
    response = stage_engine_startup.register_stage_with_omni_master(
        omni_master_address="127.0.0.1",
        omni_master_port=15000,
        omni_stage_id=0,
        replica_bind_address="127.0.0.1",
    )
    assert response.deployment_id == reply_id
