# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for AsyncOmniEngine single-stage mode and OmniMasterServer."""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from pytest_mock import MockerFixture
from vllm.v1.engine.utils import EngineZmqAddresses

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import OmniStageParallelConfig, VllmOmniARStageConfig, VllmOmniDiffusionStageConfig
from vllm_omni.config.stage_config import (
    DeployConfig,
    DuplexSessionRuntimeConfig,
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.engine.arg_utils import FRONTEND_ONLY_ID_FILTER
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_engine_startup import (
    OmniMasterServer,
    StageAllocation,
    StageCoordinatorAddresses,
    StageRegistrationResponse,
    StageReplicaResources,
    _launch_omni_core_engines,
    connect_remote_diffusion_proc,
    connect_remote_engine_cores,
)
from vllm_omni.engine.stage_init_utils import LogicalStageInitPlan, ReplicaInitPlan
from vllm_omni.engine.stage_runtime import DistStageRuntime, StageRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_stage_cfg(stage_id: int, stage_type: str = "llm"):
    """Return a lightweight stage config mock."""
    return SimpleNamespace(
        stage_id=stage_id,
        stage_type=stage_type,
        runtime=SimpleNamespace(devices="0"),
        engine_args=SimpleNamespace(
            async_chunk=False,
            model_stage=None,
            engine_output_type=None,
        ),
    )


def _make_llm_plan(
    stage_idx: int,
    *,
    stage_id: int,
    launch_mode: str,
    vllm_config: Any | None = None,
) -> LogicalStageInitPlan:
    stage_cfg = _make_stage_cfg(stage_id)
    if launch_mode == "remote":
        stage_cfg = VllmOmniARStageConfig(
            stage_pipeline_config=StagePipelineConfig(stage_id=stage_id, model_stage="thinker"),
        )
    metadata = SimpleNamespace(
        stage_id=stage_id,
        stage_type="llm",
        runtime_cfg={"devices": "0"},
        prompt_expand_func=None,
        final_output=False,
        final_output_type=None,
        default_sampling_params=SimpleNamespace(),
        custom_process_input_func=None,
        engine_input_source=[],
        engine_output_type="token_ids",
        replica_id=0,
    )
    return LogicalStageInitPlan(
        stage_idx=stage_idx,
        stage_id=stage_id,
        replicas=[
            ReplicaInitPlan(
                replica_id=0,
                num_replicas=1,
                launch_mode=launch_mode,
                stage_cfg=stage_cfg,
                metadata=metadata,
                stage_connector_spec={},
                omni_kv_connector=(None, None, None),
                stage_vllm_config=vllm_config
                or SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size_local=1)),
                executor_class=object,
                engine_args_dict={},
            )
        ],
    )


def _make_diffusion_plan(
    stage_idx: int,
    *,
    stage_id: int,
    launch_mode: str,
) -> LogicalStageInitPlan:
    stage_cfg = _make_stage_cfg(stage_id, stage_type="diffusion")
    if launch_mode == "remote":
        stage_cfg = VllmOmniDiffusionStageConfig(
            stage_pipeline_config=StagePipelineConfig(
                stage_id=stage_id,
                model_stage="diffusion",
                execution_type=StageExecutionType.DIFFUSION,
                final_output=True,
                final_output_type="image",
            ),
        )
    metadata = SimpleNamespace(
        stage_id=stage_id,
        stage_type="diffusion",
        runtime_cfg={"devices": "0"},
        prompt_expand_func=None,
        final_output=True,
        final_output_type="image",
        default_sampling_params=SimpleNamespace(),
        custom_process_input_func=None,
        engine_input_source=[],
        cfg_kv_collect_func=None,
        replica_id=0,
    )
    return LogicalStageInitPlan(
        stage_idx=stage_idx,
        stage_id=stage_id,
        replicas=[
            ReplicaInitPlan(
                replica_id=0,
                num_replicas=1,
                launch_mode=launch_mode,
                stage_cfg=stage_cfg,
                metadata=metadata,
                stage_connector_spec={},
                omni_kv_connector=(None, None, None),
            )
        ],
    )


# ---------------------------------------------------------------------------
# OmniMasterServer address pre-allocation
# ---------------------------------------------------------------------------


class TestOmniMasterServerAllocation:
    def test_public_address_and_port_properties_expose_registration_endpoint(self):
        server = OmniMasterServer(master_address="127.0.0.1", master_port=15000, stage_ids=[0])
        assert server.address == "127.0.0.1"
        assert server.port == 15000

    def test_allocations_created_for_each_stage_id(self):
        server = OmniMasterServer(master_address="127.0.0.1", master_port=15000, stage_ids=[0, 1, 2])
        assert set(server._stage_routes.keys()) == {(0, 0), (1, 0), (2, 0)}

    def test_each_allocation_is_stage_allocation(self):
        server = OmniMasterServer(master_address="127.0.0.1", master_port=15000, stage_ids=[0, 1])
        for sid in (0, 1):
            assert isinstance(server.get_allocation(sid), StageAllocation)

    def test_replica_allocations_are_distinct(self):
        server = OmniMasterServer(
            master_address="127.0.0.1",
            master_port=15000,
            stage_ids=[0],
            stage_replica_counts={0: 3},
        )

        allocations = [server.get_allocation(0, replica_id) for replica_id in range(3)]
        assert len({alloc.handshake_bind_address for alloc in allocations}) == 3
        assert server.get_allocation(0) is allocations[0]

    def test_replica_stage_configs_are_isolated(self):
        server = OmniMasterServer(
            master_address="127.0.0.1",
            master_port=15000,
            stage_ids=[0],
            stage_replica_counts={0: 2},
        )

        server.register_stage_config(0, {"replica": 0}, replica_id=0)
        server.register_stage_config(0, {"replica": 1}, replica_id=1)

        assert server.get_stage_config(0, replica_id=0) == {"replica": 0}
        assert server.get_stage_config(0, replica_id=1) == {"replica": 1}

    def test_allocation_addresses_reference_master_address(self):
        server = OmniMasterServer(master_address="192.168.1.10", master_port=20000, stage_ids=[0])
        alloc = server.get_allocation(0)
        for address in (
            alloc.handshake_bind_address,
            alloc.handshake_connect_address,
            alloc.input_bind_address,
            alloc.input_connect_address,
            alloc.output_bind_address,
            alloc.output_connect_address,
        ):
            assert "192.168.1.10" in address

    def test_port_uniqueness_within_single_allocation(self):
        server = OmniMasterServer(master_address="127.0.0.1", master_port=15001, stage_ids=[0])
        alloc = server.get_allocation(0)
        handshake_port = int(alloc.handshake_bind_address.split(":")[-1])
        input_port = int(alloc.input_bind_address.split(":")[-1])
        output_port = int(alloc.output_bind_address.split(":")[-1])
        assert len({handshake_port, input_port, output_port}) == 3

    def test_route_ports_remain_os_reserved_until_master_releases_them(self):
        server = OmniMasterServer(master_address="127.0.0.1", master_port=15005, stage_ids=[0])
        alloc = server.get_allocation(0)
        ports = [
            int(alloc.handshake_bind_address.rsplit(":", 1)[-1]),
            int(alloc.input_bind_address.rsplit(":", 1)[-1]),
            int(alloc.output_bind_address.rsplit(":", 1)[-1]),
        ]

        for port in ports:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                with pytest.raises(OSError):
                    probe.bind(("127.0.0.1", port))

        server.release_route_port_reservations(0, handshake=True, data=False)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", ports[0]))
        for port in ports[1:]:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                with pytest.raises(OSError):
                    probe.bind(("127.0.0.1", port))

        server.stop()

        for port in ports[1:]:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", port))

    def test_get_zmq_addresses_returns_bind_addresses(self):
        server = OmniMasterServer(master_address="127.0.0.1", master_port=15002, stage_ids=[0])
        alloc = server.get_allocation(0)
        zmq_addrs = server.get_zmq_addresses(0)
        assert zmq_addrs.inputs == [alloc.input_bind_address]
        assert zmq_addrs.outputs == [alloc.output_bind_address]

    def test_get_engine_zmq_addresses_returns_connect_addresses(self):
        server = OmniMasterServer(master_address="127.0.0.1", master_port=15003, stage_ids=[0])
        alloc = server.get_allocation(0)
        zmq_addrs = server.get_engine_zmq_addresses(0)
        assert zmq_addrs.inputs == [alloc.input_connect_address]
        assert zmq_addrs.outputs == [alloc.output_connect_address]

    def test_get_allocation_returns_correct_object(self):
        server = OmniMasterServer(master_address="127.0.0.1", master_port=15004, stage_ids=[3])
        assert server.get_allocation(3) is server._stage_routes[(3, 0)]

    def test_next_free_replica_id_skips_head_local_slot_until_filled(self):
        # Head pre-allocates slot (0, 0) for its own register_stage_with_omni_master
        # call. A same-host headless that registers with auto-assign BEFORE the
        # head's own registration must NOT be handed slot 0 — it should land on
        # slot 1 instead. Without the head_local_replicas reservation,
        # _next_free_replica_id would see (0, 0) absent from _stage_configs and
        # return 0, colliding with the head's own bound sockets.
        server = OmniMasterServer(
            master_address="127.0.0.1",
            master_port=15010,
            stage_ids=[0],
            head_local_replicas={0: [0]},
        )
        assert server._next_free_replica_id(0) == 1

    def test_next_free_replica_id_uses_remote_slot_when_unowned(self):
        # When the head pre-allocates a remote-only slot (the head's _initialize_*
        # path waits on get_stage_config), auto-assign SHOULD fill it so the
        # head's wait unblocks. This is the original behavior, preserved.
        server = OmniMasterServer(
            master_address="127.0.0.1",
            master_port=15011,
            stage_ids=[0],
        )
        assert server._next_free_replica_id(0) == 0


# ---------------------------------------------------------------------------
# OmniMasterServer registration flow
# ---------------------------------------------------------------------------


class TestOmniMasterServerRegistration:
    def test_registration_reply_contains_handshake_address(self):
        import msgspec
        import zmq
        from vllm.utils.network_utils import get_open_port

        master_port = get_open_port()
        server = OmniMasterServer(master_address="127.0.0.1", master_port=master_port, stage_ids=[0])
        server.start()
        expected_hs = server.get_allocation(0).handshake_connect_address

        ctx = zmq.Context()
        try:
            sock = ctx.socket(zmq.DEALER)
            sock.connect(f"tcp://127.0.0.1:{master_port}")
            sock.send(msgspec.msgpack.encode({"stage_id": 0}))
            assert sock.poll(timeout=5_000)
            reply = msgspec.msgpack.decode(sock.recv())
            assert reply["handshake_address"] == expected_hs
        finally:
            sock.close(linger=0)
            ctx.term()
            server.stop()

    def test_registration_stores_stage_config(self):
        import msgspec
        import zmq
        from vllm.utils.network_utils import get_open_port

        master_port = get_open_port()
        server = OmniMasterServer(master_address="127.0.0.1", master_port=master_port, stage_ids=[0])
        server.start()

        stage_config = {"stage_id": 0, "stage_type": "llm"}
        ctx = zmq.Context()
        try:
            sock = ctx.socket(zmq.DEALER)
            sock.connect(f"tcp://127.0.0.1:{master_port}")
            sock.send(msgspec.msgpack.encode({"stage_id": 0, "stage_config": stage_config}))
            assert sock.poll(timeout=5_000)
            sock.recv()
            assert server.get_stage_config(0) == stage_config
        finally:
            sock.close(linger=0)
            ctx.term()
            server.stop()

    def test_registration_stores_coordinator_addresses(self):
        import msgspec
        import zmq
        from vllm.utils.network_utils import get_open_port

        master_port = get_open_port()
        server = OmniMasterServer(master_address="127.0.0.1", master_port=master_port, stage_ids=[0])
        server.start()

        payload = {
            "stage_id": 0,
            "stage_config": {"stage_id": 0},
            "coordinator_input": "tcp://127.0.0.1:31001",
            "coordinator_output": "tcp://127.0.0.1:31002",
            "frontend_stats_publish_address": "tcp://127.0.0.1:31003",
        }
        ctx = zmq.Context()
        try:
            sock = ctx.socket(zmq.DEALER)
            sock.connect(f"tcp://127.0.0.1:{master_port}")
            sock.send(msgspec.msgpack.encode(payload))
            assert sock.poll(timeout=5_000)
            sock.recv()
            assert server.get_stage_coordinator_addresses(0) == StageCoordinatorAddresses(
                coordinator_input=payload["coordinator_input"],
                coordinator_output=payload["coordinator_output"],
                frontend_stats_publish_address=payload["frontend_stats_publish_address"],
            )
        finally:
            sock.close(linger=0)
            ctx.term()
            server.stop()

    def test_stop_joins_server_thread(self):
        from vllm.utils.network_utils import get_open_port

        master_port = get_open_port()
        server = OmniMasterServer(master_address="127.0.0.1", master_port=master_port, stage_ids=[])
        server.start()

        assert server._thread is not None
        server.stop()
        assert not server._thread.is_alive()


# ---------------------------------------------------------------------------
# AsyncOmniEngine single_stage_mode detection in __init__
# ---------------------------------------------------------------------------


class TestSingleStageModeDetection:
    def _make_engine_no_thread(
        self,
        mocker: MockerFixture,
        *,
        stage_cfgs: list[Any] | None = None,
        resolved_config_path: str = "/fake/path",
        patch_deploy_config: bool = True,
        resolved_pipeline: PipelineConfig | None = None,
        **kwargs: Any,
    ) -> AsyncOmniEngine:
        mock_stage_configs = stage_cfgs or [_make_stage_cfg(0)]

        if patch_deploy_config:
            mocker.patch.object(
                StageConfigFactory,
                "get_pipeline_config",
                return_value=None,
            )
            mocker.patch(
                "vllm_omni.engine.omni_engine_base.load_deploy_config",
                return_value=DeployConfig(),
            )

        def resolve_stage_configs(engine, *args, **kwargs):
            if resolved_pipeline is not None:
                engine._config_resolution = SimpleNamespace(
                    pipeline_config=resolved_pipeline, config_path=resolved_config_path
                )
            return resolved_config_path, mock_stage_configs

        mocker.patch.object(
            AsyncOmniEngine,
            "_resolve_stage_configs",
            autospec=True,
            side_effect=resolve_stage_configs,
        )
        mocker.patch.object(AsyncOmniEngine, "_bootstrap_orchestrator")
        mock_thread_cls = mocker.patch("threading.Thread")
        mock_future_cls = mocker.patch("concurrent.futures.Future")

        mock_future = mocker.Mock()
        mock_future.result.return_value = mocker.Mock()
        mock_future_cls.return_value = mock_future

        mock_thread = mocker.Mock()
        mock_thread.is_alive.return_value = False
        mock_thread_cls.return_value = mock_thread

        return AsyncOmniEngine(model="fake-model", **kwargs)

    def test_explicit_single_stage_mode_true(self, mocker: MockerFixture):
        engine = self._make_engine_no_thread(
            mocker,
            single_stage_mode=True,
            omni_master_address="127.0.0.1",
            omni_master_port=20000,
        )
        assert engine.single_stage_mode is True

    def test_stage_id_kwarg_promotes_to_single_stage_mode(self, mocker: MockerFixture):
        engine = self._make_engine_no_thread(
            mocker,
            stage_id=0,
            omni_master_address="127.0.0.1",
            omni_master_port=20001,
        )
        assert engine.single_stage_mode is True

    @pytest.mark.parametrize("stage_id", [1, FRONTEND_ONLY_ID_FILTER])
    def test_stage_id_kwarg_sets_filter(self, mocker: MockerFixture, stage_id):
        engine = self._make_engine_no_thread(
            mocker,
            stage_cfgs=[_make_stage_cfg(0), _make_stage_cfg(1)],
            stage_id=stage_id,
            omni_master_address="127.0.0.1",
            omni_master_port=20002,
        )
        assert engine._single_stage_id_filter == stage_id

    def test_stage_id_not_in_resolved_stages_raises(self, mocker: MockerFixture):
        """Ensure a stage_id outside the resolved stages fails before launch."""
        with pytest.raises(ValueError, match=r"Available stage ids: \[0, 1\]"):
            self._make_engine_no_thread(
                mocker,
                stage_cfgs=[_make_stage_cfg(0), _make_stage_cfg(1)],
                stage_id=999,
            )

    def test_frontend_only_head_plans_every_replica_remote(self, mocker: MockerFixture):
        """Ensure that launching with the frontend placeholder makes every replica run as remote."""
        stage_plans = []

        def capture_plans_and_stop(runtime, plans):
            stage_plans.extend(plans)
            raise RuntimeError("stage plans captured")

        mocker.patch.object(
            DistStageRuntime, "_start_omni_master_server", autospec=True, side_effect=capture_plans_and_stop
        )
        with pytest.raises(RuntimeError, match="stage plans captured"):
            AsyncOmniEngine(
                model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                stage_id=FRONTEND_ONLY_ID_FILTER,
                omni_master_address="127.0.0.1",
                omni_master_port=26000,
            )

        assert {replica.launch_mode for plan in stage_plans for replica in plan.replicas} == {"remote"}

    def test_stage_id_without_master_plans_only_that_stage(self, mocker: MockerFixture):
        """Ensure that launching one stage without a master plans no replicas for the other stages."""
        stage_plans = []

        def capture_plans_and_stop(runtime, plans):
            stage_plans.extend(plans)
            raise RuntimeError("stage plans captured")

        mocker.patch.object(
            StageRuntime, "_before_initialize_stage_replicas", autospec=True, side_effect=capture_plans_and_stop
        )
        with pytest.raises(RuntimeError, match="stage plans captured"):
            AsyncOmniEngine(model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", stage_id=1, async_chunk=False)

        # Since we have no master, we should only have plans for the selected stage id.
        assert [[replica.launch_mode for replica in plan.replicas] for plan in stage_plans] == [[], ["local"]]

    def test_stage_id_without_master_rejects_async_chunk(self, mocker: MockerFixture):
        """Ensure a stage served without a master rejects async_chunk, since /v1/run does not support it."""
        mocker.patch.object(
            StageRuntime, "_before_initialize_stage_replicas", side_effect=RuntimeError("stages should not start")
        )
        with pytest.raises(ValueError, match="does not support async_chunk"):
            AsyncOmniEngine(model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", stage_id=1, async_chunk=True)

    def test_stage_id_without_master_ignores_inactive_stage_device_layout(self, mocker: MockerFixture):
        """Ensure an inactive replicated stage's device layout does not block starting the selected stage."""
        stage_plans = []

        def capture_plans_and_stop(runtime, plans):
            stage_plans.extend(plans)
            raise RuntimeError("stage plans captured")

        mocker.patch.object(
            StageRuntime, "_before_initialize_stage_replicas", autospec=True, side_effect=capture_plans_and_stop
        )
        with pytest.raises(RuntimeError, match="stage plans captured"):
            AsyncOmniEngine(
                model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                stage_id=0,
                async_chunk=False,
                # The replicas / devices here are forced to 0 since we are only running stage 0
                stage_overrides={"1": {"num_replicas": 2, "devices": "0,0"}},
            )

        assert [[replica.launch_mode for replica in plan.replicas] for plan in stage_plans] == [["local"], []]
        # Stage 1 runs nowhere on this server, so it keeps no placement.
        stage1_runtime = stage_plans[1].metadata.runtime_cfg
        assert stage1_runtime.num_replicas == 0
        assert stage1_runtime.devices is None
        assert stage_plans[1].stage_vllm_config is not None

    def test_no_stage_id_no_single_stage_mode(self, mocker: MockerFixture):
        engine = self._make_engine_no_thread(mocker)
        assert engine.single_stage_mode is False
        assert engine._single_stage_id_filter is None

    def test_deploy_config_loads_duplex_runtime_config(self, mocker: MockerFixture):
        duplex_session = DuplexSessionRuntimeConfig(max_sessions=2)
        get_pipeline_config = mocker.patch(
            "vllm_omni.engine.omni_engine_base.StageConfigFactory.get_pipeline_config",
            return_value=None,
        )
        load_deploy_config = mocker.patch(
            "vllm_omni.engine.omni_engine_base.load_deploy_config",
            return_value=DeployConfig(duplex_session=duplex_session),
        )

        engine = self._make_engine_no_thread(
            mocker,
            deploy_config="/fake/duplex.yaml",
            resolved_config_path="/fake/duplex.yaml",
            patch_deploy_config=False,
            revision="pinned",
        )

        get_pipeline_config.assert_called_once_with(
            model="fake-model",
            trust_remote_code=False,
            deploy_config_path="/fake/duplex.yaml",
            revision="pinned",
        )
        load_deploy_config.assert_called_once_with("/fake/duplex.yaml")
        # The turn-based engine only keeps the resolved deploy profile for introspection.
        assert engine.deploy_config.duplex_session is duplex_session

    def test_auto_discovered_deploy_loads_duplex_runtime_config(
        self,
        mocker: MockerFixture,
    ) -> None:
        deploy_path = "/resolved/qwen3_omni_moe.yaml"
        duplex_session = DuplexSessionRuntimeConfig(server_vad_model_path="/models/silero_vad.onnx")
        mocker.patch(
            "vllm_omni.engine.omni_engine_base.StageConfigFactory.get_pipeline_config",
            return_value=None,
        )
        load_deploy_config = mocker.patch(
            "vllm_omni.engine.omni_engine_base.load_deploy_config",
            return_value=DeployConfig(duplex_session=duplex_session),
        )

        engine = self._make_engine_no_thread(
            mocker,
            resolved_config_path=deploy_path,
            patch_deploy_config=False,
        )

        load_deploy_config.assert_called_once_with(deploy_path)
        assert engine.duplex_session_config is duplex_session

    def test_single_stage_mode_without_stage_id_has_no_filter(self, mocker: MockerFixture):
        engine = self._make_engine_no_thread(
            mocker,
            single_stage_mode=True,
            omni_master_address="127.0.0.1",
            omni_master_port=20003,
        )
        assert engine.single_stage_mode is True
        assert engine._single_stage_id_filter is None

    def test_master_address_and_port_stored(self, mocker: MockerFixture):
        engine = self._make_engine_no_thread(
            mocker,
            stage_id=0,
            omni_master_address="10.0.0.1",
            omni_master_port=12345,
        )
        assert engine._omni_master_address == "10.0.0.1"
        assert engine._omni_master_port == 12345

    def test_omni_master_server_starts_as_none(self, mocker: MockerFixture):
        engine = self._make_engine_no_thread(mocker)
        assert not hasattr(engine, "_omni_master_server")


# ---------------------------------------------------------------------------
# Endpoint-restriction resolution vs. tri-state trust_remote_code (#5495)
# ---------------------------------------------------------------------------


class TestEndpointRestrictionsTrustRemoteCode:
    """Regression tests for issue #5495.

    ``AsyncOmniEngine.__init__`` takes ``trust_remote_code: bool | None`` where
    ``None`` means "not specified" (the CLI default, since ``--trust-remote-code``
    is ``store_true`` and its absence is mapped to ``None``). Endpoint-restriction
    resolution eagerly loads the HF config via vLLM's ``get_config``, which does
    ``trust_remote_code |= ...`` internally and raises ``TypeError`` on ``None``.
    That used to be swallowed, leaving ``endpoint_restrictions`` empty so
    ``/v1/completions`` was never shut down and the request crashed stage-1.

    ``__init__`` must collapse the ``None`` "not specified" case to ``False`` at
    the ``get_pipeline_config`` call site so the restriction is still computed.
    """

    @pytest.fixture(autouse=True)
    def clear_config_factory_caches(self):
        """Isolate the process-wide ``functools.cache`` on StageConfigFactory.

        ``get_hf_config`` / ``try_infer_model_type`` cache per-model results for
        the whole process. These tests patch ``get_config`` with a synthetic
        Qwen3-Omni config for ``"fake-model"``; without clearing on teardown the
        synthetic entry would leak to later tests in the same worker (after the
        mock is restored), making the suite order-dependent. Clear both before
        and after.
        """
        StageConfigFactory.get_hf_config.cache_clear()
        StageConfigFactory.try_infer_model_type.cache_clear()
        yield
        StageConfigFactory.get_hf_config.cache_clear()
        StageConfigFactory.try_infer_model_type.cache_clear()

    def _make_engine_no_thread(self, mocker: MockerFixture, **kwargs: Any) -> AsyncOmniEngine:
        mocker.patch(
            "vllm_omni.engine.omni_engine_base.load_deploy_config",
            return_value=DeployConfig(),
        )
        mocker.patch.object(
            AsyncOmniEngine,
            "_resolve_stage_configs",
            return_value=("/fake/path", [_make_stage_cfg(0)]),
        )
        mocker.patch.object(AsyncOmniEngine, "_bootstrap_orchestrator")
        mocker.patch("threading.Thread")
        mocker.patch("concurrent.futures.Future")
        return AsyncOmniEngine(model="fake-model", **kwargs)

    @staticmethod
    def _install_qwen3_omni_config(mocker: MockerFixture) -> None:
        """Patch get_config to a thinker+talker config, mirroring vLLM's
        ``trust_remote_code |= ...`` (raises TypeError on None)."""
        from transformers import Qwen3OmniMoeConfig

        def fake_get_config(model, trust_remote_code, **_):
            trust_remote_code |= False  # TypeError if None reaches here
            return Qwen3OmniMoeConfig(enable_audio_output=True)

        mocker.patch("vllm_omni.config.config_factory.get_config", side_effect=fake_get_config)

    @pytest.mark.parametrize("trc_kwargs", [{}, {"trust_remote_code": False}, {"trust_remote_code": True}])
    def test_completions_restriction_survives(self, mocker: MockerFixture, trc_kwargs: dict):
        """COMPLETIONS restriction is computed regardless of how (or whether)
        trust_remote_code is passed — including the unset case that resolves to
        the engine's ``None`` default."""
        from vllm_omni.config.endpoint_policy import OmniServingCapability

        self._install_qwen3_omni_config(mocker)
        engine = self._make_engine_no_thread(mocker, **trc_kwargs)
        assert any(r.capability is OmniServingCapability.COMPLETIONS for r in engine.endpoint_restrictions), (
            f"COMPLETIONS restriction dropped for {trc_kwargs or 'unset (None default)'}"
        )

    def test_unset_trust_remote_code_defaults_to_none(self, mocker: MockerFixture):
        """Guard the tri-state premise: the engine keeps ``None`` (not ``False``)
        when trust_remote_code is not passed, so the call-site coercion is what
        prevents the crash."""
        import inspect

        default = inspect.signature(AsyncOmniEngine.__init__).parameters["trust_remote_code"].default
        assert default is None


# ---------------------------------------------------------------------------
# AsyncOmniEngine single-stage initialization paths
# ---------------------------------------------------------------------------


class TestSingleStageInitialization:
    def _build_runtime(self, stage_cfgs: list[Any], *, stage_id_filter: int | None) -> DistStageRuntime:
        return DistStageRuntime(
            stage_configs=stage_cfgs,
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=stage_id_filter,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
        )

    def test_frontend_only_filter_launches_every_stage_remotely(self):
        """Ensure the frontend-only filter launches no stage locally."""
        runtime = self._build_runtime([_make_stage_cfg(0), _make_stage_cfg(1)], stage_id_filter=FRONTEND_ONLY_ID_FILTER)
        assert [runtime._get_launch_mode(stage_id) for stage_id in (0, 1)] == ["remote", "remote"]

    def test_build_logical_stage_init_plans_marks_non_matching_stage_remote(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod

        stage_cfgs = [_make_stage_cfg(0), _make_stage_cfg(1)]
        runtime = self._build_runtime(stage_cfgs, stage_id_filter=0)

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            runtime_mod,
            "extract_legacy_stage_metadata",
            lambda cfg: SimpleNamespace(
                stage_id=cfg.stage_id,
                stage_type=getattr(cfg, "stage_type", "llm"),
                prompt_expand_func=None,
                runtime_cfg={},
            ),
        )
        monkeypatch.setattr(runtime_mod, "get_stage_connector_spec", lambda **_: {})
        monkeypatch.setattr(runtime_mod, "resolve_omni_kv_config_for_stage", lambda *_: (None, None, None))
        monkeypatch.setattr(runtime_mod, "build_engine_args_dict", lambda *_, **__: {})
        monkeypatch.setattr(runtime_mod, "build_vllm_config", lambda *_, **__: (SimpleNamespace(), object))
        try:
            stage_plans = runtime._build_logical_stage_init_plans(None, [1, 1], {})
        finally:
            monkeypatch.undo()

        assert [plan.replicas[0].launch_mode for plan in stage_plans] == ["local", "remote"]

    @pytest.mark.parametrize(
        ("devices", "tp_size", "expected_devices"),
        [("0,1", 1, ["0", "1", None]), ("0,1,2,3", 2, ["0,1", "2,3", None]), ("0", 1, ["0", "1", None])],
    )
    def test_prepare_stage_plans_splits_only_local_device_pool(
        self, mocker: MockerFixture, tmp_path, devices, tp_size, expected_devices
    ):
        import vllm_omni.engine.stage_runtime as runtime_mod

        stage_cfgs = [
            VllmOmniARStageConfig(
                stage_pipeline_config=StagePipelineConfig(stage_id=i, model_stage="thinker"),
                parallel_config=OmniStageParallelConfig(tensor_parallel_size=tp_size if i == 0 else 1),
            )
            for i in range(2)
        ]
        stage_cfgs[0].runtime_config.num_replicas = 3
        stage_cfgs[0].runtime_config.devices = devices
        stage_cfgs[1].runtime_config.num_replicas = 3
        stage_cfgs[1].runtime_config.devices = "4,5,6"
        runtime = DistStageRuntime(
            stage_configs=stage_cfgs,
            model=str(tmp_path),
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=0,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
            omni_dp_size_local=2,
        )
        mocker.patch.object(runtime_mod, "prepare_engine_environment")
        mocker.patch.object(runtime_mod, "load_omni_transfer_config_for_model", return_value=None)
        mocker.patch.object(runtime_mod, "get_stage_connector_spec", return_value={})
        mocker.patch.object(runtime_mod, "resolve_omni_kv_config_for_stage", return_value=(None, None, None))
        vllm_config = mocker.Mock()
        vllm_config.quant_config = None
        mocker.patch("vllm_omni.engine.stage_init_utils.OmniEngineArgs.create_engine_config", return_value=vllm_config)
        mocker.patch("vllm_omni.engine.stage_init_utils.Executor.get_class", return_value=object)

        plans = runtime._prepare_stage_plans()

        assert [len(plan.replicas) for plan in plans] == [3, 3]
        assert [replica.launch_mode for replica in plans[0].replicas] == ["local", "local", "remote"]
        assert [replica.stage_cfg.runtime_config.devices for replica in plans[0].replicas] == expected_devices
        assert all(replica.launch_mode == "remote" for replica in plans[1].replicas)
        assert all(replica.metadata.runtime_cfg is None for replica in plans[1].replicas)
        assert stage_cfgs[0].runtime_config.devices == devices
        assert [cfg.runtime_config.num_replicas for cfg in stage_cfgs] == [3, 3]

    def test_build_logical_stage_init_plans_keeps_total_and_launches_only_local_share(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod

        stage_cfgs = [_make_stage_cfg(0), _make_stage_cfg(1)]
        stage_cfgs[0].runtime.num_replicas = 3
        stage_cfgs[1].runtime.num_replicas = 1
        runtime = DistStageRuntime(
            stage_configs=stage_cfgs,
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=0,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
            omni_dp_size_local=2,
        )
        runtime._validate_single_stage_mode_replica_constraints()

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            runtime_mod,
            "extract_legacy_stage_metadata",
            lambda cfg: SimpleNamespace(
                stage_id=cfg.stage_id,
                stage_type=getattr(cfg, "stage_type", "llm"),
                prompt_expand_func=None,
                runtime_cfg={},
            ),
        )
        monkeypatch.setattr(runtime_mod, "get_stage_connector_spec", lambda **_: {})
        monkeypatch.setattr(runtime_mod, "resolve_omni_kv_config_for_stage", lambda *_: (None, None, None))
        monkeypatch.setattr(runtime_mod, "build_engine_args_dict", lambda *_, **__: {})
        monkeypatch.setattr(runtime_mod, "build_vllm_config", lambda *_, **__: (SimpleNamespace(), object))
        try:
            stage_plans = runtime._build_logical_stage_init_plans(None, [3, 1], {})
        finally:
            monkeypatch.undo()

        assert [plan.replicas[0].num_replicas for plan in stage_plans] == [3, 1]
        assert [replica.launch_mode for replica in stage_plans[0].replicas] == ["local", "local", "remote"]
        assert [replica.launch_mode for replica in stage_plans[1].replicas] == ["remote"]

    def test_build_logical_stage_init_plans_rejects_non_contiguous_stage_ids(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod

        runtime = self._build_runtime([_make_stage_cfg(7), _make_stage_cfg(11)], stage_id_filter=7)

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            runtime_mod,
            "extract_legacy_stage_metadata",
            lambda cfg: SimpleNamespace(
                stage_id=cfg.stage_id,
                stage_type=getattr(cfg, "stage_type", "llm"),
                prompt_expand_func=None,
                runtime_cfg={},
            ),
        )
        try:
            with pytest.raises(ValueError, match="stage_id must match its position"):
                runtime._build_logical_stage_init_plans(None, [1, 1], {})
        finally:
            monkeypatch.undo()

    def test_start_omni_master_server_uses_stage_ids(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod
        from vllm_omni.distributed import omni_coordinator as omni_coord_mod

        runtime = self._build_runtime([], stage_id_filter=0)
        mock_oms = mocker.Mock(spec=OmniMasterServer)
        mocker.patch.object(runtime_mod, "OmniMasterServer", return_value=mock_oms)
        mocker.patch.object(
            omni_coord_mod,
            "OmniCoordinatorRuntime",
            return_value=mocker.Mock(router_address="tcp://127.0.0.1:9999"),
        )

        stage_plans = [
            _make_llm_plan(0, stage_id=0, launch_mode="local"),
            _make_diffusion_plan(1, stage_id=1, launch_mode="remote"),
        ]

        runtime._start_omni_master_server(stage_plans)

        call_kwargs = runtime_mod.OmniMasterServer.call_args.kwargs
        assert call_kwargs["master_address"] == "127.0.0.1"
        assert call_kwargs["master_port"] == 26000
        assert call_kwargs["stage_ids"] == [0, 1]
        assert call_kwargs["stage_replica_counts"] == {0: 1, 1: 1}
        # head_local_replicas reserves slots that the head will register
        # itself (launch_mode == "local"). Stage 1 is remote, so it must
        # NOT appear in the head-owned set — that slot is for the headless
        # to fill via auto-assign.
        assert call_kwargs["head_local_replicas"] == {0: [0]}
        mock_oms.start.assert_called_once()

    def test_start_omni_master_server_preallocates_total_and_head_local_subset(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod
        from vllm_omni.distributed import omni_coordinator as omni_coord_mod

        runtime = self._build_runtime([], stage_id_filter=0)
        runtime._omni_dp_size_local = 2
        mock_oms = mocker.Mock(spec=OmniMasterServer)
        mocker.patch.object(runtime_mod, "OmniMasterServer", return_value=mock_oms)
        mocker.patch.object(
            omni_coord_mod,
            "OmniCoordinatorRuntime",
            return_value=mocker.Mock(router_address="tcp://127.0.0.1:9999"),
        )

        template = _make_llm_plan(0, stage_id=0, launch_mode="local").replicas[0]
        replicas = [
            replace(
                template,
                replica_id=replica_id,
                num_replicas=3,
                launch_mode="local" if replica_id < 2 else "remote",
            )
            for replica_id in range(3)
        ]
        stage_plans = [LogicalStageInitPlan(stage_idx=0, stage_id=0, replicas=replicas)]

        runtime._start_omni_master_server(stage_plans)

        call_kwargs = runtime_mod.OmniMasterServer.call_args.kwargs
        assert call_kwargs["stage_replica_counts"] == {0: 3}
        assert call_kwargs["head_local_replicas"] == {0: [0, 1]}

    def test_start_omni_master_server_duplicate_stage_ids_raise(self):
        runtime = self._build_runtime([], stage_id_filter=0)
        stage_plans = [
            _make_llm_plan(0, stage_id=0, launch_mode="local"),
            _make_llm_plan(1, stage_id=0, launch_mode="remote"),
        ]

        with pytest.raises(ValueError, match="Duplicate stage_id"):
            runtime._start_omni_master_server(stage_plans)

    def test_start_omni_master_server_missing_address_raises(self):
        runtime = self._build_runtime([], stage_id_filter=0)
        runtime._omni_master_address = None

        with pytest.raises(ValueError, match="requires both"):
            runtime._start_omni_master_server([_make_llm_plan(0, stage_id=0, launch_mode="local")])

    def test_build_logical_stage_init_plans_preserves_runtime_cfg_for_local_llm_in_single_stage_mode(
        self, mocker: MockerFixture
    ):
        import vllm_omni.engine.stage_runtime as runtime_mod

        runtime = self._build_runtime([_make_stage_cfg(0)], stage_id_filter=0)

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            runtime_mod,
            "extract_legacy_stage_metadata",
            lambda cfg: SimpleNamespace(
                stage_id=cfg.stage_id,
                stage_type="llm",
                prompt_expand_func=None,
                runtime_cfg={"devices": "0"},
            ),
        )
        monkeypatch.setattr(runtime_mod, "get_stage_connector_spec", lambda **_: {})
        monkeypatch.setattr(runtime_mod, "resolve_omni_kv_config_for_stage", lambda *_: (None, None, None))
        monkeypatch.setattr(runtime_mod, "build_engine_args_dict", lambda *_, **__: {})
        monkeypatch.setattr(
            runtime_mod,
            "build_vllm_config",
            lambda *_, **__: (SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size_local=1)), object),
        )
        try:
            stage_plans = runtime._build_logical_stage_init_plans(None, [1], {})
        finally:
            monkeypatch.undo()

        assert stage_plans[0].replicas[0].metadata.runtime_cfg == {"devices": "0"}

    def test_validate_single_stage_mode_preserves_diffusion_total(self):
        stage_cfg = _make_stage_cfg(0, stage_type="diffusion")
        stage_cfg.runtime.num_replicas = 2
        runtime = self._build_runtime([stage_cfg], stage_id_filter=0)

        runtime._validate_single_stage_mode_replica_constraints()

        assert stage_cfg.runtime.num_replicas == 2
        assert runtime._get_replica_launch_mode(0, 0) == "local"
        assert runtime._get_replica_launch_mode(0, 1) == "remote"

    @pytest.mark.parametrize("total, local", [(1, 2), (2, 3), (3, 2)])
    @pytest.mark.parametrize("stage_type", ["llm", "diffusion"])
    def test_validate_single_stage_mode_local_count_is_minimum_total(self, total, local, stage_type):
        stage_cfg = _make_stage_cfg(0, stage_type=stage_type)
        stage_cfg.runtime.num_replicas = total
        runtime = DistStageRuntime(
            stage_configs=[stage_cfg],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=0,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
            omni_dp_size_local=local,
        )

        runtime._validate_single_stage_mode_replica_constraints()

        assert stage_cfg.runtime.num_replicas == max(total, local)
        assert [runtime._get_replica_launch_mode(0, i) for i in range(max(total, local))] == [
            "local" if i < local else "remote" for i in range(max(total, local))
        ]

    def test_single_stage_mode_without_stage_filter_keeps_all_replicas_local(self):
        stage_cfgs = [_make_stage_cfg(0), _make_stage_cfg(1)]
        runtime = self._build_runtime(stage_cfgs, stage_id_filter=None)
        runtime._validate_single_stage_mode_replica_constraints()
        assert [runtime._get_replica_launch_mode(stage, replica) for stage in range(2) for replica in range(3)] == [
            "local"
        ] * 6

    def test_validate_single_stage_mode_rejects_missing_target_stage(self):
        runtime = self._build_runtime([_make_stage_cfg(0)], stage_id_filter=1)

        with pytest.raises(ValueError, match="not present in the resolved stage configs"):
            runtime._validate_single_stage_mode_replica_constraints()

    def test_build_logical_stage_init_plans_preserves_diffusion_runtime_cfg_in_single_stage_mode(
        self, mocker: MockerFixture
    ):
        import vllm_omni.engine.stage_runtime as runtime_mod

        stage_cfg = _make_stage_cfg(0, stage_type="diffusion")
        stage_cfg.runtime.devices = "0,1"
        runtime = self._build_runtime([stage_cfg], stage_id_filter=0)

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            runtime_mod,
            "extract_legacy_stage_metadata",
            lambda cfg: SimpleNamespace(
                stage_id=cfg.stage_id,
                stage_type="diffusion",
                prompt_expand_func=None,
                runtime_cfg={"devices": cfg.runtime.devices},
                final_output=True,
                final_output_type="image",
                default_sampling_params=SimpleNamespace(),
                custom_process_input_func=None,
                engine_input_source=[],
                cfg_kv_collect_func=None,
                replica_id=0,
            ),
        )
        monkeypatch.setattr(runtime_mod, "get_stage_connector_spec", lambda **_: {})
        monkeypatch.setattr(runtime_mod, "resolve_omni_kv_config_for_stage", lambda *_: (None, None, None))
        try:
            stage_plans = runtime._build_logical_stage_init_plans(None, [2], {0: ["0", "1"]})
        finally:
            monkeypatch.undo()

        replicas = stage_plans[0].replicas
        assert [replica.replica_id for replica in replicas] == [0, 1]
        assert [replica.stage_cfg.runtime.devices for replica in replicas] == ["0", "1"]
        assert [replica.metadata.runtime_cfg for replica in replicas] == [{"devices": "0"}, {"devices": "1"}]

    def test_initialize_stages_calls_master_server_only_in_single_stage_mode(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod

        stage_cfgs = [_make_stage_cfg(0)]
        runtime = self._build_runtime(stage_cfgs, stage_id_filter=0)
        stage_plan = _make_llm_plan(0, stage_id=0, launch_mode="local")
        client = SimpleNamespace(
            stage_type="llm",
            is_comprehension=False,
            final_output=True,
            final_output_type=None,
            default_sampling_params=SimpleNamespace(),
        )

        mocker.patch.object(runtime_mod, "prepare_engine_environment")
        mocker.patch.object(runtime_mod, "load_omni_transfer_config_for_model", return_value=None)
        mocker.patch.object(runtime_mod, "compute_replica_layout", return_value=([1], {}))
        mocker.patch.object(runtime, "_prepare_stage_plans", return_value=[stage_plan])
        mock_start = mocker.patch.object(runtime, "_start_omni_master_server")
        mocker.patch.object(runtime, "_initialize_stage_replicas", return_value={0: [client]})
        mocker.patch.object(runtime_mod, "build_llm_stage_output_processor", return_value=object())

        runtime.initialize()
        mock_start.assert_called_once()

        plain_runtime = StageRuntime(
            stage_configs=stage_cfgs,
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
        )
        mocker.patch.object(runtime_mod, "prepare_engine_environment")
        mocker.patch.object(runtime_mod, "load_omni_transfer_config_for_model", return_value=None)
        mocker.patch.object(runtime_mod, "compute_replica_layout", return_value=([1], {}))
        mocker.patch.object(plain_runtime, "_prepare_stage_plans", return_value=[stage_plan])
        mocker.patch.object(plain_runtime, "_initialize_stage_replicas", return_value={0: [client]})
        mocker.patch.object(runtime_mod, "build_llm_stage_output_processor", return_value=object())

        plain_runtime.initialize()

    def test_initialize_stages_stops_master_server_and_shuts_down_initialized_clients_on_failure(
        self,
        mocker: MockerFixture,
    ):
        import vllm_omni.engine.stage_runtime as runtime_mod

        stage_cfgs = [_make_stage_cfg(0)]
        runtime = self._build_runtime(stage_cfgs, stage_id_filter=0)
        stage_plan = _make_llm_plan(0, stage_id=0, launch_mode="local")
        initialized_client = mocker.Mock()
        mock_master = mocker.Mock(spec=OmniMasterServer)

        mocker.patch.object(runtime_mod, "prepare_engine_environment")
        mocker.patch.object(runtime_mod, "load_omni_transfer_config_for_model", return_value=None)
        mocker.patch.object(runtime_mod, "compute_replica_layout", return_value=([1], {}))
        mocker.patch.object(runtime, "_prepare_stage_plans", return_value=[stage_plan])

        def _start_master(_plans):
            runtime._omni_master_server = mock_master

        mocker.patch.object(runtime, "_start_omni_master_server", side_effect=_start_master)
        mocker.patch.object(runtime, "_initialize_stage_replicas", return_value={0: [initialized_client]})
        mocker.patch.object(runtime, "_finalize_initialized_stages", side_effect=RuntimeError("assemble failed"))
        mock_shutdown = mocker.patch.object(runtime, "_shutdown_initialized_clients")

        with pytest.raises(RuntimeError, match="assemble failed"):
            runtime.initialize()

        mock_shutdown.assert_called_once_with([initialized_client])
        mock_master.stop.assert_called_once()


class TestSingleStageReplicaInitialization:
    def test_initialize_llm_replica_remote_uses_connect_remote_engine_cores(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod

        runtime = DistStageRuntime(
            stage_configs=[],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=None,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
            log_stats=True,
        )
        runtime._omni_master_server = mocker.Mock(spec=OmniMasterServer)
        runtime._omni_master_server.get_stage_config.return_value = {"stage_id": 1, "stage_type": "llm"}
        runtime._omni_master_server.get_allocation.return_value.init_gpu_uuids = ()
        runtime._omni_master_server.get_allocation.return_value.mp_group = None

        fake_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size_local=1))
        fake_addresses = SimpleNamespace(
            inputs=["tcp://in"], outputs=["tcp://out"], frontend_stats_publish_address=None
        )
        fake_manager = mocker.Mock()
        fake_coordinator = mocker.Mock()
        events: list[str] = []

        @contextmanager
        def _fake_connect(**kwargs):
            events.append("enter")
            try:
                yield StageReplicaResources(
                    manager=fake_manager,
                    coordinator=fake_coordinator,
                    addresses=fake_addresses,
                )
            finally:
                events.append("exit")

        plan = _make_llm_plan(
            0,
            stage_id=1,
            launch_mode="remote",
            vllm_config=fake_vllm_config,
        ).replicas[0]
        sentinel_client = SimpleNamespace()

        mock_connect = mocker.patch.object(runtime_mod, "connect_remote_engine_cores", side_effect=_fake_connect)
        client_kwargs: dict[str, Any] = {}

        def _capture_make_async_mp_client(**kwargs):
            client_kwargs.update(kwargs)
            events.append("attach")
            return sentinel_client

        mocker.patch.object(
            StageEngineCoreClientBase,
            "make_async_mp_client",
            side_effect=_capture_make_async_mp_client,
        )

        result = runtime._initialize_remote_replica(plan, stage_init_timeout=60)

        assert result is sentinel_client
        runtime._omni_master_server.get_stage_config.assert_called_once_with(1, timeout_s=60, replica_id=0)
        assert mock_connect.call_args.kwargs["vllm_config"].parallel_config.data_parallel_size_local == 0
        assert mock_connect.call_args.kwargs["stage_id"] == 1
        assert mock_connect.call_args.kwargs["replica_id"] == 0
        assert client_kwargs["log_stats"] is True
        assert client_kwargs["metadata"].model_stage == "thinker"
        assert events == ["enter", "exit", "attach"]

    def test_initialize_llm_replica_remote_missing_registered_stage_config_raises(self, mocker: MockerFixture):
        runtime = DistStageRuntime(
            stage_configs=[],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=None,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
        )
        runtime._omni_master_server = mocker.Mock(spec=OmniMasterServer)
        runtime._omni_master_server.get_stage_config.return_value = None

        plan = _make_llm_plan(0, stage_id=1, launch_mode="remote").replicas[0]

        with pytest.raises(ValueError, match="registered without stage config"):
            runtime._initialize_remote_replica(plan, stage_init_timeout=60)

    def test_initialize_llm_replica_remote_attach_failure_cleans_up_started_resources(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod

        runtime = DistStageRuntime(
            stage_configs=[],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=None,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
        )
        runtime._omni_master_server = mocker.Mock(spec=OmniMasterServer)
        runtime._omni_master_server.get_stage_config.return_value = {"stage_id": 1, "stage_type": "llm"}
        runtime._omni_master_server.get_allocation.return_value.init_gpu_uuids = ()
        runtime._omni_master_server.get_allocation.return_value.mp_group = None

        fake_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size_local=1))
        fake_addresses = SimpleNamespace(
            inputs=["tcp://in"], outputs=["tcp://out"], frontend_stats_publish_address=None
        )
        fake_manager = mocker.Mock()
        fake_coordinator = mocker.Mock()

        @contextmanager
        def _fake_connect(**kwargs):
            yield StageReplicaResources(
                manager=fake_manager,
                coordinator=fake_coordinator,
                addresses=fake_addresses,
            )

        plan = _make_llm_plan(
            0,
            stage_id=1,
            launch_mode="remote",
            vllm_config=fake_vllm_config,
        ).replicas[0]
        mocker.patch.object(runtime_mod, "connect_remote_engine_cores", side_effect=_fake_connect)
        mocker.patch.object(
            StageEngineCoreClientBase,
            "make_async_mp_client",
            side_effect=RuntimeError("attach failed"),
        )

        with pytest.raises(RuntimeError, match="attach failed"):
            runtime._initialize_remote_replica(plan, stage_init_timeout=60)

        fake_manager.shutdown.assert_called_once()
        fake_coordinator.shutdown.assert_called_once()

    def test_initialize_local_llm_replica_uses_shared_launcher(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod
        from vllm_omni.platforms import current_omni_platform

        runtime = DistStageRuntime(
            stage_configs=[],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=None,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
        )
        runtime._omni_master_server = mocker.Mock(spec=OmniMasterServer)
        runtime._coordinator_runtime = None
        runtime._stage_configs = []

        mocker.patch("vllm_omni.engine.cuda_mps.physical_gpu_uuid", return_value="GPU-A")
        fake_vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size_local=1, local_world_size=1)
        )
        fake_addresses = SimpleNamespace(
            inputs=["tcp://in"], outputs=["tcp://out"], frontend_stats_publish_address=None
        )

        @contextmanager
        def _fake_launch(**kwargs):
            yield StageReplicaResources(
                manager=mocker.Mock(),
                addresses=fake_addresses,
            )

        plan = _make_llm_plan(
            0,
            stage_id=0,
            launch_mode="local",
            vllm_config=fake_vllm_config,
        ).replicas[0]
        sentinel_client = SimpleNamespace()

        device_env_var = current_omni_platform.device_control_env_var
        prev_device_env = os.environ.get(device_env_var)
        os.environ[device_env_var] = "0"
        runtime._init_visible_devices_baseline = "0"

        mocker.patch.object(runtime_mod, "build_engine_args_dict", return_value={})
        mocker.patch.object(runtime_mod, "acquire_device_locks", return_value=[])
        mocker.patch.object(runtime_mod, "release_device_locks")
        mock_launch = mocker.patch.object(runtime_mod, "launch_stage_replica", side_effect=_fake_launch)
        mocker.patch.object(
            StageEngineCoreClientBase,
            "make_async_mp_client",
            side_effect=lambda **_: sentinel_client,
        )
        try:
            result = runtime._initialize_local_llm_replica(plan, stage_init_timeout=60)
        finally:
            if prev_device_env is None:
                os.environ.pop(device_env_var, None)
            else:
                os.environ[device_env_var] = prev_device_env

        assert result is sentinel_client
        assert mock_launch.call_args.kwargs["stage_id"] == 0
        assert mock_launch.call_args.kwargs["stage_config"] is plan.stage_cfg
        assert mock_launch.call_args.kwargs["replica_id"] == 0
        assert mock_launch.call_args.kwargs["omni_master_server"] is runtime._omni_master_server

    def test_initialize_diffusion_replica_remote_uses_from_addresses(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod

        runtime = DistStageRuntime(
            stage_configs=[],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=None,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
        )
        runtime._omni_master_server = mocker.Mock(spec=OmniMasterServer)
        runtime._omni_master_server.get_stage_config.return_value = {"stage_id": 1, "stage_type": "diffusion"}

        def _fake_connect(**kwargs):
            @contextmanager
            def _ctx():
                yield StageReplicaResources(
                    addresses=SimpleNamespace(
                        inputs=["tcp://in"],
                        outputs=["tcp://out"],
                    )
                )

            return _ctx()

        plan = _make_diffusion_plan(1, stage_id=1, launch_mode="remote").replicas[0]
        sentinel_client = SimpleNamespace()

        mock_connect = mocker.patch.object(runtime_mod, "connect_remote_diffusion_proc", side_effect=_fake_connect)
        mock_from_addresses = mocker.patch(
            "vllm_omni.diffusion.stage_diffusion_client.StageDiffusionClient.from_addresses",
            return_value=sentinel_client,
        )

        result = runtime._initialize_remote_replica(plan, stage_init_timeout=60)

        assert result is sentinel_client
        runtime._omni_master_server.get_stage_config.assert_called_once_with(1, timeout_s=60, replica_id=0)
        mock_connect.assert_called_once_with(
            omni_master_server=runtime._omni_master_server,
            stage_id=1,
            replica_id=0,
        )
        mock_from_addresses.assert_called_once()
        assert mock_from_addresses.call_args.args[0].final_output_type == "image"

    def test_initialize_local_diffusion_replica_registers_with_master(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod
        from vllm_omni.platforms import current_omni_platform

        runtime = DistStageRuntime(
            stage_configs=[],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=None,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
        )
        runtime._omni_master_server = mocker.Mock(spec=OmniMasterServer)
        runtime._omni_master_server.address = "127.0.0.1"
        runtime._omni_master_server.port = 25000
        runtime._coordinator_runtime = None

        plan = _make_diffusion_plan(0, stage_id=0, launch_mode="local").replicas[0]
        sentinel_client = SimpleNamespace()
        proc = mocker.Mock()

        device_env_var = current_omni_platform.device_control_env_var
        prev_device_env = os.environ.get(device_env_var)
        os.environ[device_env_var] = "0"
        runtime._init_visible_devices_baseline = "0"

        mocker.patch.object(runtime_mod, "inject_kv_stage_info")
        od_config = SimpleNamespace(
            max_num_seqs=4,
            parallel_config=SimpleNamespace(world_size=1),
            distributed_executor_backend="mp",
        )
        mocker.patch("vllm_omni.engine.stage_engine_startup.build_diffusion_config", return_value=od_config)
        mock_register = mocker.patch(
            "vllm_omni.engine.stage_engine_startup.register_stage_with_omni_master",
            return_value=StageRegistrationResponse(
                handshake_address="tcp://127.0.0.1:26001",
                input_address="tcp://127.0.0.1:26002",
                output_address="tcp://127.0.0.1:26003",
                replica_id=0,
                coordinator_router_address=None,
            ),
        )
        fake_manager = SimpleNamespace(
            proc=proc,
            addresses=SimpleNamespace(
                inputs=["tcp://127.0.0.1:26002"],
                outputs=["tcp://127.0.0.1:26003"],
            ),
        )
        mock_manager = mocker.patch(
            "vllm_omni.diffusion.stage_diffusion_proc.StageDiffusionProcManager",
            return_value=fake_manager,
        )
        mock_from_addresses = mocker.patch(
            "vllm_omni.diffusion.stage_diffusion_client.StageDiffusionClient.from_addresses",
            return_value=sentinel_client,
        )

        try:
            result = runtime._initialize_local_diffusion_replica(plan, stage_init_timeout=60)
        finally:
            if prev_device_env is None:
                os.environ.pop(device_env_var, None)
            else:
                os.environ[device_env_var] = prev_device_env

        assert result is sentinel_client
        assert od_config.max_num_seqs == 4
        mock_register.assert_called_once_with(
            omni_master_address="127.0.0.1",
            omni_master_port=25000,
            omni_stage_id=0,
            omni_stage_config=plan.stage_cfg,
            replica_id=0,
        )
        mock_manager.assert_called_once_with(
            model="fake-model",
            od_config=od_config,
            stage_init_timeout=60,
            handshake_address="tcp://127.0.0.1:26001",
            addresses=mocker.ANY,
            omni_coordinator_address=None,
            omni_stage_id=0,
            omni_replica_id=0,
        )
        assert mock_manager.call_args.kwargs["addresses"].inputs == ["tcp://127.0.0.1:26002"]
        assert mock_manager.call_args.kwargs["addresses"].outputs == ["tcp://127.0.0.1:26003"]
        mock_from_addresses.assert_called_once_with(
            plan.metadata,
            request_address="tcp://127.0.0.1:26002",
            response_address="tcp://127.0.0.1:26003",
            proc_manager=mocker.ANY,
        )
        assert mock_from_addresses.call_args.kwargs["proc_manager"].proc is proc

    def test_initialize_local_custom_diffusion_replica_uses_inline_client(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod
        from vllm_omni.platforms import current_omni_platform

        runtime = DistStageRuntime(
            stage_configs=[],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=None,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
        )
        runtime._omni_master_server = mocker.Mock(spec=OmniMasterServer)
        runtime._coordinator_runtime = None
        plan = _make_diffusion_plan(0, stage_id=0, launch_mode="local").replicas[0]
        plan.stage_cfg.engine_args = {"custom_pipeline_args": {"pipeline_class": "test.CustomPipeline"}}
        sentinel_client = SimpleNamespace()
        mock_launch = mocker.patch.object(
            runtime_mod,
            "launch_diffusion_stage_replica",
            return_value=(sentinel_client, StageReplicaResources()),
        )
        mocker.patch.object(runtime_mod, "inject_kv_stage_info")

        device_env_var = current_omni_platform.device_control_env_var
        prev_device_env = os.environ.get(device_env_var)
        os.environ[device_env_var] = "0"
        runtime._init_visible_devices_baseline = "0"
        try:
            result = runtime._initialize_local_diffusion_replica(plan, stage_init_timeout=60)
        finally:
            if prev_device_env is None:
                os.environ.pop(device_env_var, None)
            else:
                os.environ[device_env_var] = prev_device_env

        assert result is sentinel_client
        assert mock_launch.call_args.kwargs["use_inline"] is True

    def test_initialize_local_diffusion_replica_failure_terminates_proc(self, mocker: MockerFixture):
        import vllm_omni.engine.stage_runtime as runtime_mod
        from vllm_omni.platforms import current_omni_platform

        runtime = DistStageRuntime(
            stage_configs=[],
            model="fake-model",
            config_path="/fake/stages.yaml",
            stage_init_timeout=60,
            async_chunk=False,
            single_stage_id_filter=None,
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
        )
        runtime._omni_master_server = mocker.Mock(spec=OmniMasterServer)
        runtime._omni_master_server.address = "127.0.0.1"
        runtime._omni_master_server.port = 25000
        runtime._coordinator_runtime = None

        plan = _make_diffusion_plan(0, stage_id=0, launch_mode="local").replicas[0]

        device_env_var = current_omni_platform.device_control_env_var
        prev_device_env = os.environ.get(device_env_var)
        os.environ[device_env_var] = "0"
        runtime._init_visible_devices_baseline = "0"

        mocker.patch.object(runtime_mod, "inject_kv_stage_info")
        od_config = SimpleNamespace(
            max_num_seqs=None,
            parallel_config=SimpleNamespace(world_size=1),
            distributed_executor_backend="mp",
        )
        mocker.patch("vllm_omni.engine.stage_engine_startup.build_diffusion_config", return_value=od_config)
        mocker.patch(
            "vllm_omni.engine.stage_engine_startup.register_stage_with_omni_master",
            return_value=StageRegistrationResponse(
                handshake_address="tcp://127.0.0.1:26001",
                input_address="tcp://127.0.0.1:26002",
                output_address="tcp://127.0.0.1:26003",
                replica_id=0,
                coordinator_router_address=None,
            ),
        )
        mocker.patch(
            "vllm_omni.diffusion.stage_diffusion_proc.StageDiffusionProcManager",
            side_effect=RuntimeError("handshake failed"),
        )

        try:
            with pytest.raises(RuntimeError, match="handshake failed"):
                runtime._initialize_local_diffusion_replica(plan, stage_init_timeout=60)
        finally:
            if prev_device_env is None:
                os.environ.pop(device_env_var, None)
            else:
                os.environ[device_env_var] = prev_device_env


# ---------------------------------------------------------------------------
# Stage engine startup helpers
# ---------------------------------------------------------------------------


class TestConnectRemoteEngineCoresCoordinator:
    @staticmethod
    def _build_vllm_config(
        mocker: MockerFixture, *, dp_rank: int = 0, offline_mode: bool = False, needs_dp_coordinator: bool = True
    ) -> Any:
        parallel_config = mocker.Mock()
        parallel_config.data_parallel_size_local = 1
        parallel_config.data_parallel_size = 2
        parallel_config.data_parallel_rank = dp_rank
        parallel_config.data_parallel_rank_local = 0 if offline_mode else None

        vllm_config = mocker.Mock()
        vllm_config.parallel_config = parallel_config
        vllm_config.needs_dp_coordinator = needs_dp_coordinator
        vllm_config.model_config = mocker.Mock(is_moe=False)
        return vllm_config

    def test_uses_registered_coordinator_addresses(self, mocker: MockerFixture):
        vllm_config = self._build_vllm_config(mocker, dp_rank=0, offline_mode=False, needs_dp_coordinator=True)

        omni_master_server = mocker.Mock(spec=OmniMasterServer)
        omni_master_server.get_zmq_addresses.return_value = EngineZmqAddresses(
            inputs=["tcp://client-in"],
            outputs=["tcp://client-out"],
        )
        omni_master_server.get_allocation.return_value = mocker.Mock(handshake_bind_address="tcp://127.0.0.1:26001")
        omni_master_server.get_stage_coordinator_addresses.return_value = StageCoordinatorAddresses(
            coordinator_input="tcp://coord-in",
            coordinator_output="tcp://coord-out",
            frontend_stats_publish_address="tcp://stats",
        )

        @contextmanager
        def fake_socket_ctx(*args, **kwargs):
            yield mocker.Mock()

        mocker.patch("vllm_omni.engine.stage_engine_startup.zmq_socket_ctx", return_value=fake_socket_ctx())
        mock_wait = mocker.patch("vllm_omni.engine.stage_engine_startup.wait_for_engine_startup", autospec=True)
        with connect_remote_engine_cores(
            vllm_config=vllm_config,
            omni_master_server=omni_master_server,
            stage_id=7,
            replica_id=2,
        ) as resources:
            assert resources.coordinator is None
            yielded_addresses = resources.addresses
            assert yielded_addresses is not None
            assert yielded_addresses.coordinator_input == "tcp://coord-in"
            assert yielded_addresses.coordinator_output == "tcp://coord-out"
            assert yielded_addresses.frontend_stats_publish_address == "tcp://stats"

        omni_master_server.get_zmq_addresses.assert_called_once_with(7, replica_id=2)
        omni_master_server.get_stage_coordinator_addresses.assert_called_once_with(7, replica_id=2)
        omni_master_server.get_allocation.assert_called_once_with(7, replica_id=2)
        mock_wait.assert_called_once()

    def test_defaults_to_no_coordinator_addresses_when_none_registered(self, mocker: MockerFixture):
        vllm_config = self._build_vllm_config(mocker, dp_rank=0, offline_mode=False, needs_dp_coordinator=True)

        omni_master_server = mocker.Mock(spec=OmniMasterServer)
        omni_master_server.get_zmq_addresses.return_value = EngineZmqAddresses(
            inputs=["tcp://client-in"],
            outputs=["tcp://client-out"],
        )
        omni_master_server.get_allocation.return_value = mocker.Mock(handshake_bind_address="tcp://127.0.0.1:26001")
        omni_master_server.get_stage_coordinator_addresses.return_value = StageCoordinatorAddresses()

        @contextmanager
        def fake_socket_ctx(*args, **kwargs):
            yield mocker.Mock()

        mocker.patch("vllm_omni.engine.stage_engine_startup.zmq_socket_ctx", return_value=fake_socket_ctx())
        mocker.patch("vllm_omni.engine.stage_engine_startup.wait_for_engine_startup", autospec=True)
        with connect_remote_engine_cores(
            vllm_config=vllm_config,
            omni_master_server=omni_master_server,
            stage_id=7,
        ) as resources:
            assert resources.coordinator is None
            yielded_addresses = resources.addresses
            assert yielded_addresses is not None
            assert yielded_addresses.coordinator_input is None
            assert yielded_addresses.coordinator_output is None
            assert yielded_addresses.frontend_stats_publish_address is None

    def test_connect_remote_diffusion_proc_waits_for_headless_remote(self, mocker: MockerFixture):
        omni_master_server = mocker.Mock(spec=OmniMasterServer)
        omni_master_server.get_zmq_addresses.return_value = EngineZmqAddresses(
            inputs=["tcp://client-in"],
            outputs=["tcp://client-out"],
        )
        omni_master_server.get_allocation.return_value = mocker.Mock(handshake_bind_address="tcp://127.0.0.1:26001")

        @contextmanager
        def fake_socket_ctx(*args, **kwargs):
            yield mocker.Mock()

        mocker.patch("vllm_omni.engine.stage_engine_startup.zmq_socket_ctx", return_value=fake_socket_ctx())
        mock_wait = mocker.patch("vllm_omni.engine.stage_engine_startup.wait_for_engine_startup", autospec=True)

        with connect_remote_diffusion_proc(
            omni_master_server=omni_master_server,
            stage_id=7,
            replica_id=2,
        ) as resources:
            assert resources.addresses is omni_master_server.get_zmq_addresses.return_value

        omni_master_server.get_zmq_addresses.assert_called_once_with(7, replica_id=2)
        omni_master_server.get_allocation.assert_called_once_with(7, replica_id=2)
        mock_wait.assert_called_once()
        _, core_engines, parallel_config, _, _, launch = mock_wait.call_args.args
        assert launch.addresses is omni_master_server.get_zmq_addresses.return_value
        assert core_engines[0].local is False
        assert parallel_config.data_parallel_size_local == 0


class TestLaunchOmniCoreEngines:
    def test_registers_stage_once_and_reuses_handshake_for_all_local_engines(self, mocker: MockerFixture):
        parallel_config = mocker.Mock(
            data_parallel_size_local=2,
            data_parallel_size=4,
            data_parallel_rank=3,
        )
        vllm_config = mocker.Mock(parallel_config=parallel_config)

        omni_master_server = mocker.Mock(spec=OmniMasterServer)
        omni_master_server.address = "127.0.0.1"
        omni_master_server.port = 26000
        omni_master_server.get_allocation.return_value = mocker.Mock(handshake_bind_address="tcp://127.0.0.1:26001")

        stage_config = {"stage_id": 7, "stage_type": "llm"}
        local_engine_manager = mocker.Mock()

        @contextmanager
        def fake_socket_ctx(*args, **kwargs):
            yield mocker.Mock()

        mock_register = mocker.patch(
            "vllm_omni.engine.stage_engine_startup.register_stage_with_omni_master",
            return_value=StageRegistrationResponse(
                handshake_address="tcp://127.0.0.1:26001",
                input_address="tcp://client-in",
                output_address="tcp://client-out",
                replica_id=2,
                coordinator_router_address=None,
            ),
        )
        mocker.patch("vllm_omni.engine.stage_engine_startup.zmq_socket_ctx", return_value=fake_socket_ctx())
        mock_manager_cls = mocker.patch(
            "vllm_omni.engine.stage_engine_startup.CoreEngineProcManager",
            return_value=local_engine_manager,
        )
        mocker.patch("vllm_omni.engine.stage_engine_startup.wait_for_engine_startup_with_deadline", autospec=True)
        with _launch_omni_core_engines(
            vllm_config=vllm_config,
            executor_class=mocker.Mock(),
            log_stats=False,
            omni_master_server=omni_master_server,
            stage_id=7,
            stage_config=stage_config,
            replica_id=2,
        ) as (yielded_manager, yielded_coordinator, yielded_addresses):
            assert yielded_manager is local_engine_manager
            assert yielded_coordinator is None
            assert yielded_addresses is not None

        mock_register.assert_called_once_with(
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
            omni_stage_id=7,
            omni_stage_config=stage_config,
            coordinator=None,
            replica_id=2,
        )
        omni_master_server.get_zmq_addresses.assert_called_once_with(7, replica_id=2)
        omni_master_server.get_allocation.assert_called_once_with(7, replica_id=2)
        manager_kwargs = mock_manager_cls.call_args.kwargs
        assert manager_kwargs["local_engine_count"] == 2
        assert manager_kwargs["start_index"] == 3
        assert manager_kwargs["local_start_index"] == 0
        assert manager_kwargs["handshake_address"] == "tcp://127.0.0.1:26001"
        # Upstream CoreEngineProcManager takes collect_stats since vLLM v0.35.
        assert manager_kwargs["collect_stats"] is False
        assert "log_stats" not in manager_kwargs

    def test_registers_stage_with_coordinator_when_started(self, mocker: MockerFixture):
        parallel_config = mocker.Mock(
            data_parallel_size_local=1,
            data_parallel_size=2,
            data_parallel_rank=0,
        )
        vllm_config = mocker.Mock(
            parallel_config=parallel_config,
            needs_dp_coordinator=True,
            model_config=mocker.Mock(is_moe=False),
            cache_config=mocker.Mock(),
        )

        omni_master_server = mocker.Mock(spec=OmniMasterServer)
        omni_master_server.address = "127.0.0.1"
        omni_master_server.port = 26000
        omni_master_server.get_zmq_addresses.return_value = EngineZmqAddresses(
            inputs=["tcp://client-in"],
            outputs=["tcp://client-out"],
        )
        omni_master_server.get_allocation.return_value = mocker.Mock(handshake_bind_address="tcp://127.0.0.1:26001")

        coordinator = mocker.Mock()
        coordinator.proc.pid = 1234
        coordinator.get_engine_socket_addresses.return_value = ("tcp://coord-in", "tcp://coord-out")
        coordinator.get_stats_publish_address.return_value = "tcp://stats"

        @contextmanager
        def fake_socket_ctx(*args, **kwargs):
            yield mocker.Mock()

        mocker.patch("vllm_omni.engine.stage_engine_startup.DPCoordinator", return_value=coordinator)
        mock_register = mocker.patch(
            "vllm_omni.engine.stage_engine_startup.register_stage_with_omni_master",
            return_value=StageRegistrationResponse(
                handshake_address="tcp://127.0.0.1:26001",
                input_address="tcp://client-in",
                output_address="tcp://client-out",
                replica_id=3,
                coordinator_router_address=None,
            ),
        )
        mocker.patch("vllm_omni.engine.stage_engine_startup.zmq_socket_ctx", return_value=fake_socket_ctx())
        local_engine_manager = mocker.Mock()
        mocker.patch(
            "vllm_omni.engine.stage_engine_startup.CoreEngineProcManager",
            return_value=local_engine_manager,
        )
        mock_wait = mocker.patch(
            "vllm_omni.engine.stage_engine_startup.wait_for_engine_startup_with_deadline", autospec=True
        )
        with _launch_omni_core_engines(
            vllm_config=vllm_config,
            executor_class=mocker.Mock(),
            log_stats=False,
            omni_master_server=omni_master_server,
            stage_id=7,
            stage_config={"stage_id": 7},
            replica_id=3,
            stage_init_timeout=42,
        ) as (_, yielded_coordinator, yielded_addresses):
            assert yielded_coordinator is coordinator
            assert yielded_addresses.coordinator_input == "tcp://coord-in"
            assert yielded_addresses.coordinator_output == "tcp://coord-out"
            assert yielded_addresses.frontend_stats_publish_address == "tcp://stats"

        mock_register.assert_called_once_with(
            omni_master_address="127.0.0.1",
            omni_master_port=26000,
            omni_stage_id=7,
            omni_stage_config={"stage_id": 7},
            coordinator=coordinator,
            replica_id=3,
        )
        mock_wait.assert_called_once()
        # stage_init_timeout must bound the distributed local launch as well.
        assert mock_wait.call_args.kwargs["timeout"] == 42
        assert mock_wait.call_args.kwargs["kill_processes"] == local_engine_manager.shutdown


def test_init_gpu_uuids_preserves_mig_instance(mocker):
    from vllm_omni.engine import stage_engine_startup as startup

    mocker.patch.object(startup.current_omni_platform, "is_cuda", return_value=True)
    instance = "MIG-9a02e946-cc58-5170-8f81-054dc1432a52"
    pc = SimpleNamespace(data_parallel_size_local=1, data_parallel_size=2, local_world_size=1)
    assert startup.init_gpu_uuids(f"{instance},1", pc) == (instance,)


@pytest.mark.parametrize("devices", [None, "1"])
def test_ray_admission_does_not_infer_worker_gpus_from_driver(mocker, devices):
    from vllm_omni.engine import stage_engine_startup as startup

    mocker.patch.object(startup.current_omni_platform, "is_cuda", return_value=True)
    resolve = mocker.patch("vllm_omni.engine.cuda_mps.physical_gpu_uuid", side_effect=AssertionError("driver lookup"))
    pc = SimpleNamespace(use_ray=True, data_parallel_size_local=1, local_world_size=16)
    ray = startup.init_gpu_uuids(devices, pc)
    resolve.assert_not_called()
    runtime = _gpu_runtime()
    for first, second in [(ray, ("GPU-B",)), (("GPU-B",), ray), (ray, ray)]:
        with runtime._reserve_init_gpus(first), pytest.raises(TimeoutError), runtime._reserve_init_gpus(second):
            pytest.fail("Ray placement can overlap any CUDA worker")
    assert not runtime._initializing_gpus
    runtime._record_unconfirmed_init(ray)
    with pytest.raises(RuntimeError, match="unconfirmed"), runtime._reserve_init_gpus(("GPU-B",)):
        pytest.fail("admitted after an unconfirmed Ray launch")


@pytest.mark.parametrize(
    ("devices", "env_device"),
    [("1", None), (None, "4"), ("1", "7")],
    ids=["devices", "env-only", "devices-override-env"],
)
def test_shared_gpu_waits_for_ready_while_disjoint_gpu_starts(mocker, monkeypatch, devices, env_device):
    """Exercise the registration payload and the upstream HELLO/INIT/READY protocol."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import msgspec
    import zmq
    from vllm.utils.network_utils import get_open_port

    from vllm_omni.engine import stage_engine_startup as startup

    master = OmniMasterServer("127.0.0.1", get_open_port(), [1, 2])
    runtime = DistStageRuntime(
        stage_configs=[],
        model="test",
        config_path=None,
        stage_init_timeout=5,
        async_chunk=False,
        single_stage_id_filter=0,
        omni_master_address=master.address,
        omni_master_port=master.port,
    )
    runtime._omni_master_server = master
    pc = SimpleNamespace(
        local_world_size=1,
        data_parallel_size=1,
        data_parallel_size_local=1,
        data_parallel_rank=0,
        data_parallel_hybrid_lb=False,
        data_parallel_external_lb=False,
    )
    config = SimpleNamespace(parallel_config=pc, cache_config=None)
    mocker.patch.object(startup.current_omni_platform, "is_cuda", return_value=True)
    mocker.patch(
        "vllm_omni.engine.cuda_mps.physical_gpu_uuid", side_effect=lambda d: {"4": "GPU-A", "7": "GPU-B"}.get(d, d)
    )
    manager = mocker.patch("vllm_omni.engine.stage_engine_core_proc_manager.StageEngineCoreProcManager")
    mocker.patch.object(StageEngineCoreClientBase, "make_async_mp_client")
    entered = threading.Event()
    release = threading.Event()

    def local_init(*args, **kwargs):
        entered.set()
        assert release.wait(8)

    mocker.patch.object(StageRuntime, "_initialize_local_llm_replica", side_effect=local_init)
    runtime._init_visible_devices_baseline = "7,4"
    local = _make_llm_plan(0, stage_id=0, launch_mode="local", vllm_config=config).replicas[0]
    env = {startup.current_omni_platform.device_control_env_var: env_device} if env_device is not None else {}
    local.metadata.runtime_cfg = SimpleNamespace(devices=devices, env=env)
    master.start()
    sockets = {}
    ctx = zmq.Context()
    pool = ThreadPoolExecutor(3)
    peers = {}
    try:
        first = pool.submit(runtime._initialize_local_llm_replica, local, 5)
        assert entered.wait(3)
        for sid, device in ((2, "GPU-A"), (1, "7")):
            monkeypatch.setenv(startup.current_omni_platform.device_control_env_var, device)
            startup.launch_headless_llm_replica(
                vllm_config=config,
                executor_class=object,
                log_stats=False,
                omni_master_address=master.address,
                omni_master_port=master.port,
                stage_id=sid,
                stage_config={"stage_id": sid},
                stage_init_timeout=600,
            )
            assert manager.call_args.kwargs["omni_handshake_timeout_s"] == 600
            sock = sockets[sid] = ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.IDENTITY, b"\0\0")
            sock.connect(manager.call_args.kwargs["handshake_address"])
            sock.send(msgspec.msgpack.encode(dict(status="HELLO", local=False, headless=True)))
            plan = _make_llm_plan(sid, stage_id=sid, launch_mode="remote", vllm_config=config).replicas[0]
            peers[sid] = pool.submit(runtime._initialize_remote_replica, plan, 5)
        assert sockets[1].poll(3000)
        assert sockets[1].recv()
        ready = msgspec.msgpack.encode(dict(status="READY", local=False, headless=True))
        sockets[1].send(ready)
        peers[1].result(timeout=3)
        assert not sockets[2].poll(200)
        release.set()
        first.result(timeout=3)
        assert sockets[2].poll(3000)
        assert sockets[2].recv()
        sockets[2].send(ready)
        peers[2].result(timeout=3)
        assert not runtime._initializing_gpus
    finally:
        release.set()
        for sid, sock in sockets.items():
            if sid in peers and not peers[sid].done():
                sock.send(msgspec.msgpack.encode(dict(status="READY", local=False, headless=True)))
            sock.close(linger=500)
        pool.shutdown(wait=False)
        ctx.term()
        master.stop()


def _gpu_runtime(timeout=0):
    return DistStageRuntime(
        stage_configs=[],
        model="test",
        config_path=None,
        stage_init_timeout=timeout,
        async_chunk=False,
        single_stage_id_filter=0,
        omni_master_address="127.0.0.1",
        omni_master_port=26000,
    )


@pytest.mark.parametrize("outcome", ["ready", "missing-ready", "follower-expired", "stale-leader"])
def test_multi_node_waits_for_follower_gpu_before_init(mocker, monkeypatch, outcome):
    """The follower shares GPU-B with another stage. Only the leader gets a route."""
    from concurrent.futures import ThreadPoolExecutor

    import msgspec
    import zmq
    from vllm.utils.network_utils import get_open_port

    from vllm_omni.engine import stage_engine_startup as startup

    runtime = _gpu_runtime(timeout=2)
    master = OmniMasterServer("127.0.0.1", get_open_port(), [1], on_mp_join=runtime._join_mp_group)
    runtime._omni_master_server = master
    pc = SimpleNamespace(
        data_parallel_size=1,
        data_parallel_size_local=1,
        data_parallel_rank=0,
        local_world_size=1,
        data_parallel_hybrid_lb=False,
        data_parallel_external_lb=False,
        nnodes_within_dp=2,
        master_addr="leader",
        master_port=29501,
        node_rank_within_dp=0,
    )
    config = SimpleNamespace(parallel_config=pc, cache_config=None)
    plan = _make_llm_plan(1, stage_id=1, launch_mode="remote", vllm_config=config).replicas[0]
    mocker.patch.object(startup.current_omni_platform, "is_cuda", return_value=True)
    mocker.patch("vllm_omni.engine.cuda_mps.physical_gpu_uuid", side_effect=lambda d: d)
    manager = mocker.patch("vllm_omni.engine.stage_engine_core_proc_manager.StageEngineCoreProcManager")
    mocker.patch.object(StageEngineCoreClientBase, "make_async_mp_client")
    monkeypatch.setattr(startup, "_POLL_PERIOD_MS", 50)
    key = startup.current_omni_platform.device_control_env_var
    monkeypatch.setenv(key, "GPU-A")
    master.start()
    try:

        def launch(deployment_id):
            startup.launch_headless_llm_replica(
                vllm_config=config,
                executor_class=object,
                log_stats=False,
                omni_master_address=master.address,
                omni_master_port=master.port,
                stage_id=1,
                stage_config={"stage_id": 1},
                expected_deployment_id=deployment_id,
            )

        if outcome == "stale-leader":
            with pytest.raises(RuntimeError, match="deployment id changed"):
                launch("previous-deployment")
            manager.assert_not_called()
            assert not master._stage_config_events[1, 0].is_set()
            assert master.get_allocation(1, 0).mp_group is None
        launch(master.deployment_id)
        assert manager.call_args.kwargs["omni_replica_base_id"] == 0
        with zmq.Context() as ctx, ctx.socket(zmq.DEALER) as sock, ThreadPoolExecutor(2) as pool:
            sock.setsockopt(zmq.IDENTITY, bytes(2))
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(manager.call_args.kwargs["handshake_address"])
            sock.send(msgspec.msgpack.encode(dict(status="HELLO", local=False, headless=True)))
            with runtime._reserve_init_gpus(("GPU-B",)):
                leader = pool.submit(runtime._initialize_remote_replica, plan, 2)
                assert not sock.poll(300), "leader must wait for all node reports"
                monkeypatch.setenv(key, "GPU-B")
                follower = pool.submit(
                    startup.wait_for_mp_admission,
                    master.address,
                    master.port,
                    master.deployment_id,
                    1,
                    SimpleNamespace(**(vars(pc) | {"node_rank_within_dp": 1})),
                    0.5 if outcome == "follower-expired" else 2,
                )
                if outcome == "follower-expired":
                    with pytest.raises(TimeoutError, match="MP admission"):
                        follower.result(timeout=1)
                    assert next(iter(runtime._mp_groups.values())).followers
                else:
                    assert not sock.poll(300)
                    assert not follower.done()
            if outcome == "follower-expired":
                with pytest.raises(TimeoutError):
                    leader.result(timeout=3)
                assert not sock.poll(100), "an expired follower cannot participate in startup"
                assert not runtime._mp_groups
                assert not runtime._unconfirmed_gpus
                with runtime._reserve_init_gpus(("GPU-A", "GPU-B")):
                    assert runtime._initializing_gpus == {"GPU-A", "GPU-B"}
                return
            assert sock.poll(1500)
            assert sock.recv()
            follower.result(timeout=2)
            assert runtime._initializing_gpus == {"GPU-A", "GPU-B"}
            assert set(master._stage_routes) == {(1, 0)}
            if outcome == "missing-ready":
                with pytest.raises(TimeoutError, match="READY"):
                    leader.result(timeout=3)
                assert runtime._unconfirmed_gpus == {"GPU-A", "GPU-B"}
            else:
                sock.send(msgspec.msgpack.encode(dict(status="READY", local=False, headless=True)))
                leader.result(timeout=2)
                assert not runtime._unconfirmed_gpus
            assert not runtime._initializing_gpus
            assert not runtime._mp_groups
    finally:
        master.stop()


def test_mp_missing_follower_releases_group_for_retry():
    from vllm_omni.engine.stage_engine_startup import MPGroup, MPJoin

    group = MPGroup(0, "leader", 29501, 2)
    runtime = _gpu_runtime()
    with pytest.raises(TimeoutError, match="followers"), runtime._reserve_init_gpus(("GPU-A",), group):
        pytest.fail("admitted without follower")
    assert not runtime._mp_groups
    assert not runtime._unconfirmed_gpus
    assert runtime._join_mp_group(MPJoin(group, 1, ("GPU-B",), joined=True), b"old") == "rejected"
    with runtime._reserve_init_gpus(("GPU-A",)):
        assert runtime._initializing_gpus == {"GPU-A"}


@pytest.mark.parametrize("outcome", ["leader-failed", "cancel", "partial-grant"])
def test_local_mp_leader_waits_for_follower_and_cleans_up(mocker, outcome):
    from concurrent.futures import ThreadPoolExecutor

    from vllm_omni.engine import stage_engine_startup as startup

    runtime = _gpu_runtime(timeout=5)
    nodes = 3 if outcome == "partial-grant" else 2
    pc = SimpleNamespace(
        local_world_size=1,
        data_parallel_size_local=1,
        nnodes_within_dp=nodes,
        master_addr="leader",
        master_port=29501,
    )
    plan = _make_llm_plan(0, stage_id=0, launch_mode="local", vllm_config=SimpleNamespace(parallel_config=pc)).replicas[
        0
    ]
    mocker.patch.object(startup.current_omni_platform, "is_cuda", return_value=True)
    mocker.patch("vllm_omni.engine.cuda_mps.physical_gpu_uuid", return_value="GPU-A")
    group = startup.MPGroup(0, "leader", 29501, nodes)
    join = startup.MPJoin(group, 1, ("GPU-B",))

    def launch(*args, **kwargs):
        assert runtime._initializing_gpus == {"GPU-A", "GPU-B"}
        assert runtime._join_mp_group(join, b"other") == "rejected"
        raise RuntimeError("leader failed before HELLO")

    local = mocker.patch.object(StageRuntime, "_initialize_local_llm_replica", side_effect=launch)
    with ThreadPoolExecutor(1) as pool:
        with runtime._init_condition:
            future = pool.submit(runtime._initialize_local_llm_replica, plan, 5)
            assert runtime._init_condition.wait_for(lambda: group in runtime._mp_groups, timeout=1)
            if outcome == "cancel":
                runtime.cancel_initialization()
            else:
                assert runtime._join_mp_group(join, b"worker") == "joined"
                if nodes == 3:
                    second = startup.MPJoin(group, 2, ("GPU-C",))
                    assert runtime._join_mp_group(second, b"other") == "joined"
                assert runtime._init_condition.wait_for(lambda: runtime._mp_groups[group].admitted, timeout=1)
                assert runtime._join_mp_group(join, b"worker") == "admitted"
                if nodes == 3:
                    runtime.cancel_initialization()
        with pytest.raises(RuntimeError, match="leader failed" if outcome == "leader-failed" else "cancelled"):
            future.result(timeout=2)
    assert local.call_count == int(outcome == "leader-failed")
    assert (
        runtime._unconfirmed_gpus
        == {
            "leader-failed": {"GPU-A", "GPU-B"},
            "cancel": set(),
            "partial-grant": {"GPU-A", "GPU-B", "GPU-C"},
        }[outcome]
    )
    assert not runtime._mp_groups
    assert not runtime._initializing_gpus


def test_gpu_reservation_releases_full_set_after_failure():
    runtime = _gpu_runtime()
    with pytest.raises(RuntimeError, match="handshake failed"), runtime._reserve_init_gpus(("A", "B")):
        with pytest.raises(TimeoutError), runtime._reserve_init_gpus(("B", "C")):
            pytest.fail("overlapping devices admitted")
        with runtime._reserve_init_gpus(("C",)):
            raise RuntimeError("handshake failed")
    with runtime._reserve_init_gpus(("B", "A", "C")):
        assert runtime._initializing_gpus == {"A", "B", "C"}


@pytest.mark.parametrize(("local_dp", "workers"), [(1, 4), (2, 2)])
def test_init_gpu_uuids_uses_host_local_workers(mocker, local_dp, workers):
    from vllm_omni.engine import stage_engine_startup as startup

    mocker.patch.object(startup.current_omni_platform, "is_cuda", return_value=True)
    resolve = mocker.patch("vllm_omni.engine.cuda_mps.physical_gpu_uuid", side_effect=lambda d: f"GPU-{d}")
    pc = SimpleNamespace(data_parallel_size_local=local_dp, tensor_parallel_size=2 * workers, local_world_size=workers)
    assert startup.init_gpu_uuids(None, pc) == ("GPU-0", "GPU-1", "GPU-2", "GPU-3")
    assert resolve.call_count == 4


@pytest.mark.parametrize("failure", ["cancel", "disconnect", "bad-hello", "no-ready", "bad-ready"])
def test_gpu_admission_after_remote_failure(mocker, failure):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import msgspec
    import zmq
    from vllm.utils.network_utils import get_open_port

    from vllm_omni.engine.stage_engine_startup import register_stage_with_omni_master

    master = OmniMasterServer("127.0.0.1", get_open_port(), [1])
    runtime = DistStageRuntime(
        stage_configs=[],
        model="test",
        config_path=None,
        stage_init_timeout=1,
        async_chunk=False,
        single_stage_id_filter=0,
        omni_master_address=master.address,
        omni_master_port=master.port,
    )
    runtime._omni_master_server = master
    pc = SimpleNamespace(
        data_parallel_size=1, data_parallel_rank=0, data_parallel_hybrid_lb=False, data_parallel_external_lb=False
    )
    plan = _make_llm_plan(
        1, stage_id=1, launch_mode="remote", vllm_config=SimpleNamespace(parallel_config=pc, cache_config=None)
    ).replicas[0]
    queued = threading.Event()
    wait = runtime._init_condition.wait

    def signal_wait(*args, **kwargs):
        queued.set()
        return wait(*args, **kwargs)

    mocker.patch.object(runtime._init_condition, "wait", side_effect=signal_wait)
    gpu = ("GPU-A", "GPU-B")
    master.start()
    pool = ThreadPoolExecutor(1)
    peer = None
    ctx = zmq.Context()
    sockets = []

    def register(devices, status="HELLO"):
        reg = register_stage_with_omni_master(
            omni_master_address=master.address,
            omni_master_port=master.port,
            omni_stage_id=1,
            omni_stage_config={"stage_id": 1},
            replica_id=None,
            gpu_uuids=devices,
        )
        sock = ctx.socket(zmq.DEALER)
        sockets.append(sock)
        sock.setsockopt(zmq.IDENTITY, bytes(2))
        sock.connect(reg.handshake_address)
        sock.send(msgspec.msgpack.encode(dict(status=status, local=False, headless=True)))
        return sock, replace(plan, replica_id=reg.replica_id)

    try:
        sock, first = register(gpu, "READY" if failure == "bad-hello" else "HELLO")
        with runtime._reserve_init_gpus(gpu):
            peer = pool.submit(runtime._initialize_remote_replica, first, 1)
            assert queued.wait(3)
            if failure == "cancel":
                runtime.cancel_initialization()
                with pytest.raises(RuntimeError, match="cancelled"):
                    peer.result(timeout=0.8)
                assert not sock.poll(50)
                return
            if failure == "disconnect":
                sock.close(linger=0)
        sent_init = failure in ("no-ready", "bad-ready")
        if sent_init:
            assert sock.poll(2000)
            assert sock.recv()
            if failure == "bad-ready":
                sock.send(msgspec.msgpack.encode(dict(status="HELLO", local=False, headless=True)))
        if failure in ("bad-hello", "bad-ready"):
            with pytest.raises(RuntimeError, match="Unexpected"):
                peer.result(timeout=3)
        else:
            with pytest.raises(TimeoutError, match="stage-1"):
                peer.result(timeout=3)

        # Keep the first peer connected. Only an outstanding INIT makes reuse unsafe.
        if sent_init:
            successor, overlapping = register(("GPU-B", "GPU-C"))
            with pytest.raises(RuntimeError, match="GPU-B"):
                runtime._initialize_remote_replica(overlapping, 1)
            assert not successor.poll(50)
            assert not master._port_reservations
        mocker.patch.object(StageEngineCoreClientBase, "make_async_mp_client")
        other, allowed = register(("GPU-C",) if sent_init else gpu)
        attached = pool.submit(runtime._initialize_remote_replica, allowed, 1)
        assert other.poll(2000)
        assert other.recv()
        other.send(msgspec.msgpack.encode(dict(status="READY", local=False, headless=True)))
        attached.result(timeout=3)
        assert not runtime._initializing_gpus
        with runtime._reserve_init_gpus(("GPU-C",) if sent_init else gpu):
            pass
    finally:
        if peer is not None and not peer.done():
            if sock.closed:
                sock = ctx.socket(zmq.DEALER)
                sockets.append(sock)
                sock.setsockopt(zmq.IDENTITY, bytes(2))
                sock.connect(master.get_allocation(1, first.replica_id).handshake_connect_address)
                sock.send(msgspec.msgpack.encode(dict(status="HELLO", local=False, headless=True)))
            sock.send(msgspec.msgpack.encode(dict(status="READY", local=False, headless=True)))
        for socket_ in sockets:
            socket_.close(linger=500)
        ctx.term()
        pool.shutdown(wait=False)
        master.stop()


def test_remote_handshake_charges_queue_time_only_to_hello(mocker):
    from contextlib import nullcontext

    from vllm_omni.engine import stage_engine_startup as startup

    sock = mocker.Mock()
    mocker.patch.object(startup, "zmq_socket_ctx", return_value=nullcontext(sock))
    mocker.patch.object(startup, "time", monotonic=lambda: 196.0)
    timer = mocker.patch.object(startup.threading, "Timer")
    with startup._remote_handshake_socket("unused", "stage-2", hello_deadline=300, timeout=300):
        sock.poll.assert_called_once_with(104_000)
        timer.assert_called_once_with(300, sock.context.term)
    timer.return_value.join.assert_called_once()
