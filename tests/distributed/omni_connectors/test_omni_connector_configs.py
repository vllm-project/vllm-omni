# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.stage_config import get_deploy_config_path

# Use the new import path for initialization utilities
from vllm_omni.distributed.omni_connectors.utils.config import (
    stage_receives_chunks,
    stage_sends_async_output,
)
from vllm_omni.distributed.omni_connectors.utils.initialization import (
    load_omni_transfer_config,
    resolve_omni_kv_config_for_stage,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("platform", ["cuda", "npu", None])
@pytest.mark.parametrize("legacy", [False, True])
def test_platform_connector_overrides_merge_without_mutating_input(monkeypatch, platform, legacy):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    connectors = {"shm": {"name": "SharedMemoryConnector", "extra": {"common": 1, "tuned": False}}}
    stages = [
        {"stage_id": 0, "output_connectors": {"to_stage_1": "shm"}},
        {"stage_id": 1, "input_connectors": {"from_stage_0": "shm"}},
    ]
    config = (
        {"runtime": {"connectors": connectors}, "stage_args": stages}
        if legacy
        else {
            "connectors": connectors,
            "stages": stages,
        }
    )
    config["platforms"] = {"cuda": {"connectors": {"shm": {"extra": {"tuned": True}}}}}
    original = deepcopy(config)
    transfer = load_omni_transfer_config(config_dict=config)
    spec = transfer.connectors[("0", "1")]
    assert spec.name == "SharedMemoryConnector"
    assert spec.extra["common"] == 1
    assert spec.extra["tuned"] is (platform == "cuda")
    assert config == original


@pytest.mark.parametrize(
    ("platform", "connector_name"),
    [
        ("xpu", "SharedMemoryConnector"),
        ("cuda", "MooncakeTransferEngineConnector"),
        ("npu", "MooncakeTransferEngineConnector"),
    ],
)
def test_hunyuan_xpu_connector_uses_the_platform_overlay(monkeypatch, platform, connector_name):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    deploy = Path(__file__).resolve().parents[3] / "vllm_omni" / "deploy" / "hunyuan_image_3_moe.yaml"
    config = load_omni_transfer_config(config_path=deploy)
    assert config.connectors[("0", "1")].name == connector_name


def test_multihop_shm_first_writes_share_deployment_scope(tmp_path, mocker):
    import torch
    from vllm.config import VllmConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager

    transfer = load_omni_transfer_config(
        config_dict={
            "connectors": {"shm": {"name": "SharedMemoryConnector"}},
            "stages": [
                {"stage_id": 0, "output_connectors": {"to_stage_1": "shm"}},
                {
                    "stage_id": 1,
                    "input_connectors": {"from_stage_0": "shm"},
                    "output_connectors": {"to_stage_2": "shm"},
                },
                {"stage_id": 2, "input_connectors": {"from_stage_1": "shm"}},
            ],
        },
        deployment_scope=str(tmp_path),
    )
    assert transfer is not None
    assert set(transfer.connectors) == {("0", "1"), ("1", "2")}
    with ExitStack() as stack:
        managers = []
        for stage_id, role in enumerate(("sender", "sender", "receiver")):
            config, source, destination = resolve_omni_kv_config_for_stage(transfer, stage_id)
            assert config is not None
            assert config["type"] == "SharedMemoryConnector"
            assert config["role"] == role
            assert config["wakeup_scope"] == str(tmp_path)
            kv_config = {
                "stage_id": stage_id,
                "connector_config": config,
                "omni_from_stage": source,
                "omni_to_stage": destination,
                "engine_input_source": [stage_id - 1] if stage_id else [],
            }
            od_config = OmniDiffusionConfig(stage_id=stage_id, omni_kv_config=kv_config)
            if stage_id == 0:
                manager = OmniKVTransferManager.from_od_config(od_config)
            else:
                runner = DiffusionModelRunner(mocker.Mock(spec=VllmConfig), od_config, torch.device("cpu"))
                manager = runner.kv_transfer_manager
                assert manager is not None
            stack.callback(manager.close)
            managers.append(manager)

        for src, dst in ((0, 1), (1, 2)):
            edge = (str(src), str(dst))
            assert managers[src].send_stages == managers[dst].recv_stages == edge
            key = f"{tmp_path.name}-hop-{src}"
            assert managers[src].connector.put(*edge, key, {"hop": src})[0]
            assert managers[dst].connector.get(*edge, key)[0] == {"hop": src}


def test_h3_agkv2_first_write_and_inline_decoder(tmp_path, monkeypatch, mocker):
    import torch
    from vllm.config import VllmConfig

    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager
    from vllm_omni.engine.stage_init_utils import (
        build_diffusion_config,
        extract_stage_metadata_from_omni_stage_config,
        inject_kv_stage_info,
    )
    from vllm_omni.entrypoints.utils import inject_omni_kv_config
    from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_DECODE_PIPELINE
    from vllm_omni.platforms import current_omni_platform

    path = get_deploy_config_path("minimax_h3_disaggregated_16card_agkv2.yaml")
    stages = VllmOmniConfig.from_pipeline_config(MINIMAX_H3_DECODE_PIPELINE, deploy_config_path=str(path)).stage_configs
    transfer = load_omni_transfer_config(path, deployment_scope=str(tmp_path))
    assert transfer is not None
    assert set(transfer.connectors) == {("0", "1")}
    (tmp_path / "FL2VA").mkdir()
    monkeypatch.setenv(current_omni_platform.device_control_env_var, ",".join(map(str, range(16))))
    with ExitStack() as stack:
        managers = []
        for stage in stages:
            config, source, destination = resolve_omni_kv_config_for_stage(transfer, stage.stage_id)
            if config is not None:
                assert source is not None and destination is not None
                inject_omni_kv_config(stage, config, source, destination)
            inject_kv_stage_info(stage, stage.stage_id, stages)
            if stage.stage_id == 0:
                manager = OmniKVTransferManager.from_model_config(stage.connector_config)
            else:
                metadata = extract_stage_metadata_from_omni_stage_config(stage)
                od_config = build_diffusion_config(str(tmp_path), stage, metadata)
                if stage.stage_id == 1:
                    assert od_config.stage_input_payload_keys == ("encoder_output",)
                    assert not od_config.stage_output_payload_keys
                else:
                    assert not od_config.stage_input_payload_keys
                runner = DiffusionModelRunner(mocker.Mock(spec=VllmConfig), od_config, torch.device("cpu"))
                manager = runner.kv_transfer_manager
                assert manager is not None
            stack.callback(manager.close)
            managers.append(manager)

        encoder, dit, decoder = managers
        assert encoder.send_stages == dit.recv_stages == ("0", "1")
        assert encoder.connector.stage_id == 0
        key = f"{tmp_path.name}-conditioning"
        assert encoder.connector.put("0", "1", key, {"encoder_output": 1})[0]
        assert dit.connector.stage_id == 1
        assert dit.connector.get("0", "1", key)[0] == {"encoder_output": 1}
        assert decoder.config.connector_config is None
        assert decoder.connector is None


def get_config_files():
    """Helper to find config files."""
    # Go up two levels from 'tests/distributed/omni_connectors' (approx) to 'vllm-omni' root
    # Adjust based on file location: vllm-omni/tests/distributed/omni_connectors/test_omni_connector_configs.py
    # This file is 4 levels deep from root if we count from tests?
    # vllm-omni/tests/distributed/omni_connectors -> parent -> distributed -> parent -> tests -> parent -> vllm-omni
    # Let's use resolve to be safe.

    # Path(__file__) = .../vllm-omni/tests/distributed/omni_connectors/test_omni_connector_configs.py
    # .parent = omni_connectors
    # .parent = distributed
    # .parent = tests
    # .parent = vllm-omni

    base_dir = Path(__file__).resolve().parent.parent.parent.parent
    config_dir = base_dir / "vllm_omni" / "model_executor" / "stage_configs"

    if not config_dir.exists():
        return []

    return list(config_dir.glob("qwen*.yaml"))


# Collect files at module level for parametrization
config_files = get_config_files()


@pytest.mark.parametrize(
    ("role", "stage_id", "receives", "sends"),
    [
        ("sender", 0, False, True),
        ("receiver", 1, True, False),
        ("none", 1, False, False),
        (None, 0, True, False),
        (None, None, True, True),
    ],
)
def test_stage_chunk_direction_helpers(role, stage_id, receives, sends):
    extra = {} if role is None else {"role": role}
    model_config = SimpleNamespace(
        stage_id=stage_id,
        stage_connector_config={"extra": extra},
    )

    assert stage_receives_chunks(model_config) is receives
    assert stage_sends_async_output(model_config) is sends


@pytest.mark.skipif(len(config_files) == 0, reason="No config files found or directory missing")
@pytest.mark.parametrize("yaml_file", config_files, ids=lambda p: p.name)
def test_load_qwen_yaml_configs(yaml_file):
    """
    Scan and test loading of all qwen*.yaml config files.
    This ensures that existing stage configs are compatible with the OmniConnector system.
    """
    print(f"Testing config load: {yaml_file.name}")
    try:
        # Attempt to load the config
        config = load_omni_transfer_config(yaml_file)

        assert config is not None, "Config should not be None"

        # Basic validation
        # Note: Some configs might not have 'runtime' or 'connectors' section if they rely on auto-shm
        # but the load function should succeed regardless.

        # If the config defines stages, we expect connectors to be populated (either explicit or auto SHM)
        # We can't strictly assert len(config.connectors) > 0 because a single stage pipeline might have 0 edges.

        print(f"  -> Successfully loaded. Connectors: {len(config.connectors)}")

    except Exception as e:
        pytest.fail(f"Failed to load config {yaml_file.name}: {e}")


def test_receiver_auto_sender_host_resolves_to_local_address():
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec
    from vllm_omni.distributed.omni_connectors.utils.initialization import (
        resolve_connector_spec,
    )

    spec = ConnectorSpec(
        name="NixlConnector",
        extra={"host": "auto", "zmq_port": 50061, "from_stage": 1},
    )
    resolved = resolve_connector_spec(spec, stage_id=2, role="receiver")

    assert resolved.extra["sender_host"] not in {"auto", "0.0.0.0", "*", "::"}
    assert resolved.extra["sender_zmq_port"] == 50062


def test_receiver_explicit_sender_host_is_preserved():
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec
    from vllm_omni.distributed.omni_connectors.utils.initialization import (
        resolve_connector_spec,
    )

    spec = ConnectorSpec(
        name="NixlConnector",
        extra={
            "host": "auto",
            "sender_host": "10.1.2.3",
            "zmq_port": 50061,
            "from_stage": 1,
        },
    )
    resolved = resolve_connector_spec(spec, stage_id=2, role="receiver")

    assert resolved.extra["sender_host"] == "10.1.2.3"
    assert resolved.extra["sender_zmq_port"] == 50062


def test_receiver_preserves_concrete_host_without_sender_host():
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec
    from vllm_omni.distributed.omni_connectors.utils.initialization import (
        resolve_connector_spec,
    )

    spec = ConnectorSpec(
        name="NixlConnector",
        extra={"host": "192.0.2.83", "zmq_port": 50061, "from_stage": 1},
    )
    resolved = resolve_connector_spec(spec, stage_id=2, role="receiver")

    assert resolved.extra["sender_host"] == "192.0.2.83"


def test_receiver_normalizes_explicit_auto_sender_host():
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec
    from vllm_omni.distributed.omni_connectors.utils.initialization import (
        resolve_connector_spec,
    )

    spec = ConnectorSpec(
        name="NixlConnector",
        extra={
            "host": "auto",
            "sender_host": "auto",
            "zmq_port": 50061,
            "from_stage": 1,
        },
    )
    resolved = resolve_connector_spec(spec, stage_id=2, role="receiver")

    assert resolved.extra["sender_host"] != "auto"


def test_receiver_auto_uses_producer_route_address(monkeypatch):
    from vllm_omni.distributed.omni_connectors.utils import initialization
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec

    monkeypatch.setattr(initialization, "resolve_local_host", lambda: "10.0.0.7")
    spec = ConnectorSpec(
        name="NixlConnector",
        extra={"host": "auto", "zmq_port": 50061, "from_stage": 1},
    )
    resolved = initialization.resolve_connector_spec(spec, stage_id=2, role="receiver")

    assert resolved.extra["sender_host"] == "10.0.0.7"


@pytest.mark.parametrize(
    "name",
    ["MooncakeTransferEngineConnector", "MoriTransferEngineConnector", "YuanrongTransferEngineConnector"],
)
@pytest.mark.parametrize(
    ("hosts", "expected"),
    [
        ({}, "127.0.0.1"),
        ({"host": "auto"}, "auto"),
        ({"host": "auto", "sender_host": "192.0.2.19"}, "192.0.2.19"),
        ({"host": "192.0.2.19", "sender_host": "auto"}, "auto"),
    ],
)
def test_receiver_non_nixl_retains_configured_sender_host(monkeypatch, name, hosts, expected):
    from vllm_omni.distributed.omni_connectors.utils import initialization
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec

    def unexpected_route_lookup():
        pytest.fail("Non-NIXL receiver attempted to infer a local sender address")

    monkeypatch.setattr(initialization, "resolve_local_host", unexpected_route_lookup)
    spec = ConnectorSpec(name=name, extra={**hosts, "zmq_port": 50061, "from_stage": 1})
    resolved = initialization.resolve_connector_spec(spec, stage_id=2, role="receiver")

    assert resolved.extra["sender_host"] == expected
    assert resolved.extra["sender_zmq_port"] == 50062
