# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest

from vllm_omni.config import resolver
from vllm_omni.engine import stage_engine_startup, stage_init_utils
from vllm_omni.entrypoints.cli import serve

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DeploymentIdFetchedError(Exception):
    pass


@pytest.mark.parametrize("stage_type", ["llm", "diffusion"])
@pytest.mark.parametrize("stage_init_timeout", [None, 600], ids=["default", "configured"])
def test_headless_deployment_id_uses_stage_timeout(monkeypatch, stage_type, stage_init_timeout):
    stage = SimpleNamespace(stage_type=stage_type)
    config = SimpleNamespace(
        config_path="unused.yaml",
        stage_configs=[stage],
        stage_by_id=lambda _stage_id: stage,
        weight_sharing=None,
    )
    config_inputs = SimpleNamespace(
        kwargs={}, trust_remote_code=None, deploy_config_path=None, stage_overrides=None, strategy_config_path=None
    )
    monkeypatch.setattr(serve, "prepare_stage_config_inputs", lambda *args, **kwargs: config_inputs)
    monkeypatch.setattr(resolver, "resolve_omni_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(stage_init_utils, "prepare_engine_environment", lambda: None)
    monkeypatch.setattr(stage_engine_startup, "get_headless_replica_devices", lambda *args: [None])

    context = Mock()
    sock = context.socket.return_value
    poll_timeout_ms = (stage_init_timeout or 300) * 1_000
    sock.poll.side_effect = lambda *, timeout: timeout >= poll_timeout_ms
    sock.recv.return_value = msgspec.msgpack.encode({"deployment_id": "test-deployment"})
    monkeypatch.setattr(stage_engine_startup.zmq, "Context", lambda: context)

    def stop_after_fetch(*args, deployment_scope):
        assert deployment_scope == "test-deployment"
        raise _DeploymentIdFetchedError

    monkeypatch.setattr(stage_init_utils, "load_omni_transfer_config_for_model", stop_after_fetch)
    args = SimpleNamespace(
        model="unused",
        stage_id=1,
        omni_master_address="127.0.0.1",
        omni_master_port=5555,
        worker_backend="multi_process",
        get_explicit_kwargs_dict=lambda: {},
    )
    if stage_init_timeout is not None:
        args.stage_init_timeout = stage_init_timeout

    with pytest.raises(_DeploymentIdFetchedError):
        serve.run_headless(args)

    sock.poll.assert_called_once_with(timeout=poll_timeout_ms)
    sock.close.assert_called_once_with(linger=0)
    context.term.assert_called_once()


@pytest.mark.parametrize(
    "options", [{}, {"stage_init_timeout": 0}, {"stage_init_timeout": -1}], ids=["default", "zero", "negative"]
)
def test_deployment_id_fetch_keeps_default_bound(monkeypatch, options):
    context = Mock()
    sock = context.socket.return_value
    sock.poll.return_value = False
    monkeypatch.setattr(stage_engine_startup.zmq, "Context", lambda: context)

    with pytest.raises(RuntimeError, match="Timed out waiting for deployment id"):
        stage_engine_startup.fetch_deployment_id(omni_master_address="127.0.0.1", omni_master_port=5555, **options)

    sock.poll.assert_called_once_with(timeout=300_000)
    sock.close.assert_called_once_with(linger=0)
    context.term.assert_called_once()
