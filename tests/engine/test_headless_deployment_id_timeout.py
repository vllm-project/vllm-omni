# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import msgspec
import pytest
from pydantic import ValidationError

from vllm_omni.engine import stage_engine_startup, stage_init_utils
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DeploymentIdFetchedError(Exception):
    pass


@pytest.fixture(scope="module")
def serve_parser():
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="subparser"))
    return parser


@pytest.mark.parametrize("model", ["qwen3_omni", "flux"])
@pytest.mark.parametrize(
    ("timeout", "expected_ms"),
    [(None, 300_000), (5, 5_000), (600, 600_000), (0, 300_000), (-1, 300_000)],
    ids=["default", "short", "long", "zero", "negative"],
)
def test_headless_deployment_id_uses_stage_timeout(monkeypatch, tmp_path, serve_parser, model, timeout, expected_ms):
    if model == "qwen3_omni":
        (tmp_path / "config.json").write_text('{"model_type": "qwen3_omni_moe"}')
        stage_id = "1"
    else:
        (tmp_path / "model_index.json").write_text('{"_class_name": "FluxPipeline"}')
        stage_id = "0"

    argv = [
        "serve",
        str(tmp_path),
        "--omni",
        "--headless",
        "--stage-id",
        stage_id,
        "--omni-master-address",
        "127.0.0.1",
        "--omni-master-port",
        "5555",
    ]
    if timeout is not None:
        argv.extend(["--stage-init-timeout", str(timeout)])
    args = serve_parser.parse_args(argv)
    monkeypatch.setenv("VLLM_DISABLE_LOG_LOGO", "1")
    monkeypatch.setattr(stage_init_utils, "prepare_engine_environment", lambda: None)
    context = Mock()
    monkeypatch.setattr(stage_engine_startup.zmq, "Context", lambda: context)

    if model == "qwen3_omni" and timeout is not None and timeout <= 0:
        with pytest.raises(ValidationError, match="stage_init_timeout"):
            OmniServeCommand.cmd(args)
        context.socket.assert_not_called()
        return

    sock = context.socket.return_value
    sock.poll.return_value = True
    sock.recv.return_value = msgspec.msgpack.encode({"deployment_id": "test-deployment"})

    def stop_after_fetch(*args, deployment_scope):
        assert deployment_scope == "test-deployment"
        raise _DeploymentIdFetchedError

    monkeypatch.setattr(stage_init_utils, "load_omni_transfer_config_for_model", stop_after_fetch)
    with pytest.raises(_DeploymentIdFetchedError):
        OmniServeCommand.cmd(args)

    sock.poll.assert_called_once_with(timeout=expected_ms)
    sock.close.assert_called_once_with(linger=0)
    context.term.assert_called_once()


def test_deployment_id_fetch_keeps_default_bound(monkeypatch):
    context = Mock()
    sock = context.socket.return_value
    sock.poll.return_value = False
    monkeypatch.setattr(stage_engine_startup.zmq, "Context", lambda: context)

    with pytest.raises(stage_engine_startup.DeploymentIdTimeoutError, match="Timed out waiting for deployment id"):
        stage_engine_startup.fetch_deployment_id(omni_master_address="127.0.0.1", omni_master_port=5555)

    sock.poll.assert_called_once_with(timeout=300_000)
    sock.close.assert_called_once_with(linger=0)
    context.term.assert_called_once()
