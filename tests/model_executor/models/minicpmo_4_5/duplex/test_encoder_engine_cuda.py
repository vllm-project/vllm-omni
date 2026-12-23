# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import socket
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

from tests.helpers.mark import hardware_marks
from vllm_omni.distributed.ec_transfer.connector import EncoderIPCConnector
from vllm_omni.distributed.ec_transfer.errors import EncoderRequestError
from vllm_omni.distributed.ec_transfer.server import EncoderServer
from vllm_omni.distributed.ec_transfer.transport import capture_encoder_work, receive_message
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_client import _Endpoint
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_engine import MiniCPMODuplexEncoder

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


class _EchoRuntime:
    def __init__(self, device: torch.device):
        self.device = device
        self.sessions: dict[object, object] = {}
        self.thinker = SimpleNamespace(vision_packed_encode=True)

    @staticmethod
    def batches_audio_encoder() -> bool:
        return True

    def dispatch(self, operation, payload):
        if operation == "vision":
            (first, empty), (second,) = (f["pixel_values"][0] for f in payload)
            assert empty.shape == (0, 7) and second.shape == (5, 1)
            if not payload[0]["tgt_sizes"]:
                first.square()
                raise ValueError("bad frame")
            assert payload[0]["tgt_sizes"][0].tolist() == [[1, 2], [0, 7]]
            rows = first + second
            return ([rows, rows[:0]], None)
        if operation == "audio":
            # Large payload (>16 MiB) triggers host EC fallback past the IPC slot.
            return [
                torch.full((513, 16384), float(idx + 1), dtype=torch.bfloat16, device=self.device)
                for _, idx, _ in payload
            ]
        raise ValueError(f"Unsupported operation {operation!r}")


class _FakeEngine:
    def __init__(self, model: MiniCPMODuplexEncoder, connector: EncoderIPCConnector, mc):
        self.model = model
        self.connector = connector
        self.requests: list[Any] = []
        self.vllm_config = SimpleNamespace(
            model_config=mc,
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16384),
        )
        self.model_executor = SimpleNamespace(
            driver_worker=SimpleNamespace(worker=SimpleNamespace(get_model=lambda: model))
        )

    def add_request(self, request) -> None:
        self.requests.append(request)

    def step(self):
        requests, self.requests = self.requests, []
        slots = torch.tensor([req.mm_features[0].data["duplex_slot"].data.item() for req in requests])
        tensors = self.model.embed_multimodal(duplex_slot=slots)
        outputs = []
        for req, tensor in zip(requests, tensors, strict=True):
            key = req.mm_features[0].identifier
            self.connector.save_caches({key: tensor}, key)
            outputs.append(SimpleNamespace(finished=True, request_id=key, ec_transfer_params={key: {}}))
        return {0: SimpleNamespace(outputs=outputs)}, True

    def post_step(self, executed: bool) -> None:
        assert executed


def _run_encoder_server(directory: str, owner_sock: socket.socket) -> None:
    device = torch.device("cuda", 0)
    torch.accelerator.set_device_index(0)
    mc = SimpleNamespace(model="mini", revision="rev", dtype=torch.bfloat16)
    transfer = ECTransferConfig(
        ec_connector="ECExampleConnector",
        ec_role="ec_producer",
        ec_connector_extra_config={"shared_storage_path": directory},
    )
    connector = EncoderIPCConnector(
        SimpleNamespace(model_config=None, ec_transfer_config=transfer), ECConnectorRole.WORKER
    )
    model = MiniCPMODuplexEncoder.__new__(MiniCPMODuplexEncoder)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(query_num=64, hidden_size=7)
    param = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16, device=device))
    model.register_parameter("dummy", param)
    model.runtime = _EchoRuntime(device)
    model.pending = []
    model.pending_by_key = {}
    connector.pending_by_key = model.pending_by_key
    engine = _FakeEngine(model, connector, mc)
    sock_path = Path(directory) / "encoder.sock"
    with owner_sock, EncoderServer(sock_path, Path(directory), engine, ipc=True) as server:
        try:
            server.run(owner_sock)
        finally:
            sock_path.unlink(missing_ok=True)


def test_encoder_engine_ipc_connector_reuse_fallback_and_clean_exit(tmp_path):
    if torch.version.cuda is None or not torch.accelerator.is_available():
        pytest.skip("Requires a visible NVIDIA GPU")
    os.chmod(tmp_path, 0o700)
    ctx = get_context("spawn")
    owner, child_owner = socket.socketpair()
    child = ctx.Process(target=_run_encoder_server, args=(str(tmp_path), child_owner))
    device = torch.device("cuda", 0)
    mc = SimpleNamespace(model="mini", revision="rev", dtype=torch.bfloat16)
    outputs = []
    with ExitStack() as resources, torch.Stream(device=device):
        child.start()
        child_owner.close()
        try:
            owner.settimeout(60)
            sock_path, _gpu_uuid = receive_message(owner)
            ipc_resources = resources.enter_context(ExitStack())
            endpoints = [_Endpoint(sock_path, mc), _Endpoint(sock_path, mc)]
            for endpoint in endpoints:
                resources.callback(endpoint.close)
                endpoint.enable_ipc(ipc_resources, device)
                assert endpoint.channel is not None and endpoint.channel.slot is not None
            for value in range(16):
                first = torch.arange(35, dtype=torch.bfloat16).view(7, 5).T
                inputs = [
                    {"pixel_values": [[first, first[:0]]], "tgt_sizes": [torch.tensor([[1, 2], [0, 7]])]},
                    {"pixel_values": [[torch.full((5, 1), value + 1, dtype=first.dtype)]], "tgt_sizes": []},
                ]
                endpoint = endpoints[value % 2]
                if value == 4:
                    with pytest.raises(EncoderRequestError):
                        endpoint.call("vision", [dict(inputs[0], tgt_sizes=[]), inputs[1]])
                with capture_encoder_work(value % 2 == 0) as spans:
                    frames, missing = endpoint.call("vision", inputs)
                if value % 2 == 0:
                    assert spans and len(spans) == 1 and spans[0][0] < spans[0][1]
                else:
                    assert spans is None
                assert missing is None and frames[1].shape == (0, 7)
                outputs.append((frames[0], frames[0] + 1))

            # Exceed the 16 MiB IPC slot (>16 MiB tensor) and verify host EC fallback.
            (oversized,) = endpoints[0].call("audio", [("s1", 0, {"audio_features": torch.zeros(1, 80, 100)})])
            assert oversized.shape == (513, 16384)
            assert torch.equal(oversized.cpu(), torch.ones((513, 16384), dtype=torch.bfloat16))
            assert [p for p in tmp_path.iterdir() if p.is_dir()] == []

            for endpoint in endpoints:
                endpoint.close()
            owner.close()
            child.join(30)
            assert child.exitcode == 0
        finally:
            owner.close()
            if child.is_alive():
                child.kill()
                child.join()
    for value, (result, incremented) in enumerate(outputs):
        expected = torch.arange(35, dtype=torch.bfloat16).view(7, 5).T + value + 1
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
        torch.testing.assert_close(incremented.cpu(), expected + 1, atol=0, rtol=0)
