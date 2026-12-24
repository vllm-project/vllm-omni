# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_omni.distributed.ec_transfer.server import EncoderProducerMixin, EncoderServer
from vllm_omni.distributed.ec_transfer.transport import create_ec_connector, stage_tensors
from vllm_omni.model_executor.models.qwen3_omni.encoder_client import Qwen3OmniEncoderClient
from vllm_omni.model_executor.models.qwen3_omni.encoder_engine import Qwen3OmniDuplexEncoder
from vllm_omni.model_executor.models.qwen3_omni.encoder_inputs import (
    estimate_qwen3_encoder_rows,
    prepare_image_ipc,
    unpack_ipc_payload,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_encoder_producer_mixin_mrope_positions():
    class Base:
        def get_mrope_input_positions(self, input_tokens, mm_features=None, **kwargs):
            return torch.full((3, len(input_tokens)), 7, dtype=torch.long), 42

    class Model(EncoderProducerMixin, Base):
        pass

    model = Model()
    duplex_feature = SimpleNamespace(data={"duplex_slot": SimpleNamespace(data=torch.tensor([0]))})
    positions, delta = model.get_mrope_input_positions([1, 2, 3, 4], mm_features=[duplex_feature])
    assert delta == 0
    assert positions.shape == (3, 4)
    torch.testing.assert_close(positions[0], torch.arange(4, dtype=torch.long))
    torch.testing.assert_close(positions[2], torch.arange(4, dtype=torch.long))

    normal_feature = SimpleNamespace(data={"image_grid_thw": SimpleNamespace(data=torch.tensor([[1, 2, 2]]))})
    fallback_pos, fallback_delta = model.get_mrope_input_positions([1, 2, 3], mm_features=[normal_feature])
    assert fallback_delta == 42
    torch.testing.assert_close(fallback_pos, torch.full((3, 3), 7, dtype=torch.long))


def test_qwen3_ipc_image_roundtrip_and_row_estimates():
    pixels = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    grid = torch.tensor([[1, 2, 2], [1, 4, 2]], dtype=torch.int32)
    payload = {"pixel_values": pixels, "image_grid_thw": grid}
    ipc = prepare_image_ipc(payload)
    assert ipc.operation == "image_ipc"
    buf = torch.zeros(4096, dtype=torch.uint8)
    desc = stage_tensors(ipc.tensors, buf)
    assert desc is not None
    op, restored = unpack_ipc_payload(ipc.operation, (*desc, *ipc.metadata), buf)
    assert op == "image"
    torch.testing.assert_close(restored["pixel_values"], pixels)
    torch.testing.assert_close(restored["image_grid_thw"], grid)
    assert estimate_qwen3_encoder_rows("image", restored, spatial_merge_size=2) == 1 + 2
    assert (
        estimate_qwen3_encoder_rows("audio", {"audio_feature_lengths": torch.tensor([100, 200])}, spatial_merge_size=2)
        > 0
    )


def test_qwen3_duplex_encoder_server_and_client_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    tmp_path.chmod(0o700)

    encoder = Qwen3OmniDuplexEncoder.__new__(Qwen3OmniDuplexEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        text_config=SimpleNamespace(hidden_size=4),
    )
    encoder.deepstack_num_level = 3
    encoder.visual_dim = 4
    encoder._encoder_device = torch.device("cpu")
    encoder._init_encoder_producer()
    encoder.parameters = lambda: iter([torch.ones(1)])

    def fake_embed(_self, **inputs):
        if "pixel_values" in inputs:
            n = int(inputs["image_grid_thw"].shape[0])
            return tuple(torch.full((2, 16), float(i + 1)) for i in range(n))
        n = int(inputs["audio_feature_lengths"].shape[0])
        return tuple(torch.full((3, 4), float(i + 10)) for i in range(n))

    monkeypatch.setattr(
        "vllm_omni.model_executor.models.qwen3_omni.encoder_engine.Qwen3OmniMoeThinkerForConditionalGeneration.embed_multimodal",
        fake_embed,
    )

    mc = SimpleNamespace(model="qwen3-omni", revision=None, dtype=torch.float32, trust_remote_code=False)
    producer_ec = create_ec_connector(str(tmp_path), "ec_producer")
    engine = Mock()
    engine.vllm_config.model_config = mc
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 4096
    engine.vllm_config.scheduler_config.max_num_seqs = 8
    engine.model_executor.driver_worker.worker.get_model.return_value = encoder

    requests = []

    def add_request(req):
        requests.append(req)

    def step():
        batch = list(requests)
        requests.clear()
        slots = torch.tensor([int(r.mm_features[0].data["duplex_slot"].data.item()) for r in batch])
        packed_list = encoder.embed_multimodal(duplex_slot=slots)
        items = []
        for req, packed in zip(batch, packed_list, strict=True):
            producer_ec.save_caches({req.request_id: packed}, req.request_id)
            items.append(
                SimpleNamespace(request_id=req.request_id, finished=True, ec_transfer_params={req.request_id: {}})
            )
        return {0: SimpleNamespace(outputs=items)}, True

    engine.add_request.side_effect = add_request
    engine.step.side_effect = step
    engine.post_step.side_effect = lambda _: None

    sock_path = tmp_path / "qwen3.sock"
    with EncoderServer(sock_path, tmp_path, engine) as server:
        t = Thread(target=server.run, daemon=True)
        t.start()
        try:
            vc = SimpleNamespace(
                model_config=mc,
                parallel_config=SimpleNamespace(tensor_parallel_size=1),
                additional_config={"duplex_encoder_prefetch": True},
            )
            client = Qwen3OmniEncoderClient(
                vc,
                encoder_config=None,
                encoder_endpoints=(str(sock_path),),
                device="cpu",
            )
            try:
                img_out = client.encode_mm_inputs(
                    "image",
                    {"pixel_values": torch.zeros(8, 4), "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]])},
                )
                assert len(img_out) == 2 and img_out[0].shape == (2, 16)
                torch.testing.assert_close(img_out[1], torch.full((2, 16), 2.0))

                aud_out = client.encode_mm_inputs(
                    "audio",
                    {"input_audio_features": torch.zeros(128, 100), "audio_feature_lengths": torch.tensor([100])},
                )
                assert len(aud_out) == 1 and aud_out[0].shape == (3, 4)
                torch.testing.assert_close(aud_out[0], torch.full((3, 4), 10.0))
            finally:
                client.close()
        finally:
            server.inbox.put(None)
            t.join(timeout=5)
