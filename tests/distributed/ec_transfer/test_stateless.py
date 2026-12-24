# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_omni.distributed.ec_transfer.server import EncoderProducerMixin, EncoderServer
from vllm_omni.distributed.ec_transfer.stateless import (
    ExternalEncoderSpec,
    StatelessEncoderClient,
    make_generic_encoder_producer,
    resolve_external_encoder_spec,
)
from vllm_omni.distributed.ec_transfer.transport import (
    DICT_IPC_SUFFIX,
    create_ec_connector,
    prepare_dict_ipc,
    stage_tensors,
    unpack_dict_ipc,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_prepare_and_unpack_dict_ipc_explicit_and_auto():
    pixels = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    grid = torch.tensor([[1, 2, 2], [1, 4, 2]], dtype=torch.int32)
    payload = ({"pixel_values": pixels, "image_grid_thw": grid}, 12)

    ipc = prepare_dict_ipc("image", payload, tensor_keys=("pixel_values",))
    assert ipc.operation == f"image{DICT_IPC_SUFFIX}"
    buf = torch.zeros(4096, dtype=torch.uint8)
    desc = stage_tensors(ipc.tensors, buf)
    assert desc is not None
    op, restored, extra = unpack_dict_ipc(ipc.operation, (*desc, *ipc.metadata), buf)
    assert op == "image"
    assert extra == (12,)
    torch.testing.assert_close(restored["pixel_values"], pixels)
    torch.testing.assert_close(restored["image_grid_thw"], grid)

    # Auto mode stages CPU tensors >= min_bytes matching the largest tensor's dtype.
    auto_ipc = prepare_dict_ipc("video", payload, min_bytes=64)
    assert len(auto_ipc.tensors) == 1
    auto_desc = stage_tensors(auto_ipc.tensors, buf)
    assert auto_desc is not None
    auto_op, auto_restored, auto_extra = unpack_dict_ipc(auto_ipc.operation, (*auto_desc, *auto_ipc.metadata), buf)
    assert auto_op == "video"
    assert auto_extra == (12,)
    torch.testing.assert_close(auto_restored["pixel_values"], pixels)
    torch.testing.assert_close(auto_restored["image_grid_thw"], grid)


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


def test_generic_stateless_producer_and_client_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    tmp_path.chmod(0o700)

    loaded_weight_names: list[str] = []
    seen_rows: list[int] = []

    class DummyMMModel(torch.nn.Module):
        def __init__(self, *, vllm_config, prefix="", encoder_only=False):
            super().__init__()
            self.encoder_only = encoder_only
            self.config = SimpleNamespace(hidden_size=4)
            self.param = torch.nn.Parameter(torch.ones(1))

        def embed_multimodal(self, **inputs):
            if "pixel_values" in inputs:
                assert inputs["image_grid_thw"].device.type == "cpu"
                n = int(inputs["image_grid_thw"].shape[0])
                return tuple(torch.full((2, 16), float(i + 1)) for i in range(n))
            assert inputs["audio_feature_lengths"].device.type == "cpu"
            n = int(inputs["audio_feature_lengths"].shape[0])
            return tuple(torch.full((3, 4), float(i + 10)) for i in range(n))

        def load_weights(self, weights):
            names = [name for name, _ in weights]
            loaded_weight_names.extend(names)
            return set(names)

    spec = ExternalEncoderSpec(
        weight_prefixes=("visual.", "audio_tower."),
        cpu_metadata_keys=("image_grid_thw", "audio_feature_lengths"),
        ipc_tensor_keys={"image": ("pixel_values",)},
        modality_kwargs={
            "image": ("pixel_values", "image_grid_thw"),
            "audio": ("input_audio_features", "audio_feature_lengths"),
        },
    )
    producer_cls = make_generic_encoder_producer(DummyMMModel, spec)
    mc = SimpleNamespace(model="dummy-mm", revision=None, dtype=torch.float32, trust_remote_code=False)
    vc = SimpleNamespace(
        model_config=mc,
        device_config=SimpleNamespace(device=torch.device("cpu")),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        additional_config={"duplex_encoder_prefetch": True},
    )
    encoder = producer_cls(vllm_config=vc)
    assert encoder.encoder_only is True
    encoder.load_weights([("visual.w", torch.ones(1)), ("language_model.w", torch.ones(1))])
    assert loaded_weight_names == ["visual.w"]

    producer_ec = create_ec_connector(str(tmp_path), "ec_producer")
    engine = Mock()
    engine.vllm_config.model_config = mc
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 4096
    engine.vllm_config.scheduler_config.max_num_seqs = 8
    engine.model_executor.driver_worker.worker.get_model.return_value = encoder

    requests = []

    def add_request(req):
        seen_rows.append(len(req.prompt_token_ids))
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

    sock_path = tmp_path / "generic.sock"
    with EncoderServer(sock_path, tmp_path, engine) as server:
        t = Thread(target=server.run, daemon=True)
        t.start()
        try:
            client = StatelessEncoderClient(vc, spec, device="cpu", encoder_endpoints=(str(sock_path),))
            try:
                img_out = client.encode_mm_inputs(
                    "image",
                    {"pixel_values": torch.zeros(8, 4), "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]])},
                    num_tokens=4,
                )
                assert len(img_out) == 2 and img_out[0].shape == (2, 16)
                torch.testing.assert_close(img_out[1], torch.full((2, 16), 2.0))

                aud_out = client.embed_multimodal(
                    input_audio_features=torch.zeros(128, 100),
                    audio_feature_lengths=torch.tensor([100]),
                )
                assert len(aud_out) == 1 and aud_out[0].shape == (3, 4)
                torch.testing.assert_close(aud_out[0], torch.full((3, 4), 10.0))
                assert seen_rows == [4, 1]
            finally:
                client.close()
        finally:
            server.inbox.put(None)
            t.join(timeout=5)


def test_qwen3_omni_external_encoder_spec_resolution():
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

    spec = resolve_external_encoder_spec(Qwen3OmniMoeForConditionalGeneration, "thinker")
    assert spec.model_arch == "Qwen3OmniMoeThinkerForConditionalGeneration"
    assert spec.model_stage == "thinker"
    assert spec.module == "vllm_omni.distributed.ec_transfer.server"
    assert spec.ipc_buffer_bytes == 64 * 1024 * 1024
    assert "image_grid_thw" in spec.cpu_metadata_keys
    assert "audio_feature_lengths" in spec.cpu_metadata_keys
    assert Qwen3OmniMoeForConditionalGeneration.get_external_encoder_spec("talker") is None
