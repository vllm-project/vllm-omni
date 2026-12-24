# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import weakref
from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_omni.distributed.ec_transfer import stateless as ec_stateless
from vllm_omni.distributed.ec_transfer.server import EncoderServer
from vllm_omni.distributed.ec_transfer.stateless import (
    ExternalEncoderSpec,
    StatelessEncoderClient,
    make_generic_encoder_producer,
    resolve_external_encoder_spec,
)
from vllm_omni.distributed.ec_transfer.transport import create_ec_connector

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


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


def test_stateless_encoder_client_gc_finalizer_runs_cleanup_once(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    events: list[str] = []

    class FakeEncoderClient:
        def __init__(self, *args, **kwargs):
            self.early = [Mock()]

        def interrupt(self):
            events.append("interrupt")

        def close(self):
            events.append("close")

        def call_stateless(self, *args, **kwargs):
            return ()

    monkeypatch.setattr(ec_stateless, "EncoderClient", FakeEncoderClient)
    vc = SimpleNamespace(
        model_config=SimpleNamespace(model="dummy", revision=None, dtype=torch.float32),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        additional_config={"duplex_encoder_prefetch": True},
    )
    owner = StatelessEncoderClient(vc, ExternalEncoderSpec(), device="cpu", encoder_endpoints=("/run/e.sock",))
    assert owner.prefetcher is not None
    shutdown_spy = Mock(wraps=owner.prefetcher._executor.shutdown)
    owner.prefetcher._executor.shutdown = shutdown_spy  # type: ignore[method-assign]
    ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert ref() is None
    assert events == ["interrupt", "close"]
    shutdown_spy.assert_called_once_with(wait=True)


def test_qwen3_omni_external_encoder_spec_resolution_and_validation():
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    spec = resolve_external_encoder_spec(Qwen3OmniMoeForConditionalGeneration, "thinker")
    assert spec.model_arch == "Qwen3OmniMoeThinkerForConditionalGeneration"
    assert spec.model_stage == "thinker"
    assert spec.module == "vllm_omni.distributed.ec_transfer.server"
    assert spec.ipc_buffer_bytes == 64 * 1024 * 1024
    assert spec.default_prefetch_batch_tokens == 3584
    assert "image_grid_thw" in spec.cpu_metadata_keys
    assert "audio_feature_lengths" in spec.cpu_metadata_keys
    assert Qwen3OmniMoeForConditionalGeneration.get_external_encoder_spec("talker") is None

    for bad in (0, -1, True, "3584"):
        with pytest.raises(ValueError, match="duplex_encoder_prefetch_batch_tokens"):
            ec_stateless._parse_prefetch_batch_tokens({"duplex_encoder_prefetch_batch_tokens": bad}, 2048)

    thinker = Qwen3OmniMoeThinkerForConditionalGeneration.__new__(Qwen3OmniMoeThinkerForConditionalGeneration)
    thinker.uses_encoder_engine = True
    with pytest.raises(RuntimeError, match="separate encoder"):
        thinker.validate_weight_reload()
