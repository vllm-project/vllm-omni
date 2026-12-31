# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import weakref
from contextlib import contextmanager
from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.config import ECTransferConfig, SchedulerConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.v1.worker.utils import sanity_check_mm_encoder_outputs

from vllm_omni.distributed.ec_transfer import stateless as ec_stateless
from vllm_omni.distributed.ec_transfer.server import EncoderIPCConnector, EncoderServer, EncoderWork
from vllm_omni.distributed.ec_transfer.stateless import (
    _DICT_IPC_SUFFIX,
    ExternalEncoderSpec,
    StatelessEncoderClient,
    make_generic_encoder_producer,
    prepare_dict_ipc,
    resolve_external_encoder_spec,
    unpack_dict_ipc,
)
from vllm_omni.distributed.ec_transfer.transport import IpcSlot, stage_tensors

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


@contextmanager
def _start_generic_server(tmp_path, monkeypatch, encoder, mc, *, use_ipc: bool = False, seen_rows=None):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    tmp_path.chmod(0o700)
    transfer = ECTransferConfig(
        ec_connector="ECExampleConnector",
        ec_role="ec_producer",
        ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
    )
    connector = EncoderIPCConnector(
        SimpleNamespace(model_config=None, ec_transfer_config=transfer), ECConnectorRole.WORKER
    )
    connector.pending_by_key = encoder.pending_by_key
    engine = Mock()
    engine.vllm_config.model_config = mc
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 4096
    engine.vllm_config.scheduler_config.max_num_seqs = 8
    engine.model_executor.driver_worker.worker.get_model.return_value = encoder

    requests = []
    encoder_outputs = {}

    def add_request(req):
        if seen_rows is not None:
            seen_rows.append(len(req.prompt_token_ids))
        requests.append(req)

    def step():
        batch = list(requests)
        requests.clear()
        slots = torch.tensor([int(r.mm_features[0].data["duplex_slot"].data.item()) for r in batch])
        packed_list = encoder.embed_multimodal(duplex_slot=slots)
        sanity_check_mm_encoder_outputs(packed_list, expected_num_items=len(batch))
        items = []
        for req, packed in zip(batch, packed_list, strict=True):
            encoder_outputs[req.request_id] = packed
            connector.save_caches(encoder_outputs, req.request_id)
            items.append(
                SimpleNamespace(request_id=req.request_id, finished=True, ec_transfer_params={req.request_id: {}})
            )
        return {0: SimpleNamespace(outputs=items)}, True

    engine.add_request.side_effect = add_request
    engine.step.side_effect = step
    engine.post_step.side_effect = lambda _: None
    sock_path = tmp_path / "generic.sock"
    with EncoderServer(sock_path, tmp_path, engine, ipc=use_ipc) as server:
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        try:
            yield sock_path
            assert not encoder_outputs
        finally:
            server.inbox.put(None)
            thread.join(timeout=5)


def test_generic_stateless_producer_and_client_roundtrip(tmp_path, monkeypatch):
    loaded_weight_names: list[str] = []
    seen_rows: list[int] = []

    class DummyMMModel(torch.nn.Module):
        def __init__(self, *, vllm_config, prefix="", encoder_only=False):
            super().__init__()
            self.encoder_only = encoder_only
            self.config = SimpleNamespace(hidden_size=4)
            self.param = torch.nn.Parameter(torch.ones(1))

        def embed_multimodal(self, **inputs):
            if "empty_none" in inputs:
                return None
            if "bare_2d" in inputs:
                return inputs["bare_2d"] + 1.0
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
        ipc_tensor_keys=("pixel_values",),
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

    video_only_cls = make_generic_encoder_producer(
        DummyMMModel, ExternalEncoderSpec(limit_mm_per_prompt={"image": 0, "video": 1})
    )
    video_only_encoder = video_only_cls(vllm_config=vc)
    video_req = video_only_encoder.prepare_request(EncoderWork("multimodal", ({}, 3)), 0, 64)
    assert video_req.mm_features[0].modality == "video"

    with _start_generic_server(tmp_path, monkeypatch, encoder, mc, seen_rows=seen_rows) as sock_path:
        vc.additional_config["duplex_encoder_endpoints"] = [str(sock_path)]
        client = StatelessEncoderClient(vc, spec, device="cpu")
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
            assert client.embed_multimodal(empty_none=torch.zeros(1)) == ()
            bare = client.embed_multimodal(bare_2d=torch.ones(2, 4))
            assert len(bare) == 1 and bare[0].shape == (2, 4)
            torch.testing.assert_close(bare[0], torch.full((2, 4), 2.0))
            assert seen_rows == [4, 1, 1, 1]
        finally:
            client.close()

        vc_bad_prefetch = SimpleNamespace(
            model_config=mc,
            device_config=SimpleNamespace(device=torch.device("cpu")),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            additional_config={
                "duplex_encoder_endpoints": [str(sock_path)],
                "duplex_encoder_prefetch": "false",
            },
        )
        with pytest.raises(ValueError, match="duplex_encoder_prefetch must be a boolean"):
            StatelessEncoderClient(vc_bad_prefetch, spec, device="cpu")


def test_prepare_and_unpack_dict_ipc_explicit_and_auto():
    pixels = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    grid = torch.tensor([[1, 2, 2], [1, 4, 2]], dtype=torch.int32)
    payload = ({"pixel_values": pixels, "image_grid_thw": grid}, 12)

    ipc = prepare_dict_ipc("image", payload, tensor_keys=("pixel_values",))
    assert ipc is not None and ipc.operation == f"image{_DICT_IPC_SUFFIX}"
    buf = torch.zeros(4096, dtype=torch.uint8)
    desc = stage_tensors(ipc.tensors, buf)
    assert desc is not None
    op, restored, extra = unpack_dict_ipc(ipc.operation, (*desc, *ipc.metadata), buf)
    assert op == "image" and extra == (12,)
    assert list(restored.keys()) == ["pixel_values", "image_grid_thw"]
    torch.testing.assert_close(restored["pixel_values"], pixels)
    torch.testing.assert_close(restored["image_grid_thw"], grid)

    reversed_payload = ({"image_grid_thw": grid, "pixel_values": pixels}, 12)
    rev_ipc = prepare_dict_ipc("image", reversed_payload, tensor_keys=("pixel_values",))
    assert rev_ipc is not None
    rev_desc = stage_tensors(rev_ipc.tensors, buf)
    assert rev_desc is not None
    _, rev_restored, _ = unpack_dict_ipc(rev_ipc.operation, (*rev_desc, *rev_ipc.metadata), buf)
    assert list(rev_restored.keys()) == ["image_grid_thw", "pixel_values"]

    auto_ipc = prepare_dict_ipc("video", payload, min_bytes=64)
    assert auto_ipc is not None and len(auto_ipc.tensors) == 1
    auto_desc = stage_tensors(auto_ipc.tensors, buf)
    assert auto_desc is not None
    auto_op, auto_restored, auto_extra = unpack_dict_ipc(auto_ipc.operation, (*auto_desc, *auto_ipc.metadata), buf)
    assert auto_op == "video" and auto_extra == (12,)
    torch.testing.assert_close(auto_restored["pixel_values"], pixels)
    torch.testing.assert_close(auto_restored["image_grid_thw"], grid)


def test_stateless_encoder_client_gc_finalizer_runs_cleanup_once(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    events: list[str] = []

    class FakeEncoderClient:
        def __init__(self, *args, **kwargs):
            self.early = [Mock()]
            self._teardowns = []

        def register_teardown(self, cb):
            self._teardowns.append(cb)

        def close(self):
            events.append("interrupt")
            for cb in reversed(self._teardowns):
                cb()
            events.append("close")

        def call_stateless(self, *args, **kwargs):
            return ()

    monkeypatch.setattr(ec_stateless, "EncoderClient", FakeEncoderClient)
    vc = SimpleNamespace(
        model_config=SimpleNamespace(model="dummy", revision=None, dtype=torch.float32),
        scheduler_config=SchedulerConfig(max_model_len=8192, is_encoder_decoder=False, encoder_cache_size=4096),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        additional_config={"duplex_encoder_prefetch": True, "duplex_encoder_endpoints": ["/run/e.sock"]},
    )
    owner = StatelessEncoderClient(vc, ExternalEncoderSpec(), device="cpu")
    assert owner.prefetcher is not None
    assert owner.prefetcher._max_retained_tokens == 4096
    shutdown_spy = Mock(wraps=owner.prefetcher._executor.shutdown)
    owner.prefetcher._executor.shutdown = shutdown_spy  # type: ignore[method-assign]
    ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert ref() is None
    assert events == ["interrupt", "close"]
    shutdown_spy.assert_called_once_with(wait=True)


def test_resolve_external_encoder_spec_resolution():
    custom_spec = ExternalEncoderSpec(
        model_arch="DummyThinker",
        model_stage="thinker",
        ipc_buffer_bytes=64 * 1024 * 1024,
        default_prefetch_batch_tokens=3584,
        ipc_tensor_keys=("pixel_values", "pixel_values_videos"),
        cpu_metadata_keys=("image_grid_thw", "audio_feature_lengths"),
    )

    class DirectSpecModel:
        external_encoder_spec = custom_spec

    class StageHookModel:
        @classmethod
        def get_external_encoder_spec(cls, model_stage: str | None = None):
            return custom_spec if model_stage in (None, "thinker") else None

    class WrapperModel:
        def __init__(self, inner):
            self.model = inner

    assert resolve_external_encoder_spec(DirectSpecModel, "thinker") is custom_spec
    assert resolve_external_encoder_spec(StageHookModel, "thinker") is custom_spec
    assert StageHookModel.get_external_encoder_spec("talker") is None
    assert resolve_external_encoder_spec(StageHookModel, "talker") == ExternalEncoderSpec(model_stage="talker")
    assert resolve_external_encoder_spec(WrapperModel(DirectSpecModel()), "thinker") is custom_spec
    assert resolve_external_encoder_spec(object(), "llm") == ExternalEncoderSpec(model_stage="llm")


@pytest.mark.parametrize("order", ["vision_first", "audio_first"])
@pytest.mark.parametrize("use_ipc", [False, True])
def test_stateless_mixed_and_batched_outputs_preserve_shapes_and_order(tmp_path, monkeypatch, order, use_ipc):
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda _device: MagicMock())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)

    seen_key_orders: list[list[str]] = []

    class MixedWidthMMModel(torch.nn.Module):
        def __init__(self, *, vllm_config, prefix="", encoder_only=False):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4)
            self.param = torch.nn.Parameter(torch.ones(1))

        def embed_multimodal(self, **inputs):
            seen_key_orders.append(list(inputs.keys()))
            if "input_audio_features" not in inputs:
                return inputs["pixel_values"].transpose(1, 2)
            outputs: list[torch.Tensor] = []
            seen_modalities: set[str] = set()
            for key in inputs:
                if key == "pixel_values" and "image" not in seen_modalities:
                    seen_modalities.add("image")
                    assert inputs["image_grid_thw"].device.type == "cpu"
                    outputs.append(torch.full((2, 16), 3.0, dtype=torch.bfloat16))
                elif key == "input_audio_features" and "audio" not in seen_modalities:
                    seen_modalities.add("audio")
                    assert inputs["audio_feature_lengths"].device.type == "cpu"
                    outputs.append(torch.full((3, 4), 7.0, dtype=torch.bfloat16))
            return tuple(outputs)

    spec = ExternalEncoderSpec(
        cpu_metadata_keys=("image_grid_thw", "audio_feature_lengths"),
        ipc_tensor_keys=("pixel_values", "pixel_values_videos"),
    )
    producer_cls = make_generic_encoder_producer(MixedWidthMMModel, spec)
    mc = SimpleNamespace(model="mixed-mm", revision=None, dtype=torch.bfloat16, trust_remote_code=False)
    vc = SimpleNamespace(
        model_config=mc,
        device_config=SimpleNamespace(device=torch.device("cpu")),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        additional_config={"duplex_encoder_prefetch": False},
    )
    encoder = producer_cls(vllm_config=vc)

    shared_ipc_buf = torch.zeros(4096, dtype=torch.uint8)
    if use_ipc:
        monkeypatch.setattr(
            IpcSlot,
            "accept",
            classmethod(lambda cls, resources, device, payload: (cls(shared_ipc_buf, Mock(), Mock()), b"srv")),
        )

    with _start_generic_server(tmp_path, monkeypatch, encoder, mc, use_ipc=use_ipc) as sock_path:
        vc.additional_config["duplex_encoder_endpoints"] = [str(sock_path)]
        client = StatelessEncoderClient(vc, spec, device="cpu")
        try:
            if use_ipc:
                channel = client._client.main[0].channel
                assert channel is not None
                assert channel.exchange(("open_ipc", (b"mem", b"cli", 4096))) == b"srv"
                channel.slot = IpcSlot(shared_ipc_buf, Mock(), Mock(), MagicMock())
            vision_kwargs = {
                "pixel_values": torch.arange(32, dtype=torch.float32).reshape(8, 4),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }
            audio_kwargs = {
                "input_audio_features": torch.zeros(128, 10),
                "audio_feature_lengths": torch.tensor([10]),
            }
            kwargs = {**vision_kwargs, **audio_kwargs} if order == "vision_first" else {**audio_kwargs, **vision_kwargs}
            out = client.embed_multimodal(**kwargs)
            assert seen_key_orders == [list(kwargs.keys())]
            if use_ipc:
                assert (shared_ipc_buf != 0).any()
                assert not any(p.is_dir() for p in tmp_path.iterdir())
            expected = [torch.full((2, 16), 3.0, dtype=torch.bfloat16), torch.full((3, 4), 7.0, dtype=torch.bfloat16)]
            if order == "audio_first":
                expected.reverse()
            assert [tensor.shape for tensor in out] == [tensor.shape for tensor in expected]
            for actual, ref in zip(out, expected, strict=True):
                torch.testing.assert_close(actual, ref)

            if order == "vision_first":
                for batch_size in (1, 2):
                    pixels = torch.arange(batch_size * 12, dtype=torch.float32).reshape(batch_size, 3, 4)
                    batched = client.embed_multimodal(pixel_values=pixels)
                    sanity_check_mm_encoder_outputs(batched, expected_num_items=batch_size)
                    torch.testing.assert_close(torch.stack(batched), pixels.transpose(1, 2))
        finally:
            client.close()
