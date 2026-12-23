# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and hardware tests for bucketed NPUGraph capture on MiniMax-H3 Qwen3-VL text encoder."""

from __future__ import annotations

import contextlib
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.encoder import (
    MINIMAX_H3_QWEN3VL_HIDDEN_DIM,
    MiniMaxH3Qwen3VLEncoder,
)
from vllm_omni.diffusion.models.minimax_h3.npu import te_graph as te_graph_mod
from vllm_omni.diffusion.models.minimax_h3.npu.te_graph import (
    DEFAULT_TE_GRAPH_BUCKETS,
    BucketedNPUTextEncoderGraph,
    is_npu_graph_supported,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from vllm_omni.platforms.npu.models import minimax_h3_image as image_adapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _has_real_npu_graph() -> bool:
    npu = getattr(torch, "npu", None)
    return npu is not None and is_npu_graph_supported() and bool(getattr(npu, "is_available", lambda: False)())


class _FakeRotary(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inv_freq_calls = 0

    def _get_inv_freq(self, device: torch.device) -> torch.Tensor:
        self.inv_freq_calls += 1
        return torch.ones(4, dtype=torch.float32, device=device)


class _CausalDummyTextModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 128,
        hidden_dim: int = MINIMAX_H3_QWEN3VL_HIDDEN_DIM,
        collective_hook: Any = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim, dtype=torch.bfloat16)
        self.rotary_emb = _FakeRotary()
        self.block_offloader = None
        self.forward_calls: list[tuple[int, bool]] = []
        self._collective_hook = collective_hook

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
        *,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        rotary_inv_freq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del visual_pos_masks, deepstack_visual_embeds
        if self._collective_hook is not None:
            self._collective_hook()
        seq_len = int(inputs_embeds.shape[1])
        self.forward_calls.append((seq_len, rotary_inv_freq is not None))
        pos_scale = (positions[0].to(inputs_embeds.dtype).unsqueeze(-1) + 1.0) * 0.01
        return torch.cumsum(inputs_embeds * 0.25, dim=1) + pos_scale


class _DummyEncoder(MiniMaxH3Qwen3VLEncoder):
    def __init__(
        self,
        device: torch.device = torch.device("cpu"),
        *,
        tp_size: int = 1,
        collective_hook: Any = None,
    ) -> None:
        nn.Module.__init__(self)
        self.device_target = device
        self.encoder_group = None
        self.quant_config = None
        self.image_token_id = 151655
        self.video_token_id = 151656
        self._tp_size = tp_size
        self._npu_text_graph = None
        self.text_model = _CausalDummyTextModel(collective_hook=collective_hook).to(device)
        self.vision = types.SimpleNamespace(config=types.SimpleNamespace(spatial_merge_size=2))


class _FakeNPUGraph:
    def __init__(self) -> None:
        self.replay_count = 0
        self._replay_fn: Any = None

    def replay(self) -> None:
        self.replay_count += 1
        if self._replay_fn is not None:
            self._replay_fn()


class _FakeStream:
    def __init__(self, device: Any = None) -> None:
        self.device = device

    def wait_stream(self, other: Any) -> None:
        del other


class _FakeNPUModule:
    def __init__(self) -> None:
        self.pool_handle_calls = 0
        self.pool_token = object()
        self.captured_pools: list[Any] = []
        self.captured_graphs: list[_FakeNPUGraph] = []
        self.sync_calls = 0
        self.capturing = False
        self.config = types.SimpleNamespace(allow_internal_format=True)

    def graph_pool_handle(self) -> object:
        self.pool_handle_calls += 1
        return self.pool_token

    def NPUGraph(self) -> _FakeNPUGraph:
        graph = _FakeNPUGraph()
        self.captured_graphs.append(graph)
        return graph

    @contextlib.contextmanager
    def graph(self, graph: _FakeNPUGraph, pool: Any = None):
        self.captured_pools.append(pool)
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False

    def Stream(self, device: Any = None) -> _FakeStream:
        return _FakeStream(device=device)

    def current_stream(self, device: Any = None) -> _FakeStream:
        return _FakeStream(device=device)

    @contextlib.contextmanager
    def stream(self, stream: Any):
        del stream
        yield

    def synchronize(self, device: Any = None) -> None:
        del device
        self.sync_calls += 1

    def is_current_stream_capturing(self) -> bool:
        return self.capturing

    def set_compile_mode(self, *, jit_compile: bool) -> None:
        del jit_compile


def _attach_live_replay(runner: BucketedNPUTextEncoderGraph) -> None:
    original_capture = runner._capture_bucket

    def capture_with_live_replay(bucket: int):
        entry = original_capture(bucket)

        def replay_in_place() -> None:
            fresh = runner._run_body(entry.static_ids, entry.static_positions, runner._inv_freq)
            entry.static_output.copy_(fresh)

        entry.graph._replay_fn = replay_in_place
        return entry

    runner._capture_bucket = capture_with_live_replay  # type: ignore[method-assign]


def _make_barrier_min_sync(world_size: int):
    barrier = threading.Barrier(world_size, timeout=5.0)
    slots: dict[int, torch.Tensor] = {}
    reduced_box: list[torch.Tensor] = []

    def sync_for_rank(rank: int):
        def _sync(flags: torch.Tensor) -> torch.Tensor:
            slots[rank] = flags.clone()
            idx = barrier.wait()
            if idx == 0:
                reduced_box.clear()
                reduced_box.append(torch.stack([slots[r] for r in range(world_size)], dim=0).amin(dim=0))
            barrier.wait()
            return reduced_box[0]

        return _sync

    return sync_for_rank


@pytest.fixture
def mock_npu_env(monkeypatch: pytest.MonkeyPatch) -> _FakeNPUModule:
    fake_npu = _FakeNPUModule()
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(te_graph_mod, "_is_npu_device", lambda device: True)
    monkeypatch.delenv("TASK_QUEUE_ENABLE", raising=False)
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    return fake_npu


def test_bucket_selection_and_validation() -> None:
    encoder = _DummyEncoder()
    runner = BucketedNPUTextEncoderGraph(encoder)
    assert runner.buckets == DEFAULT_TE_GRAPH_BUCKETS
    assert runner.max_bucket == 512

    assert runner.select_bucket(0) is None
    assert runner.select_bucket(-4) is None
    assert runner.select_bucket(1) == 32
    assert runner.select_bucket(32) == 32
    assert runner.select_bucket(33) == 64
    assert runner.select_bucket(128) == 128
    assert runner.select_bucket(200) == 256
    assert runner.select_bucket(512) == 512
    assert runner.select_bucket(513) is None

    with pytest.raises(ValueError, match="non-empty"):
        BucketedNPUTextEncoderGraph(encoder, buckets=())
    with pytest.raises(ValueError, match="positive integer"):
        BucketedNPUTextEncoderGraph(encoder, buckets=(32, 0))
    with pytest.raises(ValueError, match="positive integer"):
        BucketedNPUTextEncoderGraph(encoder, buckets=(True,))


def test_shared_pool_handle_and_descending_warmup(mock_npu_env: _FakeNPUModule) -> None:
    encoder = _DummyEncoder()
    runner = BucketedNPUTextEncoderGraph(encoder, buckets=(32, 64, 128), warmup_iters=2)

    captured = runner.warmup()

    assert captured == (128, 64, 32)
    assert runner.captured_buckets == (32, 64, 128)
    assert mock_npu_env.pool_handle_calls == 1
    assert mock_npu_env.captured_pools == [mock_npu_env.pool_token] * 3
    assert runner.graph_pool is mock_npu_env.pool_token
    assert encoder.text_model.rotary_emb.inv_freq_calls == 1
    assert encoder.text_model.forward_calls == [
        (128, True),
        (128, True),
        (128, True),
        (64, True),
        (64, True),
        (64, True),
        (32, True),
        (32, True),
        (32, True),
    ]


def test_replay_copies_inputs_slices_prefix_and_clones_output(mock_npu_env: _FakeNPUModule) -> None:
    encoder = _DummyEncoder()
    runner = BucketedNPUTextEncoderGraph(encoder, buckets=(16, 32), warmup_iters=1)
    _attach_live_replay(runner)

    ids_a = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    ids_b = torch.tensor([10, 11, 12], dtype=torch.long)

    with torch.inference_mode():
        eager_a = runner._run_body(
            ids_a[None],
            te_graph_mod._text_only_positions(len(ids_a), encoder.device_target),
            encoder.text_model.rotary_emb._get_inv_freq(encoder.device_target),
        )
        eager_b = runner._run_body(
            ids_b[None],
            te_graph_mod._text_only_positions(len(ids_b), encoder.device_target),
            encoder.text_model.rotary_emb._get_inv_freq(encoder.device_target),
        )
        out_a = runner.encode(ids_a)
        out_b = runner.encode(ids_b)

    assert out_a is not None and out_b is not None
    assert tuple(out_a.shape) == (5, MINIMAX_H3_QWEN3VL_HIDDEN_DIM)
    assert tuple(out_b.shape) == (3, MINIMAX_H3_QWEN3VL_HIDDEN_DIM)
    torch.testing.assert_close(out_a, eager_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_b, eager_b, atol=0.0, rtol=0.0)
    entry_16 = runner._graphs[16]
    assert torch.equal(entry_16.static_ids[0, :3], ids_b)
    assert torch.all(entry_16.static_ids[0, 3:] == 0)
    assert runner.captured_buckets == (16,)
    assert mock_npu_env.pool_handle_calls == 1


def test_fallbacks_for_oversized_multimodal_grad_and_non_npu(
    mock_npu_env: _FakeNPUModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    del mock_npu_env
    encoder = _DummyEncoder()
    runner = BucketedNPUTextEncoderGraph(encoder, buckets=(32, 64))

    short_ids = torch.arange(10, dtype=torch.long)
    long_ids = torch.arange(65, dtype=torch.long)

    with torch.inference_mode():
        assert runner.encode(long_ids) is None
        assert (
            runner.encode(short_ids, pixel_values=torch.zeros(1, 3), image_grid_thw=torch.tensor([[1, 2, 2]])) is None
        )
        assert (
            runner.encode(short_ids, pixel_values_videos=torch.zeros(1, 3), video_grid_thw=torch.tensor([[1, 2, 2]]))
            is None
        )
        encoder._omni_layerwise_enabled = True
        assert runner.encode(short_ids) is None
        encoder._omni_layerwise_enabled = False
        encoder.text_model.block_offloader = object()
        assert runner.encode(short_ids) is None
        encoder.text_model.block_offloader = None

    with torch.enable_grad():
        assert runner.encode(short_ids) is None

    monkeypatch.setattr(te_graph_mod, "_is_npu_device", lambda device: device.type == "npu")
    with torch.inference_mode():
        assert runner.encode(short_ids) is None


@pytest.mark.parametrize("env_key,env_val", [("TASK_QUEUE_ENABLE", "2"), ("ASCEND_LAUNCH_BLOCKING", "1")])
def test_incompatible_env_falls_back_to_eager(
    mock_npu_env: _FakeNPUModule, monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    del mock_npu_env
    monkeypatch.setenv(env_key, env_val)
    encoder = _DummyEncoder()
    runner = BucketedNPUTextEncoderGraph(encoder, buckets=(32,))
    with torch.inference_mode():
        assert runner.encode(torch.arange(8, dtype=torch.long)) is None
        assert runner.captured_buckets == ()


def test_weight_relocation_and_offload_reset_captured_graphs(mock_npu_env: _FakeNPUModule) -> None:
    encoder = _DummyEncoder()
    runner = encoder.enable_npu_text_graph(buckets=(16,), warmup_iters=1)

    with torch.inference_mode():
        assert runner.encode(torch.arange(8, dtype=torch.long)) is not None
    assert runner.captured_buckets == (16,)
    assert mock_npu_env.pool_handle_calls == 1

    encoder.text_model.embed_tokens.weight = nn.Parameter(encoder.text_model.embed_tokens.weight.detach().clone())
    with torch.inference_mode():
        assert runner.encode(torch.arange(8, dtype=torch.long)) is not None
    assert mock_npu_env.pool_handle_calls == 2

    encoder.disable_npu_text_graph()
    assert encoder._npu_text_graph is None


def test_encoder_encode_dispatches_to_graph_and_falls_back_on_oversized(mock_npu_env: _FakeNPUModule) -> None:
    del mock_npu_env
    encoder = _DummyEncoder()
    runner = encoder.enable_npu_text_graph(buckets=(16,), warmup_iters=1)

    with torch.inference_mode():
        short_out = encoder._encode(torch.arange(6, dtype=torch.long))
        assert tuple(short_out.shape) == (6, MINIMAX_H3_QWEN3VL_HIDDEN_DIM)
        assert runner.captured_buckets == (16,)

        long_out = encoder._encode(torch.arange(20, dtype=torch.long))
        assert tuple(long_out.shape) == (20, MINIMAX_H3_QWEN3VL_HIDDEN_DIM)
        assert runner.captured_buckets == (16,)


def test_tp2_unequal_local_cache_coordinates_recapture(mock_npu_env: _FakeNPUModule) -> None:
    del mock_npu_env
    collective_barrier = threading.Barrier(2, timeout=5.0)
    sync_for_rank = _make_barrier_min_sync(2)

    enc0 = _DummyEncoder(tp_size=2, collective_hook=collective_barrier.wait)
    enc1 = _DummyEncoder(tp_size=2, collective_hook=collective_barrier.wait)
    enc1.text_model.load_state_dict(enc0.text_model.state_dict())

    r0 = BucketedNPUTextEncoderGraph(enc0, buckets=(16,), warmup_iters=1, group_sync=sync_for_rank(0))
    r1 = BucketedNPUTextEncoderGraph(enc1, buckets=(16,), warmup_iters=1, group_sync=sync_for_rank(1))
    _attach_live_replay(r0)
    _attach_live_replay(r1)

    ids_a = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    ids_b = torch.tensor([5, 6, 7], dtype=torch.long)

    def run_pair(ids: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(lambda: torch.inference_mode()(r0.encode)(ids))
            f1 = pool.submit(lambda: torch.inference_mode()(r1.encode)(ids))
            return f0.result(), f1.result()

    out0_a, out1_a = run_pair(ids_a)
    assert out0_a is not None and out1_a is not None
    torch.testing.assert_close(out0_a, out1_a, atol=0.0, rtol=0.0)
    initial_graph_r0 = r0._graphs[16].graph
    calls_after_first = len(enc0.text_model.forward_calls)
    assert len(enc1.text_model.forward_calls) == calls_after_first

    enc1.text_model.embed_tokens.weight = nn.Parameter(enc1.text_model.embed_tokens.weight.detach().clone())

    out0_b, out1_b = run_pair(ids_b)
    assert out0_b is not None and out1_b is not None
    torch.testing.assert_close(out0_b, out1_b, atol=0.0, rtol=0.0)
    assert r0._graphs[16].graph is not initial_graph_r0
    calls_after_recapture = len(enc0.text_model.forward_calls)
    assert calls_after_recapture == len(enc1.text_model.forward_calls)
    assert calls_after_recapture - calls_after_first == 3

    out0_c, out1_c = run_pair(ids_a)
    assert out0_c is not None and out1_c is not None
    torch.testing.assert_close(out0_c, out0_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out1_c, out1_a, atol=0.0, rtol=0.0)
    assert len(enc0.text_model.forward_calls) == calls_after_recapture + 1
    assert len(enc1.text_model.forward_calls) == calls_after_recapture + 1


def test_tp2_unequal_eligibility_and_missing_group_fall_back_to_eager(mock_npu_env: _FakeNPUModule) -> None:
    del mock_npu_env
    sync_for_rank = _make_barrier_min_sync(2)
    enc0 = _DummyEncoder(tp_size=2)
    enc1 = _DummyEncoder(tp_size=2)
    enc1.text_model.block_offloader = object()

    r0 = BucketedNPUTextEncoderGraph(enc0, buckets=(16,), warmup_iters=1, group_sync=sync_for_rank(0))
    r1 = BucketedNPUTextEncoderGraph(enc1, buckets=(16,), warmup_iters=1, group_sync=sync_for_rank(1))
    ids = torch.arange(4, dtype=torch.long)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(lambda: torch.inference_mode()(r0.encode)(ids))
        f1 = pool.submit(lambda: torch.inference_mode()(r1.encode)(ids))
        assert f0.result() is None
        assert f1.result() is None
    assert r0.captured_buckets == ()
    assert r1.captured_buckets == ()

    uncoordinated = BucketedNPUTextEncoderGraph(_DummyEncoder(tp_size=2), buckets=(16,))
    with torch.inference_mode():
        assert uncoordinated.encode(ids) is None
    assert uncoordinated.captured_buckets == ()


def test_image_graphs_adapter_wires_opt_in_text_encoder_graph(
    mock_npu_env: _FakeNPUModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    del mock_npu_env
    monkeypatch.setattr(image_adapter.NPUExactGraphRunner, "is_supported", staticmethod(lambda: True))
    model = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    nn.Module.__init__(model)
    model.vae = types.SimpleNamespace(_decode_tile=lambda x: x, _encode_moments=lambda x: x)
    model.text_encoder = _DummyEncoder()

    with pytest.raises(ValueError, match="npu_text_encoder_graph must be a bool"):
        image_adapter.apply_minimax_h3_image_graphs(
            model,
            OmniDiffusionConfig(
                additional_config={"npu_vae_tile_graph": False, "npu_text_encoder_graph": "yes"},
                enforce_eager=False,
                enable_cuda_graph_decode=True,
            ),
        )

    image_adapter.apply_minimax_h3_image_graphs(
        model,
        OmniDiffusionConfig(
            additional_config={"npu_vae_tile_graph": False, "npu_text_encoder_graph": True},
            enforce_eager=False,
            enable_cuda_graph_decode=True,
        ),
    )
    assert isinstance(model.text_encoder._npu_text_graph, BucketedNPUTextEncoderGraph)


@pytest.mark.parametrize(
    "env_override,supported",
    [
        (("TASK_QUEUE_ENABLE", "2"), True),
        (("ASCEND_LAUNCH_BLOCKING", "1"), True),
        (None, False),
    ],
)
def test_image_graphs_adapter_warns_and_falls_back_on_incompatible_runtime(
    mock_npu_env: _FakeNPUModule,
    monkeypatch: pytest.MonkeyPatch,
    env_override: tuple[str, str] | None,
    supported: bool,
) -> None:
    del mock_npu_env
    if env_override is not None:
        monkeypatch.setenv(*env_override)
    monkeypatch.setattr(image_adapter.NPUExactGraphRunner, "is_supported", staticmethod(lambda: supported))
    warnings: list[str] = []
    monkeypatch.setattr(image_adapter.logger, "warning", lambda msg, *args: warnings.append(msg % args))

    model = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    nn.Module.__init__(model)
    model.vae = types.SimpleNamespace(_decode_tile=lambda x: x, _encode_moments=lambda x: x)
    model.text_encoder = _DummyEncoder()
    original_forward = model.forward

    image_adapter.apply_minimax_h3_image_graphs(
        model,
        OmniDiffusionConfig(
            additional_config={
                "npu_vae_tile_graph": False,
                "npu_text_encoder_graph": True,
                "npu_deterministic": False,
            },
            enforce_eager=False,
            enable_cuda_graph_decode=True,
        ),
    )

    assert model.text_encoder._npu_text_graph is None
    assert model.forward == original_forward
    assert any("text encoder graphs disabled" in msg for msg in warnings)
    with torch.inference_mode():
        eager_out = model.text_encoder._encode(torch.arange(6, dtype=torch.long))
    assert tuple(eager_out.shape) == (6, MINIMAX_H3_QWEN3VL_HIDDEN_DIM)


@pytest.mark.skipif(not _has_real_npu_graph(), reason="requires Ascend NPU with NPUGraph support")
def test_real_npu_bucketed_graph_parity_and_oversized_fallback() -> None:
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.utils.network_utils import get_file_store_init_method

    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLTextModel

    class _SingleRankGroup:
        rank_in_group = 0
        world_size = 1

        def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
            return x

    device = torch.device("npu:0")
    cfg = types.SimpleNamespace(
        vocab_size=2048,
        hidden_size=MINIMAX_H3_QWEN3VL_HIDDEN_DIM,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=80,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 5000000.0, "mrope_section": [16, 12, 12]},
    )
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=get_file_store_init_method(),
        backend="gloo",
    )
    initialize_model_parallel()
    try:
        encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
        nn.Module.__init__(encoder)
        encoder.device_target = device
        encoder.encoder_group = _SingleRankGroup()
        encoder.quant_config = None
        encoder.image_token_id = 151655
        encoder.video_token_id = 151656
        encoder._tp_size = 1
        encoder._npu_text_graph = None
        encoder.vision = types.SimpleNamespace(config=types.SimpleNamespace(spatial_merge_size=2))
        encoder.text_model = MiniMaxH3Qwen3VLTextModel(
            encoder.encoder_group, cfg, selected_layer=2, dtype=torch.bfloat16
        ).to(device)
        torch.manual_seed(0)
        with torch.no_grad():
            for param in encoder.text_model.parameters():
                if param.ndim == 1:
                    nn.init.ones_(param)
                else:
                    nn.init.normal_(param, mean=0.0, std=0.02)
        encoder.eval()

        torch.manual_seed(0)
        lengths = [25, 32, 64, 128, 256, 512, 650]
        samples = {s: torch.randint(1, 2000, (s,), dtype=torch.long) for s in lengths}

        with torch.inference_mode():
            eager = {s: encoder._encode(ids).clone() for s, ids in samples.items()}
            runner = encoder.enable_npu_text_graph()
            runner.warmup()
            assert runner.graph_pool is not None
            assert runner.captured_buckets == DEFAULT_TE_GRAPH_BUCKETS

            for s, ids in samples.items():
                out = encoder._encode(ids).clone()
                assert out.shape == eager[s].shape
                cos = F.cosine_similarity(eager[s].float().flatten(), out.float().flatten(), dim=0).item()
                assert cos >= 0.9999, f"S={s}: cosine similarity {cos} < 0.9999"
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
