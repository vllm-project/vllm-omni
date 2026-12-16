# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for StreamPreEncode and packed TND MiniMax-H3 TokenRefiner."""

from __future__ import annotations

import queue
import sys
import threading
import types
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3t
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i
from vllm_omni.diffusion.models.minimax_h3.encoder import (
    MiniMaxH3Qwen3VLEncoder,
    MiniMaxH3Qwen3VLTextModel,
)
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _build_toy_qwen_encoder() -> MiniMaxH3Qwen3VLEncoder:
    """Build a small 2-layer causal Qwen3-VL text encoder on CPU without weights."""
    torch.manual_seed(0)
    cfg = SimpleNamespace(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
    )
    encoder = MiniMaxH3Qwen3VLEncoder("unused", device=torch.device("cpu"), load_model=False)
    encoder.image_token_id = 120
    encoder.video_token_id = 121
    encoder.vision = SimpleNamespace(config=SimpleNamespace(spatial_merge_size=2))
    encoder.text_model = MiniMaxH3Qwen3VLTextModel(
        group=SimpleNamespace(rank_in_group=0, world_size=1),
        config=cfg,
        selected_layer=2,
        dtype=torch.float32,
    )
    with torch.no_grad():
        for name, param in encoder.text_model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.05)
    return encoder


def test_encode_ids_batch_causal_parity_and_no_padding_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = _build_toy_qwen_encoder()
    seq_a = torch.tensor([3, 7, 11, 2, 19], dtype=torch.int64)
    seq_b = torch.tensor([5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53], dtype=torch.int64)
    seq_c = torch.tensor(list(range(10, 31)), dtype=torch.int64)

    serial = [encoder.encode_ids(seq) for seq in (seq_a, seq_b, seq_c)]
    batched = encoder.encode_ids_batch([seq_a, seq_b, seq_c])

    assert len(batched) == 3
    for got, ref in zip(batched, serial, strict=True):
        assert got.shape == ref.shape
        assert got.dtype == torch.bfloat16
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    # Mutating longer sequences' trailing tokens must not affect shorter sequences.
    seq_c_alt = seq_c.clone()
    seq_c_alt[5:] = 99
    batched_alt = encoder.encode_ids_batch([seq_a, seq_b, seq_c_alt])
    assert torch.equal(batched[0], batched_alt[0])
    assert torch.equal(batched[1], batched_alt[1])

    # Any multimodal placeholder token triggers automatic serial fallback (never _encode_batch_pure_text).
    mm_seq = torch.tensor([4, encoder.image_token_id, 8], dtype=torch.int64)
    called_serial: list[int] = []

    def spy_encode_ids(ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        called_serial.append(int(ids.numel()))
        return torch.zeros((int(ids.numel()), 32), dtype=torch.bfloat16)

    def fail_batched(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("_encode_batch_pure_text must not run when multimodal tokens are present")

    monkeypatch.setattr(encoder, "encode_ids", spy_encode_ids)
    monkeypatch.setattr(encoder, "_encode_batch_pure_text", fail_batched)
    out_mm = encoder.encode_ids_batch([seq_a, mm_seq])
    assert len(out_mm) == 2
    assert called_serial == [int(seq_a.numel()), int(mm_seq.numel())]


def test_stream_pre_encode_pop_once_and_abort_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = object.__new__(h3i.MiniMaxH3ImagePipeline)
    pipe.device = torch.device("cpu")
    pipe._dit_rank = 0
    pipe._dit_world = 1
    pipe.text_encoder_tp_size = 1
    pipe._pre_encoded_by_rid = {}
    pipe.text_encoder = SimpleNamespace(encode_ids_batch=lambda ids: [])

    batch_calls: list[list[str]] = []

    def fake_batch(prompts: list[str]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        batch_calls.append(list(prompts))
        return [
            (torch.full((len(p), 4), float(idx + 1), dtype=torch.bfloat16), torch.zeros(len(p)))
            for idx, p in enumerate(prompts)
        ]

    monkeypatch.setattr(pipe, "_encode_texts_batch", fake_batch)

    assert pipe.pre_encode_texts([("req-1", "cat"), ("req-2", "cat"), ("req-3", "dog")]) == 3
    assert batch_calls == [["cat", "cat", "dog"]]
    assert set(pipe._pre_encoded_by_rid) == {"req-1", "req-2", "req-3"}

    # Real pipeline.forward() pops req-1 once; same prompt under req-4 misses and encodes fresh.
    fallback_calls: list[str] = []
    seen_hiddens: list[torch.Tensor] = []

    def fake_parse(req: Any) -> dict[str, Any]:
        return {
            "prompt": req.prompt,
            "references": [],
            "width": 32,
            "height": 32,
            "canvas": (32, 32),
            "seed": 0,
            "steps": 1,
            "generator_device": "cpu",
            "output_type": "latent",
        }

    def fake_encode_text(prompt: str, refs: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        del refs
        fallback_calls.append(prompt)
        return torch.full((len(prompt), 4), 99.0, dtype=torch.bfloat16), torch.zeros(len(prompt))

    def fake_denoise(*, hidden: torch.Tensor, **_kw: Any) -> torch.Tensor:
        seen_hiddens.append(hidden)
        return torch.zeros((1, 4 * h3i._LATENT_CHANNELS), dtype=torch.float32)

    monkeypatch.setattr(pipe, "_parse_request", fake_parse)
    monkeypatch.setattr(pipe, "_noise_rows", lambda *_a, **_kw: torch.zeros((1, 4 * h3i._LATENT_CHANNELS)))
    monkeypatch.setattr(pipe, "_encode_references", lambda *_a, **_kw: [])
    monkeypatch.setattr(pipe, "_encode_text", fake_encode_text)
    monkeypatch.setattr(pipe, "_resident_dit_layers_on_device", lambda: nullcontext())
    monkeypatch.setattr(pipe, "_denoise", fake_denoise)

    pipe.forward(SimpleNamespace(request_id="req-1", prompt="cat"))
    assert "req-1" not in pipe._pre_encoded_by_rid
    assert fallback_calls == []
    assert float(seen_hiddens[-1][0, 0]) == 1.0

    # Re-running with the identical prompt under a different request_id must NOT reuse req-1.
    pipe.forward(SimpleNamespace(request_id="req-4", prompt="cat"))
    assert fallback_calls == ["cat"]
    assert float(seen_hiddens[-1][0, 0]) == 99.0

    # Abort cleanup drops queued-ahead entries cleanly with zero leak.
    assert pipe.drop_pre_encoded_texts(["req-2", "req-missing"]) == 1
    assert set(pipe._pre_encoded_by_rid) == {"req-3"}

    # Verify Worker -> ModelRunner delegation (including -1 auto-disable when unsupported).
    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = pipe
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = runner
    assert worker.drop_pre_encoded_texts(["req-3"]) == 1
    assert pipe._pre_encoded_by_rid == {}
    runner.pipeline = object()
    assert worker.pre_encode_texts([("a", "hi"), ("b", "yo")]) == -1
    assert worker.drop_pre_encoded_texts(["a"]) == 0

    # Verify DiffusionEngine wave hook & abort cleanup respect VLLM_OMNI_STREAM_PRE_ENCODE.
    def _mk_req(rid: str, prompt: Any) -> SimpleNamespace:
        return SimpleNamespace(request_id=rid, prompt=prompt, is_dummy_run_request_id=lambda _id: False)

    req_cur = _mk_req("r0", "sunset")
    req_w1 = _mk_req("r1", "mountain")
    req_mm = _mk_req("r_mm", {"prompt": "edit", "multi_modal_data": {"image": ["img.png"]}})
    states = {
        "r0": SimpleNamespace(req=req_cur, is_finished=lambda: False),
        "r1": SimpleNamespace(req=req_w1, is_finished=lambda: False),
        "r_mm": SimpleNamespace(req=req_mm, is_finished=lambda: False),
    }

    rpc_calls: list[tuple[str, tuple[Any, ...]]] = []

    def fake_rpc(method: str, *, args: tuple[Any, ...] = (), **_kw: Any) -> int:
        rpc_calls.append((method, args))
        return len(args[0]) if method == "pre_encode_texts" else 0

    eng = object.__new__(DiffusionEngine)
    eng.od_config = SimpleNamespace(step_execution=False, parallel_config=SimpleNamespace(data_parallel_size=1))
    eng.dp_concurrent = False
    eng._cv = threading.Condition()
    eng.stop_event = threading.Event()
    eng._scheduling_paused = False
    eng._streaming_playback = {}
    eng._stream_pre_encoded_rids = set()
    eng._stream_pre_encode_was_idle = False
    eng._stream_pre_encode_supported = None
    eng.abort_queue = queue.Queue()
    eng.scheduler = SimpleNamespace(
        _waiting=deque(["r_mm", "r1"]),
        get_request_state=lambda rid: states.get(rid),
        finish_requests=lambda *_a, **_kw: None,
    )
    eng.executor = SimpleNamespace(collective_rpc=fake_rpc)
    eng._cancel_request_chunk_states_locked = lambda _ids: None
    eng._poll_native_kv = lambda **_kw: None
    eng._remove_diffusion_kv_requests = lambda _ids: None

    sched_out = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(request_id="r0", req=req_cur)])

    # Default off -> zero RPCs.
    monkeypatch.delenv("VLLM_OMNI_STREAM_PRE_ENCODE", raising=False)
    eng._maybe_stream_pre_encode_for_wave(sched_out)
    assert rpc_calls == []

    # Opt-in on -> skips multimodal r_mm, batches r0 + waiting r1, tracks only r1.
    monkeypatch.setenv("VLLM_OMNI_STREAM_PRE_ENCODE", "1")
    eng._maybe_stream_pre_encode_for_wave(sched_out)
    assert rpc_calls == [("pre_encode_texts", ([("r0", "sunset"), ("r1", "mountain")],))]
    assert eng._stream_pre_encoded_rids == {"r1"}

    # Aborting r1 dispatches drop_pre_encoded_texts and evicts r1.
    eng._abort_requests(["r1"])
    assert rpc_calls[-1] == ("drop_pre_encoded_texts", (["r1"],))
    assert eng._stream_pre_encoded_rids == set()

    # Unsupported pipeline (-1) auto-disables further probes.
    eng.executor = SimpleNamespace(collective_rpc=lambda *_a, **_kw: -1)
    eng._maybe_stream_pre_encode_for_wave(sched_out)
    assert eng._stream_pre_encode_supported is False


class _ToyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class _ToyLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.linear.weight, 0.0, 0.08)

    @property
    def weight(self) -> torch.Tensor:
        return self.linear.weight

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.linear(x), None


class _ToyRefinerAttn(nn.Module):
    def __init__(self, hidden: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.softmax_scale = self.head_dim**-0.5
        self.vdn = None
        self.to_gate_compress = None
        self.qkv_proj = _ToyLinear(hidden, 3 * hidden)
        self.q_norm = _ToyRMSNorm(self.head_dim)
        self.k_norm = _ToyRMSNorm(self.head_dim)
        self.out_proj = _ToyLinear(hidden, hidden)

    def _project_qkv(self, x: torch.Tensor, rope_table: torch.Tensor | None = None):
        assert rope_table is None
        qkv, _ = self.qkv_proj(x)
        q, k, v = qkv.unflatten(-1, (3 * self.num_heads, self.head_dim)).split(self.num_heads, dim=1)
        return self.q_norm(q), self.k_norm(k), v, q, k

    def _run_packed_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int,
        num_requests: int = 1,
    ) -> torch.Tensor:
        del max_seqlen, packed_total, num_requests
        return h3t._sdpa_varlen_attention(q, k, v, cu_seqlens, self.softmax_scale)

    def forward(self, x: torch.Tensor, *, rope_table: None, cu_seqlens: torch.Tensor, max_seqlen: int, **_: Any):
        q, k, v, _, _ = self._project_qkv(x, rope_table=rope_table)
        out = self._run_packed_attention(
            q, k, v, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, packed_total=int(x.shape[0])
        )
        proj, _ = self.out_proj(out.reshape(int(x.shape[0]), -1))
        return proj


class _ToyMLP(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden * 2, bias=False, dtype=torch.bfloat16)
        self.fc2 = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.fc1.weight, 0.0, 0.08)
        nn.init.normal_(self.fc2.weight, 0.0, 0.08)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up)


def _build_toy_dit_for_refiner(hidden: int = 32, num_heads: int = 4, num_layers: int = 2) -> h3t.MiniMaxH3DiTModel:
    torch.manual_seed(42)
    refiner = object.__new__(h3t.MiniMaxH3TokenRefiner)
    nn.Module.__init__(refiner)
    blocks = []
    for _ in range(num_layers):
        blk = object.__new__(h3t.MiniMaxH3TokenRefinerBlock)
        nn.Module.__init__(blk)
        blk.norm1 = _ToyRMSNorm(hidden)
        blk.norm2 = _ToyRMSNorm(hidden)
        blk.attn = _ToyRefinerAttn(hidden, num_heads)
        blk.mlp = _ToyMLP(hidden)
        blocks.append(blk)
    refiner.blocks = nn.ModuleList(blocks)
    refiner.final_norm = _ToyRMSNorm(hidden)

    dit = object.__new__(h3t.MiniMaxH3DiTModel)
    nn.Module.__init__(dit)
    dit.condition_proj = _ToyLinear(hidden, hidden)
    dit.token_refiner = refiner
    return dit


def test_packed_token_refiner_tnd_and_fallback_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    dit = _build_toy_dit_for_refiner(hidden=32, num_heads=4, num_layers=2)
    assert dit.token_refiner.can_run_packed_batch() is True

    torch.manual_seed(7)
    lengths = [7, 19, 11]
    inputs = [torch.randn(ln, 32, dtype=torch.bfloat16) for ln in lengths]
    cu_list = [torch.tensor([0, ln], dtype=torch.int32) for ln in lengths]

    serial_outs = [
        dit.encode_text_condition(inp, refiner_cu_seqlens=cu, refiner_max_seqlen=ln)
        for inp, cu, ln in zip(inputs, cu_list, lengths, strict=True)
    ]

    # 1) Mocked Ascend NPU TND path (block-diagonal exact attention over actual_seq_qlen/kvlen).
    tnd_calls: list[dict[str, Any]] = []

    def fake_npu_fusion_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        head_num: int,
        input_layout: str,
        scale: float,
        keep_prob: float,
        sparse_mode: int,
        actual_seq_qlen: list[int],
        actual_seq_kvlen: list[int],
        inner_precise: int,
    ) -> tuple[torch.Tensor]:
        assert input_layout == "TND"
        assert head_num == q.shape[1]
        assert keep_prob == 1.0 and sparse_mode == 0 and inner_precise == 0
        assert actual_seq_qlen == actual_seq_kvlen
        tnd_calls.append({"actual_seq": list(actual_seq_qlen), "scale": scale})
        cu = torch.tensor([0, *actual_seq_qlen], dtype=torch.int32)
        return (h3t._sdpa_varlen_attention(q, k, v, cu, scale),)

    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu.npu_fusion_attention = fake_npu_fusion_attention  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    monkeypatch.setattr(h3t, "_is_npu_device", lambda _dev: True)
    monkeypatch.setenv("VLLM_OMNI_PACKED_REFINER_TND", "1")

    tnd_outs = dit.encode_text_condition_batch(
        inputs, refiner_cu_seqlens_list=cu_list, refiner_max_seqlens_list=lengths
    )
    assert len(tnd_calls) == 2  # 2 TokenRefiner layers
    assert tnd_calls[0]["actual_seq"] == [7, 26, 37]
    for got, ref in zip(tnd_outs, serial_outs, strict=True):
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    # Zero cross-prompt leakage in packed TND mode.
    inputs_mut = [inputs[0], inputs[1] * -3.0 + 1.5, inputs[2]]
    tnd_outs_mut = dit.encode_text_condition_batch(
        inputs_mut, refiner_cu_seqlens_list=cu_list, refiner_max_seqlens_list=lengths
    )
    torch.testing.assert_close(tnd_outs_mut[0], serial_outs[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(tnd_outs_mut[2], serial_outs[2], atol=2e-2, rtol=2e-2)

    # 2) Fallback when VLLM_OMNI_PACKED_REFINER_TND=0 (default): never touches torch_npu.
    tnd_calls.clear()
    monkeypatch.setenv("VLLM_OMNI_PACKED_REFINER_TND", "0")
    fb_outs = dit.encode_text_condition_batch(inputs, refiner_cu_seqlens_list=cu_list, refiner_max_seqlens_list=lengths)
    assert tnd_calls == []
    for got, ref in zip(fb_outs, serial_outs, strict=True):
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    # 3) Automatic fallback when npu_fusion_attention raises or seqlen >= 256.
    def failing_fa(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("unsupported TND shape")

    fake_torch_npu.npu_fusion_attention = failing_fa  # type: ignore[attr-defined]
    monkeypatch.setenv("VLLM_OMNI_PACKED_REFINER_TND", "1")
    err_fb_outs = dit.encode_text_condition_batch(
        inputs, refiner_cu_seqlens_list=cu_list, refiner_max_seqlens_list=lengths
    )
    for got, ref in zip(err_fb_outs, serial_outs, strict=True):
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    # Long sequence (>= 256) skips TND cleanly without calling npu_fusion_attention.
    long_lens = [256, 8]
    long_inputs = [torch.randn(ln, 32, dtype=torch.bfloat16) for ln in long_lens]
    long_cu = [torch.tensor([0, ln], dtype=torch.int32) for ln in long_lens]
    long_serial = [
        dit.encode_text_condition(inp, refiner_cu_seqlens=cu, refiner_max_seqlen=ln)
        for inp, cu, ln in zip(long_inputs, long_cu, long_lens, strict=True)
    ]
    long_batched = dit.encode_text_condition_batch(
        long_inputs, refiner_cu_seqlens_list=long_cu, refiner_max_seqlens_list=long_lens
    )
    for got, ref in zip(long_batched, long_serial, strict=True):
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
