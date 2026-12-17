# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Haru-122B-A10B config, router, audio/DRY/codec pool, lifecycle, and duplex ingress tests."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_test
from tests.model_executor.models.haru.conftest import CHECKPOINT_CONFIG, EOS, PAD, TINY_SPEC, build_tiny_codec
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.engine.duplex.json_utils import json_byte_len, json_dumps_text, json_loads
from vllm_omni.engine.duplex.session.helpers import audio_payload_size_bytes
from vllm_omni.entrypoints.duplex.audio_encoding import encode_audio as encode_duplex_audio
from vllm_omni.entrypoints.openai.audio_utils_mixin import _float32_to_pcm16_bytes
from vllm_omni.model_executor.common.audio.pcm import decode_pcm_f32le_base64, decode_pcm_f32le_bytes
from vllm_omni.model_executor.common.duplex.pcm_buffer import FixedFramePcmAppendBuffer
from vllm_omni.model_executor.models.haru import codec_triton
from vllm_omni.model_executor.models.haru import runtime as runtime_module
from vllm_omni.model_executor.models.haru.configuration_haru import (
    HaruCodecConfig,
    HaruConfig,
    HaruHeadConfig,
    HaruSpec,
    expert_quantization,
)
from vllm_omni.model_executor.models.haru.haru import AudioProjector, HaruForConditionalGeneration, _check_supported
from vllm_omni.model_executor.models.haru.meanflow_head import MeanFlowHead
from vllm_omni.model_executor.models.haru.model_state import HaruModelState, HaruStreamingAudioSnapshot
from vllm_omni.model_executor.models.haru.pipeline import HARU_PIPELINE
from vllm_omni.model_executor.models.haru.prompt import build_prompt, prompt_length
from vllm_omni.model_executor.models.haru.router import add_expert_bias, fused_biased_logits_topk_softmax
from vllm_omni.model_executor.models.haru.runtime import HaruRuntime
from vllm_omni.model_executor.models.haru.sampling import DryConfig, DryState
from vllm_omni.model_executor.models.haru.vibevoice_codec import CodecStream, VibeVoiceCodec
from vllm_omni.worker_v2.omni_model_runner import OmniGPUModelRunner

pytestmark = pytest.mark.core_model

DEPLOY_DIR = Path(__file__).parents[4] / "vllm_omni" / "deploy"

MOE_CHECKPOINT_CONFIG = {
    **CHECKPOINT_CONFIG,
    "router_bias": True,
    "lm": {
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 3072,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 64,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "tie_word_embeddings": False,
    },
    "head": {
        **CHECKPOINT_CONFIG["head"],
        "hidden_size": 3072,
        "num_layers": 4,
    },
}


class _Backbone(nn.Module):
    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        self.embedding = embedding

    def embed_input_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(ids)


class _TinyHaru(HaruForConditionalGeneration):
    def __init__(self, spec: HaruSpec = TINY_SPEC, codec: VibeVoiceCodec | None = None, vocab: int = 16):
        nn.Module.__init__(self)
        torch.manual_seed(0)
        hidden = spec.hidden_size
        self.haru_config = spec
        self.embedding = nn.Embedding(vocab, hidden)
        self.model = _Backbone(self.embedding)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.logits_processor = lambda lm_head, h: lm_head(h)
        self.model_audio_proj = AudioProjector(spec.latent_dim, hidden)
        self.user_audio_proj = AudioProjector(spec.latent_dim, hidden)
        self.head = MeanFlowHead(spec.head)
        self.codec = codec if codec is not None else build_tiny_codec()
        self.register_buffer("latent_scale", torch.ones(()))
        self.register_buffer("latent_bias", torch.zeros(()))


class _Encoded:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _Tok:
    def encode(self, text: str, add_special_tokens: bool = False) -> _Encoded:
        return _Encoded(ids=[1] * len(text.split()))


def _make_duplex_info(frame_samples: int, first: bool = False) -> dict[str, Any]:
    raw = np.zeros(frame_samples, dtype="<f4").tobytes()
    duplex: dict[str, Any] = {"payload": {"audio": raw}}
    if first:
        duplex["runtime_config"] = {"haru": {"system_prompt": "be brief", "speak_first": False, "seed": 7}}
    return {"duplex": duplex}


def _snr_db(reference: torch.Tensor, signal: torch.Tensor) -> float:
    ref_f, sig_f = reference.float(), signal.float()
    return float(10 * torch.log10(ref_f.pow(2).sum() / (ref_f - sig_f).pow(2).sum().clamp(min=1e-12)))


@pytest.mark.cpu
def test_haru_122b_moe_config_and_expert_quantization() -> None:
    cfg = HaruConfig(**MOE_CHECKPOINT_CONFIG)
    text = cfg.get_text_config()
    assert text.model_type == "qwen3_5_moe_text"
    assert (text.hidden_size, text.num_experts, text.num_experts_per_tok) == (3072, 16, 4)
    assert cfg.spec.router_bias is True
    assert text.tie_word_embeddings is False

    raw_q = {
        "quant_algo": "NVFP4",
        "quantized_modules": ["lm.layers.0.mlp.experts.0.gate_proj", "lm.layers.2.mlp.experts.1.up_proj"],
    }
    mixed = expert_quantization(raw_q, num_layers=4)
    assert mixed is not None
    assert mixed["quant_method"] == "modelopt"
    assert mixed["quant_algo"] == "MIXED_PRECISION"
    assert "model.layers.0.mlp.experts.0.gate_proj" in mixed["quantized_layers"]
    assert "model.layers.2.mlp.experts.0.gate_proj" in mixed["quantized_layers"]
    assert "model.layers.1.mlp.experts.0.gate_proj" not in mixed["quantized_layers"]
    assert "model.layers.3.mlp.experts.0.gate_proj" not in mixed["quantized_layers"]


@pytest.mark.cpu
def test_audio_payload_size_bytes_handles_typed_memoryview() -> None:
    arr = np.zeros(10, dtype=np.float32)
    assert audio_payload_size_bytes({"audio": memoryview(arr)}) == 40
    assert audio_payload_size_bytes({"audio": b"abcd"}) == 4
    assert audio_payload_size_bytes({"data": base64.b64encode(b"abc").decode("ascii")}) == 3
    assert audio_payload_size_bytes({}) == 0


@pytest.mark.cpu
def test_haru_122b_deploy_configs_merge_cleanly() -> None:
    for fname, expected_tp in (("haru_122b_nvfp4.yaml", 1), ("haru_122b.yaml", 4)):
        deploy = load_deploy_config(DEPLOY_DIR / fname)
        (stage,) = merge_pipeline_deploy(HARU_PIPELINE, deploy)
        assert deploy.session_mode == "duplex"
        assert stage.yaml_engine_args["tensor_parallel_size"] == expected_tp
        assert stage.yaml_engine_args["enable_prefix_caching"] is False
        assert stage.yaml_engine_args["skip_tokenizer_init"] is True


@pytest.mark.cpu
@pytest.mark.parametrize("top_k", [6, 8, 12])
def test_biased_logits_topk_softmax_matches_reference(top_k: int) -> None:
    torch.manual_seed(0)
    experts = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logits = torch.randn(5, experts, device=device, dtype=torch.float32)
    bias = torch.randn(experts, device=device, dtype=torch.float32) * 0.5
    weights, ids = fused_biased_logits_topk_softmax(logits, bias, top_k=top_k)

    ref_ids = torch.topk(logits + bias, top_k, dim=-1).indices
    ref_w = torch.softmax(logits.gather(-1, ref_ids), dim=-1)
    # Compare sorted by expert id (Triton top-k order may differ on ties)
    assert torch.equal(ids.sort(dim=-1).values, ref_ids.sort(dim=-1).values)
    got_sorted = weights.gather(-1, ids.argsort(dim=-1))
    ref_sorted = ref_w.gather(-1, ref_ids.argsort(dim=-1))
    assert torch.allclose(got_sorted, ref_sorted, atol=1e-5)


@pytest.mark.cpu
def test_add_expert_bias_rejects_gate_without_out_dtype() -> None:
    class _DummyExperts:
        is_monolithic = False
        global_num_experts = 8

    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.gate = torch.nn.Linear(16, 8, bias=False)
    layer.mlp.experts = _DummyExperts()
    with pytest.raises(RuntimeError, match="out_dtype"):
        add_expert_bias(torch.nn.ModuleList([layer]), top_k=2)


@pytest.mark.cpu
def test_meanflow_head_fused_weights_and_empty_batch() -> None:
    torch.manual_seed(1)
    cfg = HaruHeadConfig(hidden_size=64, latent_dim=16, num_layers=2, ffn_ratio=2.0, num_steps=1)
    head = MeanFlowHead(cfg).eval()
    hid = torch.randn(4, 64)
    noise = torch.randn(4, 16)
    guid = torch.tensor([1.0, 1.25, 1.5, 2.0])

    ref = head.sample(hid, noise, guid)
    head.optimize_for_inference(max_batch_size=8)
    opt = head.sample(hid, noise, guid)
    assert torch.allclose(ref, opt, atol=1e-5, rtol=1e-4)

    empty = head.sample(torch.empty(0, 64), torch.empty(0, 16))
    assert empty.shape == (0, 16)


@pytest.mark.cpu
def test_build_prompt_encoded_reference_matches_direct(tiny_codec) -> None:
    class _CharTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> _Encoded:
            return _Encoded(ids=[ord(c) % 64 for c in text])

    ref = torch.randn(3 * TINY_SPEC.frame_samples)
    g1 = torch.Generator(device=tiny_codec.device).manual_seed(42)
    g2 = torch.Generator(device=tiny_codec.device).manual_seed(42)

    p_direct = build_prompt(TINY_SPEC, tiny_codec, _CharTok(), "hello", ref, True, g1)

    mean = tiny_codec.encode(ref)
    whole = len(ref) // TINY_SPEC.frame_samples
    quietest_idx = int(ref[: whole * TINY_SPEC.frame_samples].reshape(whole, -1).square().mean(dim=1).argmin())
    p_cached = build_prompt(
        TINY_SPEC, tiny_codec, _CharTok(), "hello", ref, True, g2, encoded_reference=(mean, quietest_idx)
    )

    assert torch.equal(p_direct.tokens, p_cached.tokens)
    assert torch.allclose(p_direct.model_latents, p_cached.model_latents, atol=1e-6)
    assert torch.allclose(p_direct.user_latents, p_cached.user_latents, atol=1e-6)
    assert torch.equal(p_direct.model_mask, p_cached.model_mask)
    assert torch.equal(p_direct.user_mask, p_cached.user_mask)


@pytest.mark.cpu
def test_raw_bytes_pcm_buffer_and_fast_audio_encoding() -> None:
    samples = np.linspace(-0.5, 0.5, 6400, dtype="<f4")
    b64_in = base64.b64encode(samples.tobytes()).decode("ascii")
    src_payload = {"type": "audio", "format": "pcm_f32le", "sample_rate_hz": 24000, "audio": b64_in}

    buf_b64 = FixedFramePcmAppendBuffer(sample_rate_hz=24000, frame_samples=3200, chunk_period_ms=133, raw_bytes=False)
    buf_raw = FixedFramePcmAppendBuffer(sample_rate_hz=24000, frame_samples=3200, chunk_period_ms=133, raw_bytes=True)

    r_b64 = buf_b64.prepare_append(src_payload, operation_id="op1", chunk_period_ms=133, allow_emit=True)
    r_raw = buf_raw.prepare_append(src_payload, operation_id="op1", chunk_period_ms=133, allow_emit=True)
    assert r_b64.payload is not None and r_raw.payload is not None
    assert isinstance(r_b64.payload["audio"], str)
    assert isinstance(r_raw.payload["audio"], bytes)
    assert np.allclose(
        np.frombuffer(decode_pcm_f32le_base64(r_b64.payload["audio"]), dtype="<f4"),
        np.frombuffer(decode_pcm_f32le_bytes(r_raw.payload["audio"]), dtype="<f4"),
    )
    # Strict str-only contract preserved for decode_pcm_f32le_base64
    with pytest.raises(ValueError, match="must be base64 pcm_f32le"):
        decode_pcm_f32le_base64(b"bytes")

    # Fast path for "pcm" matches AudioMixin._float32_to_pcm16_bytes bit-for-bit (incl. NaN & boundaries).
    edge_f32 = np.array([-1.5, -1.0, -0.5, 0.0, float("nan"), 0.5, 1.0 - 2**-24, 1.0, 1.5], dtype=np.float32)
    enc_f32 = encode_duplex_audio(edge_f32, 24000, "pcm", 1.0)
    assert enc_f32 is not None
    assert base64.b64decode(enc_f32) == _float32_to_pcm16_bytes(edge_f32)

    int16_arr = np.array([-32768, -100, 0, 100, 32767], dtype=np.int16)
    enc_i16 = encode_duplex_audio(int16_arr, 24000, "pcm", 1.0)
    assert enc_i16 is not None
    assert base64.b64decode(enc_i16) == int16_arr.astype("<i2").tobytes()

    bf16_tensor = torch.tensor([0.0, 0.5, -0.5], dtype=torch.bfloat16)
    enc_bf16 = encode_duplex_audio(bf16_tensor, 24000, "pcm", 1.0)
    assert enc_bf16 is not None
    assert base64.b64decode(enc_bf16) == _float32_to_pcm16_bytes(bf16_tensor.float().numpy())


@pytest.mark.cpu
def test_duplex_json_utils_and_typeerror_fallback() -> None:
    payload = {"type": "response.audio.delta", "delta": "AAAA", "seq": 42}
    text = json_dumps_text(payload)
    assert json_loads(text) == payload
    assert json_byte_len(payload) == len(text.encode("utf-8"))

    # Non-str dict keys cause orjson.dumps to raise TypeError and must fall back cleanly to stdlib json.
    non_str_key_payload: dict[object, object] = {1: "a", "b": 2}
    fallback_text = json_dumps_text(non_str_key_payload)
    assert json_loads(fallback_text) == {"1": "a", "b": 2}
    assert json_byte_len(non_str_key_payload) == len(fallback_text.encode("utf-8"))

    with pytest.raises(ValueError):
        json_loads("{bad json")


@pytest.mark.cpu
def test_haru_check_supported_async_scheduling_gate(monkeypatch) -> None:
    class _ParallelCfg:
        pipeline_parallel_size = 1
        data_parallel_size = 1
        enable_expert_parallel = False

    class _CacheCfg:
        enable_prefix_caching = False

    class _SchedCfg:
        async_scheduling = True

    class _ModelCfg:
        dtype = torch.bfloat16

    class _VllmCfg:
        parallel_config = _ParallelCfg()
        cache_config = _CacheCfg()
        scheduler_config = _SchedCfg()
        model_config = _ModelCfg()
        speculative_config = None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(codec_triton, "is_available", lambda: True)
    _check_supported(_VllmCfg())  # type: ignore[arg-type]

    monkeypatch.setattr(codec_triton, "is_available", lambda: False)
    with pytest.raises(ValueError, match="async_scheduling"):
        _check_supported(_VllmCfg())  # type: ignore[arg-type]


@pytest.mark.cpu
def test_haru_streaming_audio_snapshot_discarded_frame_raises() -> None:
    sr = torch.tensor(24000, dtype=torch.int64)
    audio = torch.zeros((1, 4), dtype=torch.int16)

    ok_snap = HaruStreamingAudioSnapshot(
        audio=audio, active_rows=[0], num_reqs=2, sample_rate=sr, has_discarded=torch.tensor(False)
    )
    out = ok_snap.get_output()
    assert out[0] is not None and out[1] is None

    bad_snap = HaruStreamingAudioSnapshot(
        audio=audio, active_rows=[0], num_reqs=2, sample_rate=sr, has_discarded=torch.tensor(True)
    )
    with pytest.raises(RuntimeError, match="discarded a sampled Haru frame"):
        bad_snap.get_output()


@pytest.mark.cpu
def test_haru_runtime_preprocess_batch_rows_atomic_rollback(monkeypatch) -> None:
    monkeypatch.setattr(runtime_module, "load_tokenizer", lambda _path: _Tok())
    model = _TinyHaru()
    rt = HaruRuntime(model, model_path="unused", max_slots=4)
    plen = prompt_length(_Tok(), "be brief", 0, False, TINY_SPEC.frame_samples)

    # Row 0 is a valid new conversation; row 1 fails (non-zero computed for missing conversation).
    embeds = torch.zeros((plen + 1, TINY_SPEC.hidden_size))
    ids = torch.zeros((plen + 1,), dtype=torch.long)
    free_before = len(rt._free_slots)
    with pytest.raises(RuntimeError, match="lost its state"):
        rt.preprocess_batch_rows(
            req_ids=["r0", "r_bad"],
            starts=[0, plen],
            spans=[plen, 1],
            computed_list=[0, 5],
            prompt_lens=[plen, plen],
            infos=[_make_duplex_info(TINY_SPEC.frame_samples, first=True), _make_duplex_info(TINY_SPEC.frame_samples)],
            input_ids=ids,
            embeds=embeds,
        )
    assert rt._conversations == {}
    assert len(rt._free_slots) == free_before


@pytest.mark.cpu
def test_haru_runtime_sr_cpu_and_open_slot_rollback(monkeypatch) -> None:
    monkeypatch.setattr(runtime_module, "load_tokenizer", lambda _path: _Tok())
    model = _TinyHaru()
    with torch.device("meta"):
        rt = HaruRuntime(model, model_path="unused", max_slots=4, max_batch_size=2)
    assert rt._sr_cpu.device.type == "cpu"
    assert int(rt._sr_cpu.item()) == TINY_SPEC.sample_rate
    assert rt._max_batch_size == 2

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("codec stream init boom")

    monkeypatch.setattr(runtime_module, "open_stream", _boom)
    plen = prompt_length(_Tok(), "be brief", 0, False, TINY_SPEC.frame_samples)
    free_before = len(rt._free_slots)
    with pytest.raises(RuntimeError, match="codec stream init boom"):
        rt.add_row(
            torch.zeros(plen, dtype=torch.long),
            None,
            {
                "request_id": "req-fail",
                "_omni_num_computed_tokens": 0,
                "_omni_prompt_len": plen,
                **_make_duplex_info(TINY_SPEC.frame_samples, first=True),
            },
        )
    assert rt._conversations == {}
    assert len(rt._free_slots) == free_before


@pytest.mark.cpu
def test_haru_runtime_stream_weight_guard_and_reload_invalidation(monkeypatch) -> None:
    monkeypatch.setattr(runtime_module, "load_tokenizer", lambda _path: _Tok())
    model = _TinyHaru()
    model.register_buffer("stream_weight", torch.zeros((2, TINY_SPEC.hidden_size)), persistent=False)
    model._stream_weight_loaded = False
    rt = HaruRuntime(model, model_path="unused", max_slots=4)

    plen = prompt_length(_Tok(), "be brief", 0, False, TINY_SPEC.frame_samples)
    rt.add_row(
        torch.zeros(plen, dtype=torch.long),
        None,
        {
            "request_id": "req-sw",
            "_omni_num_computed_tokens": 0,
            "_omni_prompt_len": plen,
            **_make_duplex_info(TINY_SPEC.frame_samples, first=True),
        },
    )
    hidden = torch.ones((1, TINY_SPEC.hidden_size))
    logits = torch.full((1, 16), 3.0)
    rt.adjust_logits(hidden, logits)
    # When stream_weight is not yet loaded, PAD/EOP logits fall back to lm_head (not zeroed stream_weight).
    expected = hidden[0].float() @ model.lm_head.weight[[TINY_SPEC.pad_token_id, TINY_SPEC.eop_token_id]].float().T
    assert float(logits[0, TINY_SPEC.pad_token_id].item()) == pytest.approx(float(expected[0].item()))
    assert float(logits[0, TINY_SPEC.eop_token_id].item()) == pytest.approx(float(expected[1].item()))

    # warm_up(reload=True) clears cached encoded reference latents without clobbering active slots.
    rt._ref_mean_cache["k"] = (torch.zeros(1), 0)
    free_before = list(rt._free_slots)
    rt.warm_up(reload=True)
    assert rt._ref_mean_cache == {}
    assert rt._free_slots == free_before


@pytest.mark.cpu
def test_haru_model_state_lifecycle_preserves_resumable_conversation_across_slot_release(monkeypatch) -> None:
    monkeypatch.setattr(runtime_module, "load_tokenizer", lambda _path: _Tok())
    model = _TinyHaru()
    rt = HaruRuntime(model, model_path="unused", max_slots=4)
    model.runtime = rt

    plen = prompt_length(_Tok(), "be brief", 0, False, TINY_SPEC.frame_samples)
    for rid in ("req-1", "req-2"):
        rt.add_row(
            torch.zeros(plen, dtype=torch.long),
            None,
            {
                "request_id": rid,
                "_omni_num_computed_tokens": 0,
                "_omni_prompt_len": plen,
                **_make_duplex_info(TINY_SPEC.frame_samples, first=True),
            },
        )
    assert "req-1" in rt._conversations and "req-2" in rt._conversations

    class _FakeIntermediateBuf:
        def __init__(self) -> None:
            self.buffers: list[dict[str, Any]] = [{"req_id": "req-1"}]
            self.req_id_to_index = {"req-1": 0}

        def remove_request(self, idx: int) -> None:
            self.buffers[idx] = {}
            self.req_id_to_index.clear()

    class _FakeMtp:
        def release_request(self, req_id: str, req_index: int) -> None:
            del req_id, req_index

        def suspend_audio(self, req_id: str, req_index: int) -> None:
            del req_id, req_index

    state = object.__new__(HaruModelState)
    state.model = model
    state.intermediate_buffer = _FakeIntermediateBuf()  # type: ignore[assignment]
    state._mtp_state = _FakeMtp()  # type: ignore[assignment]

    # Inter-frame runner slot release must preserve resumable duplex conversation state.
    state.remove_request(0)
    assert "req-1" in rt._conversations

    # Preemption and request completion must release the conversation and its slot.
    state.on_request_preempted("req-1", 0)
    assert "req-1" not in rt._conversations
    model.on_requests_finished({"req-2"})
    assert "req-2" not in rt._conversations


@pytest.mark.cpu
def test_codec_triton_stream_and_gdn_pdl_import_isolation() -> None:
    import ast

    haru_dir = Path(__file__).parents[4] / "vllm_omni" / "model_executor" / "models" / "haru"
    for fname in ("meanflow_head.py", "runtime.py"):
        tree = ast.parse((haru_dir / fname).read_text())
        # No top-level runtime import of codec_triton.stream (must stay lazy for non-Triton hosts).
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and "codec_triton.stream" in node.module:
                raise AssertionError(f"{fname} eagerly imports {node.module} at module top level")

    # gdn_pdl must only be referenced by haru.py in production code.
    importers = [
        p.relative_to(haru_dir).as_posix()
        for p in haru_dir.rglob("*.py")
        if p.name != "gdn_pdl.py" and "gdn_pdl" in p.read_text()
    ]
    assert importers == ["haru.py"]


@pytest.mark.cpu
def test_omni_model_runner_decode_graph_eligible_preserves_max_query_len() -> None:
    class _FakeBatchReqState:
        def __init__(self, has_prefill: bool, decode_graph_eligible: bool) -> None:
            self.num_tokens = 4
            self.has_prefill = has_prefill
            self.decode_graph_eligible = decode_graph_eligible

    runner = object.__new__(OmniGPUModelRunner)
    runner.pcp_manager = None

    _, mql_prefill = runner._adjust_dispatch_token_count(_FakeBatchReqState(True, False), 4, 1)
    assert mql_prefill is None

    _, mql_eligible = runner._adjust_dispatch_token_count(_FakeBatchReqState(True, True), 4, 1)
    assert mql_eligible == 1


@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_dry_pool_matches_cpu_reference() -> None:
    from vllm_omni.model_executor.models.haru.dry_triton import GpuDryPool

    device = torch.device("cuda")
    cfg = DryConfig()
    banned = [1, 2, 3]
    pool = GpuDryPool(max_slots=4, config=cfg, exempt_ids=banned, device=device)
    cpu_states = [DryState(cfg, set(banned)) for _ in range(4)]
    for s in range(4):
        pool.reset_slot(s, enabled=True)

    rng = np.random.default_rng(123)
    vocab = 512
    for step in range(40):
        toks = rng.integers(0, vocab, size=(4, 2), dtype=np.int64)
        toks_gpu = torch.from_numpy(toks).to(device)
        slots = torch.arange(4, device=device, dtype=torch.int64)
        pool.update(slots, toks_gpu[:, 0])
        for s in range(4):
            cpu_states[s].update(int(toks[s, 0]))

        logits_base = torch.randn(4, vocab, device=device, dtype=torch.float32)
        logits_gpu = logits_base.clone()
        pool.apply(logits_gpu, slots, slots)

        logits_cpu = logits_base.clone()
        for s in range(4):
            cpu_states[s].apply(logits_cpu[s])
        assert torch.allclose(logits_gpu, logits_cpu, atol=1e-4), f"DRY mismatch at step {step}"


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.skipif(not (torch.cuda.is_available() and codec_triton.is_available()), reason="CUDA + Triton required")
def test_triton_codec_pool_matches_codec_stream_and_isolates_slots() -> None:
    from vllm_omni.model_executor.models.haru.codec_triton.stream import TritonCodecPool

    cfg = HaruCodecConfig(
        latent_dim=64, base_channels=32, ratios=(4, 4), encoder_depths=(1, 1, 1), decoder_depths=(1, 1, 1)
    )
    torch.manual_seed(0)
    codec = VibeVoiceCodec(cfg)
    with torch.no_grad():
        for name, param in codec.named_parameters():
            if param.dim() > 1:
                param.normal_(0.0, 0.1)
            elif name.endswith("bias"):
                param.zero_()
    codec = codec.to(device="cuda", dtype=torch.bfloat16).eval()

    pool = TritonCodecPool(codec, max_slots=4, buckets=(1, 2, 4))
    pool.warmup()
    # Slab size equals max_slots (padding uses slot=-1 without doubling slab memory).
    assert pool._enc_slab.shape[0] == 4
    assert pool._dec_slab.shape[0] == 4

    # Empty batch returns cleanly without launching a graph.
    empty_enc = pool.encode_batch(
        torch.empty((0, cfg.frame_samples), device="cuda", dtype=torch.bfloat16),
        torch.empty((0,), device="cuda", dtype=torch.long),
    )
    empty_dec = pool.decode_batch(
        torch.empty((0, 1, cfg.latent_dim), device="cuda", dtype=torch.bfloat16),
        torch.empty((0,), device="cuda", dtype=torch.long),
    )
    assert empty_enc.shape == (0, 1, cfg.latent_dim)
    assert empty_dec.shape == (0, cfg.frame_samples)

    # Compare 3 active slots inside padded bucket=4 against reference PyTorch CodecStream,
    # including staggered history lengths and swapping batch slot positions between steps.
    ref_streams = {s: CodecStream(codec, batch=1) for s in (0, 2, 3)}
    # Advance slot 0 by 2 extra frames alone so slots carry different streaming histories.
    for pre in range(2):
        torch.manual_seed(50 + pre)
        solo_audio = torch.randn((1, cfg.frame_samples), device="cuda", dtype=torch.bfloat16) * 0.2
        solo_slot = torch.tensor([0], device="cuda", dtype=torch.long)
        m_solo = pool.encode_batch(solo_audio, solo_slot)
        m_ref = ref_streams[0].encode(solo_audio)
        assert _snr_db(m_ref, m_solo) > 30.0
        w_solo = pool.decode_batch(m_solo, solo_slot)
        w_ref = ref_streams[0].decode(m_ref)
        assert _snr_db(w_ref, w_solo) > 30.0

    slot_orders = ([0, 2, 3], [3, 0, 2], [2, 3, 0], [0, 3, 2], [3, 2, 0], [2, 0, 3])
    prev_out: torch.Tensor | None = None
    prev_out_copy: torch.Tensor | None = None
    for step, order in enumerate(slot_orders):
        slots = torch.tensor(order, device="cuda", dtype=torch.long)
        torch.manual_seed(100 + step)
        audio = torch.randn((3, cfg.frame_samples), device="cuda", dtype=torch.bfloat16) * 0.2
        means_pool = pool.encode_batch(audio, slots)
        means_ref = torch.cat([ref_streams[s].encode(audio[i : i + 1]) for i, s in enumerate(order)], dim=0)
        assert _snr_db(means_ref, means_pool) > 30.0

        wav_pool = pool.decode_batch(means_pool, slots)
        wav_ref = torch.cat([ref_streams[s].decode(means_ref[i : i + 1]) for i, s in enumerate(order)], dim=0)
        assert _snr_db(wav_ref, wav_pool) > 30.0

        # Verify previous replay's output tensor was cloned and not overwritten by the new replay.
        if prev_out is not None and prev_out_copy is not None:
            assert torch.equal(prev_out, prev_out_copy)
        prev_out = wav_pool
        prev_out_copy = wav_pool.clone()

    # Verify bounded max_batch_size < max_slots chunks larger batches cleanly.
    chunked_pool = TritonCodecPool(codec, max_slots=4, max_batch_size=2, buckets=(1, 2, 4))
    chunked_pool.warmup()
    assert chunked_pool._buckets == [1, 2]
    ref_chunked = {s: CodecStream(codec, batch=1) for s in (0, 1, 2)}
    torch.manual_seed(321)
    audio3 = torch.randn((3, cfg.frame_samples), device="cuda", dtype=torch.bfloat16) * 0.2
    slots3 = torch.tensor([0, 1, 2], device="cuda", dtype=torch.long)
    enc3 = chunked_pool.encode_batch(audio3, slots3)
    enc3_ref = torch.cat([ref_chunked[s].encode(audio3[s : s + 1]) for s in range(3)], dim=0)
    assert _snr_db(enc3_ref, enc3) > 30.0
    dec3 = chunked_pool.decode_batch(enc3, slots3)
    dec3_ref = torch.cat([ref_chunked[s].decode(enc3_ref[s : s + 1]) for s in range(3)], dim=0)
    assert _snr_db(dec3_ref, dec3) > 30.0


@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_router_meanflow_graph_and_pcm16_kernel() -> None:
    # 1) Router Triton kernel parity on CUDA with MoE expert counts.
    torch.manual_seed(11)
    for num_experts, top_k in ((128, 8), (256, 8)):
        logits = torch.randn(7, num_experts, device="cuda", dtype=torch.float32)
        bias = torch.randn(num_experts, device="cuda", dtype=torch.float32) * 0.3
        weights, ids = fused_biased_logits_topk_softmax(logits, bias, top_k=top_k)
        ref_ids = torch.topk(logits + bias, top_k, dim=-1).indices
        ref_w = torch.softmax(logits.gather(-1, ref_ids), dim=-1)
        assert torch.equal(ids.sort(dim=-1).values, ref_ids.sort(dim=-1).values)
        assert torch.allclose(
            weights.gather(-1, ids.argsort(dim=-1)),
            ref_w.gather(-1, ref_ids.argsort(dim=-1)),
            atol=1e-5,
        )

    # 2) MeanFlowHead CUDA graph capture & replay parity (including chunked batch > max_batch_size).
    torch.manual_seed(12)
    cfg = HaruHeadConfig(hidden_size=64, latent_dim=16, num_layers=2, ffn_ratio=2.0, num_steps=1)
    head = MeanFlowHead(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    ref_inputs = [
        (
            torch.randn(b, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(b, 16, device="cuda", dtype=torch.bfloat16),
            torch.linspace(1.0, 2.0, b, device="cuda", dtype=torch.bfloat16),
        )
        for b in (1, 3, 8, 10)
    ]
    refs = [head.sample(h, n, g) for h, n, g in ref_inputs]
    head.optimize_for_inference(max_batch_size=8)
    assert head._sample_graphs
    for (h, n, g), ref in zip(ref_inputs, refs):
        got = head.sample(h, n, g)
        assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)

    # 3) _bf16_to_pcm16 Triton kernel boundary & NaN parity with symmetric PyTorch fallback.
    edge_bf16 = torch.tensor(
        [-1.5, -1.0, -0.5, 0.0, float("nan"), 0.5, 1.0, 1.5], device="cuda", dtype=torch.bfloat16
    ).unsqueeze(0)
    got_i16 = runtime_module._bf16_to_pcm16(edge_bf16).cpu().numpy()[0]
    expected_i16 = np.array([-32767, -32767, -16384, 0, 0, 16384, 32767, 32767], dtype=np.int16)
    assert np.array_equal(got_i16, expected_i16)


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.skipif(not (torch.cuda.is_available() and codec_triton.is_available()), reason="CUDA + Triton required")
def test_haru_runtime_gpu_fast_path_ring_wraparound_and_slot_reuse(monkeypatch) -> None:
    monkeypatch.setattr(runtime_module, "load_tokenizer", lambda _path: _Tok())
    codec_cfg = HaruCodecConfig(
        latent_dim=64, base_channels=32, ratios=(4, 4), encoder_depths=(1, 1, 1), decoder_depths=(1, 1, 1)
    )
    spec = HaruSpec(
        sample_rate=64,
        frame_samples=codec_cfg.frame_samples,
        latent_dim=64,
        pad_token_id=PAD,
        eop_token_id=6,
        dtype="bfloat16",
        lm={"hidden_size": 32, "eos_token_id": EOS},
        codec=codec_cfg,
        head=HaruHeadConfig(hidden_size=32, latent_dim=64, num_layers=1, ffn_ratio=1.0),
    )
    torch.manual_seed(0)
    codec = VibeVoiceCodec(codec_cfg)
    with torch.no_grad():
        for name, param in codec.named_parameters():
            if param.dim() > 1:
                param.normal_(0.0, 0.1)
            elif name.endswith("bias"):
                param.zero_()
    model = _TinyHaru(spec=spec, codec=codec, vocab=32).to(device="cuda", dtype=torch.bfloat16).eval()
    rt = HaruRuntime(model, model_path="unused", max_slots=4)
    rt._init_gpu_pools()
    assert rt.use_gpu_fast_path is True

    plen = prompt_length(_Tok(), "be brief", 0, False, spec.frame_samples)
    # Run 36 steps (> 8-slot audio ring AND > 32-slot meta ring) without corruption.
    embeds = torch.empty((plen, spec.hidden_size), device="cuda", dtype=torch.bfloat16)
    rt.preprocess_batch_rows(
        req_ids=["s1"],
        starts=[0],
        spans=[plen],
        computed_list=[0],
        prompt_lens=[plen],
        infos=[_make_duplex_info(spec.frame_samples, first=True)],
        input_ids=torch.zeros((plen,), device="cuda", dtype=torch.long),
        embeds=embeds,
    )
    hidden = torch.randn((1, spec.hidden_size), device="cuda", dtype=torch.bfloat16)
    rt.adjust_logits(hidden, torch.randn((1, 32), device="cuda", dtype=torch.float32))
    audio_gpu, active_rows, has_discarded = rt.finish_step_gpu(
        ["s1"], torch.tensor([[11]], device="cuda", dtype=torch.int64), torch.tensor([1], device="cuda")
    )
    assert audio_gpu is not None and audio_gpu.shape == (1, spec.frame_samples)
    assert active_rows == [0]
    assert has_discarded is not None and not bool(has_discarded.item())

    for step in range(36):
        live_embeds = torch.empty((1, spec.hidden_size), device="cuda", dtype=torch.bfloat16)
        rt.preprocess_batch_rows(
            req_ids=["s1"],
            starts=[0],
            spans=[1],
            computed_list=[plen + step],
            prompt_lens=[plen + step + 1],
            infos=[_make_duplex_info(spec.frame_samples)],
            input_ids=torch.zeros((1,), device="cuda", dtype=torch.long),
            embeds=live_embeds,
        )
        rt.adjust_logits(hidden, torch.randn((1, 32), device="cuda", dtype=torch.float32))
        tok = torch.tensor([[12]], device="cuda", dtype=torch.int64)
        num_s = torch.tensor([0 if step == 35 else 1], device="cuda")
        _, _, discarded = rt.finish_step_gpu(["s1"], tok, num_s)
        assert discarded is not None
        assert bool(discarded.item()) is (step == 35)

    # Heterogeneous batch: row 0 is an unfinished chunked prefill (samples=False, num_sampled=0),
    # row 1 is a live decode frame (samples=True, num_sampled=1). Must not flag has_discarded.
    mixed_embeds = torch.empty((2, spec.hidden_size), device="cuda", dtype=torch.bfloat16)
    rt.preprocess_batch_rows(
        req_ids=["s_chunk", "s1"],
        starts=[0, 1],
        spans=[1, 1],
        computed_list=[0, plen + 36],
        prompt_lens=[plen, plen + 37],
        infos=[_make_duplex_info(spec.frame_samples, first=True), _make_duplex_info(spec.frame_samples)],
        input_ids=torch.zeros((2,), device="cuda", dtype=torch.long),
        embeds=mixed_embeds,
    )
    mixed_hidden = torch.randn((2, spec.hidden_size), device="cuda", dtype=torch.bfloat16)
    rt.adjust_logits(mixed_hidden, torch.randn((2, 32), device="cuda", dtype=torch.float32))
    mixed_audio, mixed_active, mixed_discarded = rt.finish_step_gpu(
        ["s_chunk", "s1"],
        torch.tensor([[0], [13]], device="cuda", dtype=torch.int64),
        torch.tensor([0, 1], device="cuda"),
    )
    assert mixed_audio is not None and mixed_audio.shape == (1, spec.frame_samples)
    assert mixed_active == [1]
    assert mixed_discarded is not None and not bool(mixed_discarded.item())
    rt.release({"s_chunk"})

    # Release slot and verify _last_tokens / _last_latents are zeroed (no cross-session leakage).
    slot_id = rt._conversations["s1"].slot_id
    rt.release({"s1"})
    assert rt._last_tokens is not None and int(rt._last_tokens[slot_id].item()) == 0
    assert rt._last_latents is not None and float(rt._last_latents[slot_id].abs().max().item()) == 0.0


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdn_pdl_chain_matches_reference() -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.triton_utils import triton

    from vllm_omni.model_executor.models.haru.gdn_pdl import (
        _VLLM_PAD_SLOT_ID,
        _causal_conv1d_update_pdl_kernel,
        _fused_recurrent_gdn_pdl_kernel,
        fused_gdn_gated_rms_norm_pdl,
    )
    from vllm_omni.model_executor.models.haru.pdl import is_pdl_supported

    if not is_pdl_supported():
        pytest.skip("SM90+ PDL not supported on this GPU")

    # Verify fallback delegation works without importing private non-upstream modules.
    called: list[bool] = []

    def _dummy_fallback(**kw: Any) -> torch.Tensor:
        called.append(True)
        return kw["out"]

    dummy = torch.zeros((1, 16), device="cuda", dtype=torch.bfloat16)
    fused_gdn_gated_rms_norm_pdl(
        x=dummy,
        z=dummy,
        weight=torch.ones(16, device="cuda", dtype=torch.bfloat16),
        out=dummy,
        scale=torch.ones(1, device="cuda", dtype=torch.float32),
        _fallback=_dummy_fallback,
    )
    assert called == [True]

    h_k, h_v, k_dim, v_dim = 4, 16, 128, 128
    qkv_dim = 2 * h_k * k_dim + h_v * v_dim
    z_dim = h_v * v_dim
    scale = k_dim**-0.5

    for batch in (1, 4, 8):
        torch.manual_seed(7 + batch)
        qkvz = torch.randn(batch, qkv_dim + z_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        x_ref = qkvz[:, :qkv_dim].clone()
        x_pdl = qkvz[:, :qkv_dim].clone()
        z_view = qkvz[:, qkv_dim:]
        conv_w = torch.randn(qkv_dim, 4, device="cuda", dtype=torch.bfloat16) * 0.1
        conv_b = torch.randn(qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_ref = torch.randn(32, qkv_dim, 3, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_pdl = cs_ref.clone()
        # Test active slots starting right after _VLLM_PAD_SLOT_ID (0 on older vLLM, 1 on vLLM 0.34+ null_block_id=0).
        first_slot = 1 if _VLLM_PAD_SLOT_ID == 0 else 0
        cs_idx = torch.arange(first_slot, first_slot + batch, device="cuda", dtype=torch.int32)
        if batch > 1:
            cs_idx[-1] = _VLLM_PAD_SLOT_ID
        a = torch.randn(batch, h_v, device="cuda", dtype=torch.bfloat16) * 0.1
        b_t = torch.randn(batch, h_v, device="cuda", dtype=torch.bfloat16) * 0.1
        a_log = torch.randn(h_v, device="cuda", dtype=torch.float32) * 0.1
        dt_bias = torch.randn(h_v, device="cuda", dtype=torch.float32) * 0.1
        ssm_ref = torch.randn(32, h_v, v_dim, k_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        ssm_pdl = ssm_ref.clone()
        norm_w = torch.randn(v_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

        out_rec_ref = torch.zeros(batch, 1, h_v, v_dim, device="cuda", dtype=torch.bfloat16)
        qkv_conv_ref = causal_conv1d_update(x_ref, cs_ref, conv_w, conv_b, activation="silu", conv_state_indices=cs_idx)
        fused_recurrent_gated_delta_rule_packed_decode(
            qkv_conv_ref, a, b_t, a_log, dt_bias, scale, ssm_ref, out_rec_ref, cs_idx, use_qk_l2norm_in_kernel=True
        )
        x_f = out_rec_ref.view(batch, h_v, v_dim).float()
        z_f = z_view.view(batch, h_v, v_dim).float()
        out_ref = (
            (
                x_f
                * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                * norm_w.float()
                * torch.nn.functional.silu(z_f)
            )
            .to(torch.bfloat16)
            .view(batch, z_dim)
        )

        qkv_conv_pdl = torch.empty_like(x_pdl)
        out_rec_pdl = torch.zeros(batch, 1, h_v, v_dim, device="cuda", dtype=torch.bfloat16)
        out_pdl = torch.empty(batch, z_dim, device="cuda", dtype=torch.bfloat16)
        _causal_conv1d_update_pdl_kernel[(batch, triton.cdiv(qkv_dim, 256))](
            x_pdl,
            conv_w,
            conv_b,
            cs_pdl,
            cs_idx,
            qkv_conv_pdl,
            batch,
            dim=qkv_dim,
            stride_x_b=x_pdl.stride(0),
            stride_o_b=qkv_conv_pdl.stride(0),
            stride_cs_seq=cs_pdl.stride(0),
            stride_cs_dim=cs_pdl.stride(1),
            stride_cs_tok=cs_pdl.stride(2),
            stride_w_dim=conv_w.stride(0),
            stride_w_w=conv_w.stride(1),
            stride_indices_seq=cs_idx.stride(0),
            HAS_BIAS=True,
            BLOCK_N=256,
            PAD_SLOT_ID=_VLLM_PAD_SLOT_ID,
            USE_PDL=True,
            num_warps=4,
            launch_pdl=True,
        )
        _fused_recurrent_gdn_pdl_kernel[(v_dim // 32, batch * h_v)](
            qkv_conv_pdl,
            a,
            b_t,
            a_log,
            dt_bias,
            out_rec_pdl,
            ssm_pdl,
            ssm_pdl,
            cs_idx,
            scale,
            stride_mixed_qkv_tok=qkv_conv_pdl.stride(0),
            stride_a_tok=a.stride(0),
            stride_b_tok=b_t.stride(0),
            stride_init_state_token=ssm_pdl.stride(0),
            stride_final_state_token=ssm_pdl.stride(0),
            stride_indices_seq=cs_idx.stride(0),
            H=h_k,
            HV=h_v,
            K=k_dim,
            V=v_dim,
            BK=128,
            BV=32,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=True,
            PAD_SLOT_ID=_VLLM_PAD_SLOT_ID,
            PDL_MODE=1,
            num_warps=4,
            launch_pdl=True,
        )
        fused_gdn_gated_rms_norm_pdl(
            x=out_rec_pdl.view(batch, z_dim),
            z=z_view,
            weight=norm_w,
            out=out_pdl,
            eps=1e-6,
            num_v_heads=h_v,
            head_v_dim=v_dim,
            norm_before_gate=True,
            activation="silu",
        )
        torch.accelerator.synchronize()
        active_n = batch - 1 if batch > 1 else batch
        assert torch.allclose(
            cs_pdl[first_slot : first_slot + active_n], cs_ref[first_slot : first_slot + active_n], atol=1e-3
        )
        assert torch.allclose(
            ssm_pdl[first_slot : first_slot + active_n], ssm_ref[first_slot : first_slot + active_n], atol=2e-3
        )
        assert torch.allclose(out_pdl[:active_n], out_ref[:active_n], atol=1e-2)
        if batch > 1:
            assert torch.equal(out_rec_pdl[-1], torch.zeros_like(out_rec_pdl[-1]))

    # Verify enable_haru_pdl_chains fallback guards (use_replayssm=True, unsupported activation, bad stride).
    from vllm_omni.model_executor.models.haru.gdn_pdl import enable_haru_pdl_chains

    fallback_hits: list[str] = []

    class _FakeLinearAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1d = nn.Conv1d(
                qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, device="cuda", dtype=torch.bfloat16
            )
            self.activation = "silu"
            self.use_replayssm = True
            self.head_k_dim = k_dim
            self.A_log = torch.zeros(h_v, device="cuda", dtype=torch.float32)
            self.dt_bias = torch.zeros(h_v, device="cuda", dtype=torch.float32)
            self.kv_cache = (
                torch.zeros(4, qkv_dim, 3, device="cuda", dtype=torch.bfloat16),
                torch.zeros(4, h_v, v_dim, k_dim, device="cuda", dtype=torch.bfloat16),
            )

        def _forward_core_decode_non_spec(self, *_args: Any) -> None:
            fallback_hits.append("decode")

        def _fused_gdn_gated_rms_norm(self, **kw: Any) -> torch.Tensor:
            fallback_hits.append("norm")
            return kw["out"]

    fake_layer = nn.Module()
    fake_layer.linear_attn = _FakeLinearAttn()
    fake_lm = nn.Module()
    fake_lm.layers = nn.ModuleList([fake_layer])
    enable_haru_pdl_chains(fake_lm)

    class _FakeMeta:
        num_actual_tokens = 1
        non_spec_state_indices_tensor = torch.tensor([1], device="cuda", dtype=torch.int32)

    fake_layer.linear_attn._forward_core_decode_non_spec(
        torch.zeros(1, qkv_dim, device="cuda", dtype=torch.bfloat16),
        torch.zeros(1, h_v, device="cuda", dtype=torch.bfloat16),
        torch.zeros(1, h_v, device="cuda", dtype=torch.bfloat16),
        torch.zeros(1, h_v, v_dim, device="cuda", dtype=torch.bfloat16),
        _FakeMeta(),
    )
    fake_layer.linear_attn._fused_gdn_gated_rms_norm(
        x=dummy,
        z=dummy,
        weight=torch.ones(16, device="cuda", dtype=torch.bfloat16),
        out=dummy,
        activation="gelu",
    )
    assert fallback_hits == ["decode", "norm"]
