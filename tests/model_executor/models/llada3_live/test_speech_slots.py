# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.llada3_live import speech_decode
from vllm_omni.model_executor.models.llada3_live.speech_slots import SlotBatch

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_slotted_frame_uses_all_captured_rows(monkeypatch):
    streams = [SimpleNamespace(slot=i) for i in reversed(range(8))]
    run = Mock(return_value=list(range(8)))
    monkeypatch.setattr(speech_decode, "_step_group", run)
    assert speech_decode.step_batch(streams) == list(range(8))
    run.assert_called_once_with(streams)


def check_attention(device, dtype, ring, sentinel):
    heads, dim, width = (16, 64, 72) if ring else (8, 128, 497)
    state = torch.full((2, 3, width, heads, dim), torch.nan, device=device, dtype=dtype)
    start = int(sentinel)
    histories = [[], [], []]
    for rows, positions in [([2, 0], [0, 71]), ([0, 2], [72, 1]), ([0], [73]), ([1, 2], [0, 2])]:
        slots = torch.tensor(rows, device=device)
        pos = torch.tensor(positions, device=device) + start
        batch = SlotBatch(state, slots, pos, ring=ring, sentinel=sentinel)
        q = torch.randn(len(rows), 16, 1, dim, device=device, dtype=dtype)
        kv = torch.randn(2, len(rows), heads, 1, dim, device=device, dtype=dtype)
        expected = []
        for i, (slot, past) in enumerate(zip(rows, positions, strict=True)):
            if not histories[slot] and past:
                prefix = torch.randn(2, past, heads, dim, device=device, dtype=dtype)
                state[:, slot, start : start + past].copy_(prefix)
                histories[slot].extend(prefix.unbind(1))
            histories[slot].append(kv[:, i, :, 0])
            k, v = torch.stack(histories[slot][-width:], 2).repeat_interleave(16 // heads, 1)
            prob = (q[i].float() @ k.float().transpose(1, 2) * dim**-0.5).softmax(-1)
            expected.append((prob.to(dtype).float() @ v.float()).reshape(1, -1))
        out = batch.attention(q, *kv)
        tol = 0.016 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(out.float(), torch.stack(expected), rtol=tol, atol=tol)


@pytest.mark.cpu
@pytest.mark.parametrize("ring,sentinel", [(True, False), (False, True), (False, False)])
def test_ragged_slots(ring, sentinel):
    check_attention("cpu", torch.float32, ring, sentinel)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ring,sentinel", [(True, False), (False, True), (False, False)])
def test_ragged_slot_kernels(dtype, ring, sentinel):
    check_attention("cuda", dtype, ring, sentinel)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not os.getenv("LLADA_LIVE_SPEECH_ROOT"), reason="Requires local Talker checkpoint")
@pytest.mark.parametrize("fused", [False, True])
@torch.inference_mode()
def test_acoustic_slot_replay(fused):
    # cuDNN defaults to TF32 for Conv1d, while the folded path uses FP32
    # GEMMs. Compare both implementations in IEEE FP32, including capture.
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        _check_acoustic_slot_replay(fused)


def _check_acoustic_slot_replay(fused):
    from vllm_omni.model_executor.models.llada3_live.speech_decode import SpeechDecoder, step_batch
    from vllm_omni.model_executor.models.llada3_live.speech_slots import SpeechSlots
    from vllm_omni.model_executor.models.llada3_live.speech_weights import Checkpoint

    path = Path(os.environ["LLADA_LIVE_SPEECH_ROOT"]) / "talker"
    model = SpeechDecoder(path, "cuda")
    wave = Checkpoint(path).streaming_wave(model.freq.device, 2) if fused else None
    pool = SpeechSlots(model.freq, 2, fused_mtp=fused, streaming_wave=wave)

    def poison():
        pool.codec.fill_(torch.nan)
        pool.mtp.fill_(torch.nan)
        if wave is None:
            for state in (pool.wave, *pool.history):
                state.fill_(torch.nan)
        else:
            for slot in range(pool.count):
                for state in wave._slot_state(slot):
                    if state.is_floating_point():
                        state.fill_(torch.nan)

    pool.capture(model)
    gen = torch.Generator(device=model.freq.device).manual_seed(42)
    for repeat in range(2):
        poison()
        model.slots = None
        ref = model.begin("chinese")
        model.slots = pool
        stream = model.begin("chinese")
        assert stream.slot == 0
        for frame in range(76):
            # Supply identical hidden states, codes and top-50 uniforms. Advance
            # MTP and wave history across the 72-frame ring boundary.
            hidden = torch.randn(1, 1, 2048, device=model.freq.device, generator=gen)
            code = torch.randint(2048, (1, 1), device=hidden.device, generator=gen)
            noise = hidden.new_empty((1, 15, 50)).uniform_(1e-6, 1 - 1e-6, generator=stream.generator)
            args = ref._acoustic_args(hidden, code)
            expected = model.acoustic(*args)
            inputs = (
                hidden,
                code,
                ref.detail,
                noise,
                code.new_tensor([stream.slot]),
                code.new_tensor([ref.mtp[0].size(2)]),
                code.new_tensor([frame]),
                model.freq,
            )
            outputs = (
                pool.run(pool.acoustic, model.acoustic, inputs) if repeat else pool.acoustic(model.acoustic, *inputs)
            )
            for actual, target in zip(outputs[:3], expected[:3], strict=True):
                torch.testing.assert_close(actual, target, atol=0, rtol=0)
            torch.testing.assert_close(outputs[3], expected[3], atol=1e-4, rtol=0)
            ref._accept(expected)
        del stream

    # Two active rows with different conditioning and frame positions. Replay
    # after slot reuse to catch stale history, including the split EOS path.
    def conversation():
        a = model.begin("english", seed=43)
        b = model.begin("chinese", "喜悦", seed=81)
        assert (a.slot, b.slot) == (0, 1)
        a.append("Hello", False)
        frames = [a.step()]
        b.append("你好。", True)
        a.append(" world.", True)
        for i in range(128):
            rows = [a, b] if i % 2 else [b, a]
            frames.extend(x for x in step_batch(rows) if x is not None)
            if a.finished and b.finished:
                break
        assert a.finished and b.finished
        return torch.stack(frames)

    expected = conversation()
    poison()
    torch.testing.assert_close(conversation(), expected, atol=0, rtol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="CUDA required")
@torch.inference_mode()
def test_temporal_qkv_gate_ragged():
    from vllm_omni.model_executor.models.llada3_live.speech_kernels import _gqa, _temporal_qkv
    from vllm_omni.model_executor.models.llada3_live.speech_layers import temporal_rotate

    gen = torch.Generator(device="cuda").manual_seed(18)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    proj = rand(2, 6144)
    slots = torch.tensor([2, 0], device="cuda")
    pos = torch.tensor([65, 0], device="cuda")
    state = rand(2, 3, 70, 8, 128)
    state[:, 1].fill_(torch.nan)
    state[:, 2, 65:].fill_(torch.nan)
    state[:, 0].fill_(torch.nan)
    qw, kw, angle = rand(128), rand(128), rand(2, 1, 1, 64)
    cos, sin = angle.cos(), angle.sin()
    q = proj.new_empty((2, 2048))
    _temporal_qkv[(2, 24)](proj, qw, kw, cos, sin, slots, pos, q, *state, 70, num_warps=1)
    actual = torch.empty_like(q)
    _gqa[(2, 16)](q, *state, actual, slots, pos, 70, 0, proj)
    query, key, value, gate = proj.split([2048, 1024, 1024, 2048], -1)

    def rotate(x, w):
        x = x.reshape(2, -1, 1, 128)
        x = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w
        return temporal_rotate(x, cos, sin)

    torch.testing.assert_close(state[0, slots, pos], rotate(key, kw).squeeze(2), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(state[1, slots, pos], value.view(2, 8, 128), atol=0, rtol=0)
    assert state[:, 1].isnan().all()
    for row, (slot, n) in enumerate([(2, 66), (0, 1)]):
        k, v = state[:, slot, :n].transpose(1, 2).repeat_interleave(2, dim=1)
        scores = rotate(query, qw)[row] @ k.transpose(-1, -2) * 128**-0.5
        expected = (scores.softmax(-1) @ v).flatten() * gate[row].sigmoid()
        torch.testing.assert_close(actual[row], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu
def test_paged_codec_compaction_and_slot_isolation():
    from vllm_omni.model_executor.models.llada3_live.speech_decode import _trim
    from vllm_omni.model_executor.models.llada3_live.speech_slots import SpeechSlots

    pool = object.__new__(SpeechSlots)
    pool.paged = True
    pool.codec = torch.full((2, 3, 130, 2, 256), torch.nan, dtype=torch.bfloat16)
    pool.mtp = torch.zeros((4, 3, 8, 2, 128))
    prefix = [torch.randn(1, 2, 129, 128, dtype=torch.bfloat16) for _ in range(4)]
    mtp = [torch.randn(1, 2, 4, 128) for _ in range(4)]
    pool.install(2, prefix, mtp)
    views = pool.view(pool.codec, 2, 129)
    for actual, expected in zip(views, prefix, strict=True):
        assert torch.equal(actual, expected)
    trimmed = _trim(views, 17, 64, "half")
    pool.install(2, trimmed, mtp)
    for actual, expected in zip(pool.view(pool.codec, 2, 81), trimmed, strict=True):
        assert torch.equal(actual, expected)
    assert pool.codec[:, :2].isnan().all()
    assert pool.codec[:, 2, 129:].isnan().all()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not os.getenv("LLADA_LIVE_SPEECH_ROOT"), reason="Requires local Talker checkpoint")
@torch.inference_mode()
def test_paged_codec_ragged_decode(tmp_path):
    from transformers import Qwen3Config
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models.qwen3 import Qwen3Model

    from vllm_omni.model_executor.models.llada3_live.speech_decode import SpeechDecoder
    from vllm_omni.model_executor.models.llada3_live.speech_slots import SpeechSlots
    from vllm_omni.model_executor.models.llada3_live.speech_weights import Checkpoint

    path = Path(os.environ["LLADA_LIVE_SPEECH_ROOT"]) / "talker"
    Qwen3Config(**Checkpoint(path).talker, architectures=["Qwen3ForCausalLM"]).save_pretrained(tmp_path)
    cfg = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=4096,
        max_num_seqs=2,
        dtype="bfloat16",
    ).create_engine_config()
    with set_current_vllm_config(cfg):
        owned = not parallel_state.model_parallel_is_initialized()
        if owned:
            parallel_state.init_distributed_environment(1, 0, (tmp_path / "init").as_uri(), 0)
            parallel_state.initialize_model_parallel(1, 1)
        try:
            model = SpeechDecoder(path, "cuda", codec_config=cfg)
            codec = model.backbone
            assert isinstance(codec.model, Qwen3Model)
            assert codec.names and set(codec.names).isdisjoint(cfg.compilation_config.static_forward_context)
            pool = SpeechSlots(model.freq, 2, paged=codec)
            assert pool.codec.dtype == torch.bfloat16
            pool.codec.fill_(torch.nan)
            x = model.header_llada_female_english.repeat(1, 10, 1)
            expected = []
            for slot, n in [(1, 64), (0, 7)]:
                _, cache = codec.prefill(x[:, :n])
                # A second prefill must not modify this cached header.
                ref, _ = codec.prefill(x[:, : n + 1])
                pool.install(slot, cache, [model.freq.new_zeros((1, 8, 1, 128))] * 38)
                expected.append(ref[0, -1])
            rows = torch.tensor([1, 0], device=x.device)
            lengths = torch.tensor([65, 8], device=x.device)
            hidden, _ = codec(x[0, [64, 7]][:, None], rows, lengths)
            similarity = torch.nn.functional.cosine_similarity(hidden[:, 0], torch.stack(expected))
            assert (similarity > 0.999).all()
            assert pool.codec[:, 0, 9:].isnan().all()
            assert pool.codec[:, 1, 66:].isnan().all()
            codec.unbind()
            assert all(layer.self_attn.attn.kv_cache.numel() == 0 for layer in codec.model.layers)
        finally:
            if owned:
                parallel_state.destroy_model_parallel()
                parallel_state.destroy_distributed_environment()
