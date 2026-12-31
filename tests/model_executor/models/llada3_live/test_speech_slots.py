# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import os
from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.llada3_live.speech_slots import SlotBatch

pytestmark = [pytest.mark.core_model]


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
@torch.inference_mode()
def test_acoustic_slot_replay():
    from vllm_omni.model_executor.models.llada3_live.speech_decode import SpeechDecoder, step_batch
    from vllm_omni.model_executor.models.llada3_live.speech_slots import SpeechSlots

    model = SpeechDecoder(Path(os.environ["LLADA_LIVE_SPEECH_ROOT"]) / "talker", "cuda")
    pool = SpeechSlots(model.freq, 2)
    pool.capture(model)
    gen = torch.Generator(device=model.freq.device).manual_seed(42)
    for repeat in range(2):
        for state in (pool.mtp, pool.wave, *pool.history):
            state.fill_(torch.nan)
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
            torch.testing.assert_close(outputs[3], expected[3], atol=0.002, rtol=0)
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
    for state in (pool.codec, pool.mtp, pool.wave, *pool.history):
        state.fill_(torch.nan)
    torch.testing.assert_close(conversation(), expected, atol=0, rtol=0)
