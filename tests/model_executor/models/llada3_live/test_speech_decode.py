# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.llada3_live.instruct import select_instruct
from vllm_omni.model_executor.models.llada3_live.speech_decode import (
    SpeechDecoder,
    SpeechStream,
    _pieces,
    _trim,
    rotate_delta,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_token_padding_across_fragments():
    def tokenizer(raw, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[0] * 3 + [11, 12, 13] + [0] * 5]))

    fake = SimpleNamespace(freq=torch.zeros(1), tokenizer=tokenizer, embedding=lambda ids: ids)

    def fragment(n):
        return torch.cat(SpeechDecoder._embed_fragment(fake, "abc", n), dim=1).tolist()[0]

    assert fragment(0) == [11, 12, 13]
    assert fragment(3) == [11, 151671, 12, 13]
    assert fragment(7) == [11, 12, 13]
    with pytest.raises(ValueError, match="4096"):
        fragment(4094)


def test_chinese_boundary_and_instruction():
    assert list(_pieces("你好。世界", 98, True)) == [("你好。", True, 0), ("世界", False, 2)]
    assert list(_pieces("hi!", 120, False)) == [("hi!", False, 120)]
    assert select_instruct(["语速快", "喜悦", "上海话"]) == "吴语"


@pytest.mark.parametrize("layout", ["half", "interleaved"])
def test_compaction_rotates_suffix_only(layout):
    raw = torch.randn(1, 2, 12, 8)
    pos = torch.arange(12)
    key = rotate_delta(raw, pos, layout)
    k, v = _trim([key, raw], 3, 4, layout)
    assert torch.equal(k[:, :, :3], key[:, :, :3])
    assert torch.equal(v, torch.cat((raw[:, :, :3], raw[:, :, -4:]), 2))
    torch.testing.assert_close(k, rotate_delta(v, torch.arange(7), layout))


def test_park_resume_flush_and_isolation():
    fragments = []

    def embed(text, count):
        fragments.append((text, count))
        return [torch.ones(1, 1, 1)]

    def backbone(x, cache):
        # Make EOS the preferred token at every step. It is masked until flush.
        logits = torch.full((1, 1, 3072), -100.0)
        logits[..., 2150] = 100
        logits[..., 8] = 0
        return x, logits, [torch.cat((cache[0], x.unsqueeze(1)), 2)]

    def acoustic(hidden, code, detail, temp, noise, pos, prev, valid, frame, bias, cos, sin, *state):
        assert code.item() == 8
        assert pos.item() == frame.item() + 1
        assert (bias == 0).sum() == pos.item()
        mtp = [torch.cat((k, hidden.unsqueeze(1)), 2) for k in state[:38]]
        return code, hidden, detail, noise[0, 0, :1].expand(1, 1920), *mtp, *state[38:]

    model = SimpleNamespace(
        freq=torch.ones(64),
        codec_bos=torch.zeros(1, 1, 1),
        eos=torch.zeros(1, 1, 1),
        pad=torch.zeros(1, 1, 1),
        _prefix=lambda *_: ([torch.zeros(1, 1, 2, 1)], [torch.zeros(1, 1, 1, 1)] * 38),
        _embed_fragment=embed,
        _backbone=backbone,
        acoustic=acoustic,
        _run=lambda module, *args: module(*args),
    )
    a, b = (SpeechStream(model, "english", "", "test", 43) for _ in range(2))
    a.append("Hello ", False)
    frame = a.step()
    assert a.step() is None and not a.finished and a.frames == 1
    b.append("Hi", False)
    assert torch.equal(b.step(), frame)
    a.append("there", True)
    assert a.step().numel() == 1920
    assert a.step() is None and a.finished
    assert fragments == [("Hello", 0), ("Hi", 0), (" there", 1)]
    assert b.frames == 1 and not b.finished
    assert a.wave[0].data_ptr() != b.wave[0].data_ptr()


def test_worker_prefix_lru_and_isolation():
    from collections import OrderedDict

    def worker():
        return SimpleNamespace(_prefixes=OrderedDict(), _build_prefix=lambda *key: object())

    first, second = worker(), worker()
    prefix = SpeechDecoder._prefix(first, " A ", "english", "")
    assert SpeechDecoder._prefix(first, "a", "english", "") is prefix
    assert SpeechDecoder._prefix(second, "a", "english", "") is not prefix
    assert SpeechDecoder._prefix(first, "a", "chinese", "") is not prefix
    assert SpeechDecoder._prefix(first, "a", "english", "喜悦") is not prefix
    for i in range(6):
        SpeechDecoder._prefix(first, str(i), "english", "")
    assert len(first._prefixes) == 8
    assert SpeechDecoder._prefix(first, "a", "english", "") is not prefix
