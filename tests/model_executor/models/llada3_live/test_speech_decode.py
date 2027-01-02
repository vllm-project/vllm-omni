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
    step_batch,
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

    batches = []

    def backbone(x, mask, cos, sin, *cache):
        # Make EOS the preferred token at every step. It is masked until flush.
        batches.append(len(x))
        logits = torch.full((len(x), 1, 3072), -100.0)
        logits[..., 2150] = 100
        logits[..., 8] = 0
        return x, logits, *(torch.cat((k, x.unsqueeze(1)), 2) for k in cache)

    def acoustic(hidden, code, detail, temp, noise, pos, prev, valid, frame, bias, cos, sin, *state):
        assert (code == 8).all()
        assert (pos == frame + 1).all()
        assert (bias == 0).sum() == pos.sum()
        mtp = [torch.cat((k, hidden.unsqueeze(1)), 2) for k in state[:38]]
        return code, hidden, detail, noise[:, 0, :1].expand(-1, 1920), *mtp, *state[38:]

    model = SimpleNamespace(
        freq=torch.ones(64),
        codec_bos=torch.zeros(1, 1, 1),
        eos=torch.zeros(1, 1, 1),
        pad=torch.zeros(1, 1, 1),
        _prefix=lambda *_: ([torch.zeros(1, 1, 2, 1)] * 56, [torch.zeros(1, 1, 1, 1)] * 38),
        _embed_fragment=embed,
        _backbone_args=lambda x, cache: SpeechDecoder._backbone_args(model, x, cache),
        backbone=backbone,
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

    # Different histories, a parked row, a finished row and a fifth stream
    # that overflows the graph bucket. Compare RNG progression with serial.
    fresh = [SpeechStream(model, "english", "", "test", 43) for _ in range(3)]
    b.append("again", True)
    fresh[0].append("one", False)
    fresh[2].append("two", False)
    batches.clear()
    out = step_batch([fresh[0], a, b, fresh[1], fresh[2]])
    assert batches == [2, 1]
    assert out[1] is out[3] is None
    assert torch.equal(out[0], frame) and torch.equal(out[4], frame)
    assert b.frames == 2 and b.cache[0].size(2) == 4
    assert fresh[0].cache[0].size(2) == 3
    fresh[0].append("more", False)
    other, resumed = step_batch([b, fresh[0]])
    assert other is None and b.finished
    assert torch.equal(resumed, out[2])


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


@pytest.mark.parametrize("codec", [True, False])
def test_ragged_cache_pack_and_scatter(codec):
    from vllm_omni.model_executor.models.llada3_live.speech_decode import _run_rows

    first, count, output = (4, 56, 2) if codec else (12, 38, 4)
    lengths = [5, 2, 4]
    rows = []
    for i, n in enumerate(lengths):
        row = [torch.tensor([[i]])] * first
        if codec:
            row[1] = torch.zeros(1, 1, 1, n + 1)
            row[1][..., 0] = -1e4
        else:
            row[6] = torch.arange(n)[None]
            row[7] = torch.ones(1, n, dtype=torch.bool)
        rows.append(row + [torch.full((1, 1, n, 1), i + 1)] * count)

    def run(module, *args):
        for i, n in enumerate(lengths):
            if codec:
                assert (args[1][i] == 0).sum() == n
            else:
                assert args[7][i].sum() == n
                assert args[6][i, -n:].tolist() == list(range(n))
        kv = [torch.cat((x, x[:, :, -1:]), 2) for x in args[first:]]
        return *([args[0]] * output), *kv

    model = SimpleNamespace(backbone=object(), _run=run)
    results = _run_rows(model, model.backbone if codec else object(), rows)
    for i, result in enumerate(results):
        assert result[0].item() == i
        for cache in result[output:]:
            assert cache.shape == (1, 1, lengths[i] + 1, 1)
            assert (cache == i + 1).all()
