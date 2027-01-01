# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for 2D SGEMM/ring prewarm, slot embed cache, and contiguous view copies."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.incremental_fbank import (
    _try_stack_contiguous_views,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import StreamingAudioGraphEncoder
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_try_stack_contiguous_views_contracts() -> None:
    base = torch.arange(24, dtype=torch.float32).view(4, 2, 3)
    stacked = _try_stack_contiguous_views([base[i] for i in range(4)])
    assert stacked is not None and torch.equal(stacked, base)
    assert stacked.data_ptr() == base.data_ptr()

    raw = torch.arange(48, dtype=torch.float32).view(2, 4, 6).transpose(0, 1)  # (4, 2, 6)
    slices = [raw[i, :, 1:4] for i in range(4)]
    stacked_s = _try_stack_contiguous_views(slices)
    assert stacked_s is not None and torch.equal(stacked_s, torch.stack(slices, dim=0))

    assert _try_stack_contiguous_views([base[0], base[2], base[1]]) is None
    assert _try_stack_contiguous_views([base[3], base[2]]) is None
    assert _try_stack_contiguous_views([base[0], base[1].clone()]) is None
    assert _try_stack_contiguous_views([base[0]]) is None
    assert _try_stack_contiguous_views([base[0], base[1, :1]]) is None
    assert _try_stack_contiguous_views([base[0, :0], base[1, :0]]) is None
    z = torch.complex(base, base + 1)
    assert _try_stack_contiguous_views([z[0], z[1].conj()]) is None
    real = _try_stack_contiguous_views([z[1].real, z[2].real])
    assert real is not None and real.dtype == base.dtype and torch.equal(real, base[1:3])
    with torch.inference_mode():
        parent = base.clone()
        rows = _try_stack_contiguous_views([parent[1], parent[2]])
        assert rows is not None and rows.data_ptr() == parent[1].data_ptr()
        assert torch.equal(rows, base[1:3])


@pytest.mark.cpu
def test_materialize_deferred_prefill_embeds_contiguous_skips_foreach(monkeypatch) -> None:
    parent_a = torch.arange(32, dtype=torch.float32).view(4, 2, 4)
    parent_b = torch.arange(100, 148, dtype=torch.float32).view(4, 3, 4)
    const = torch.full((1, 4), 7.0, dtype=torch.float32)

    results = [
        {
            "_deferred_embed_parts": [const, parent_a[i], parent_b[i]],
            "_deferred_state": None,
            "_deferred_identity": None,
        }
        for i in range(4)
    ]

    def fail_foreach(*_args, **_kwargs):
        raise AssertionError("contiguous parent slices must not fall back to torch._foreach_copy_")

    monkeypatch.setattr(torch, "_foreach_copy_", fail_foreach)
    MiniCPMO45Stage0DuplexRuntime._materialize_deferred_prefill_embeds(results)
    for i, res in enumerate(results):
        expected = torch.cat([const, parent_a[i], parent_b[i]], dim=0)
        assert torch.equal(res["inputs_embeds"], expected)


@pytest.mark.cpu
def test_configure_streaming_processor_skips_discarded_mel_clone() -> None:
    class _FakeAudioProc:
        def __init__(self) -> None:
            self.mel_filters = np.ones((201, 80), dtype=np.float32)

    class _SentinelMel:
        def __deepcopy__(self, _memo):
            raise AssertionError("shared _streaming_mel_processor should not be cloned before set_streaming_mode")

    class MiniCPMOProcessor:
        def __init__(self) -> None:
            self.audio_processor = _FakeAudioProc()
            self._streaming_mel_processor: Any = _SentinelMel()
            self.reset_calls = 0

        def set_streaming_mode(self, **_kwargs) -> None:
            self._streaming_mel_processor = SimpleNamespace(fe=self.audio_processor)

        def reset_streaming(self) -> None:
            self.reset_calls += 1

    rt = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    rt.processor = MiniCPMOProcessor()
    rt._incremental_fbank = False
    rt._colocated_npu_duplex = False
    rt._stage_param = lambda _name, default: default
    st = SimpleNamespace(streaming_processor=None)
    configured = rt._configure_streaming_processor(st)
    assert configured is st.streaming_processor
    assert configured.reset_calls == 1
    assert configured._streaming_mel_processor.fe is configured.audio_processor
    assert configured.audio_processor is not rt.processor.audio_processor

    class InPlaceProcessor(MiniCPMOProcessor):
        def set_streaming_mode(self, **_kwargs) -> None:
            self._streaming_mel_processor.history.append(1)

    rt.processor = InPlaceProcessor()
    shared = SimpleNamespace(fe=rt.processor.audio_processor, history=[])
    rt.processor._streaming_mel_processor = shared
    for _ in range(2):
        configured = rt._configure_streaming_processor(SimpleNamespace(streaming_processor=None))
        assert configured._streaming_mel_processor.history == [1]
        assert configured._streaming_mel_processor.fe is configured.audio_processor
    assert shared.history == []


@pytest.mark.cpu
def test_slot_target_does_not_seed_model_device_key() -> None:
    rt = MiniCPMO55Stage0DuplexRuntime.__new__(MiniCPMO55Stage0DuplexRuntime)
    rt._batch_embed_cache_verified = True
    rt._model_device = lambda: torch.device("cpu")
    model_row = torch.ones(1, 4)
    rt._special_token_embed_cache = {(7, "cpu"): model_row, (7, "meta"): torch.empty_like(model_row, device="meta")}
    assert rt._cached_slot_embed(7, torch.empty(1, 4, device="meta")).is_meta
    assert rt._embed_token(7) is model_row


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_stage_mel_contiguous_cuda_skips_foreach(monkeypatch) -> None:
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    enc = StreamingAudioGraphEncoder.__new__(StreamingAudioGraphEncoder)
    enc.device = dev
    enc.dtype = torch.bfloat16
    enc.chunk0_frames = 103
    enc._mel = torch.zeros((4, 80, 100), dtype=torch.bfloat16, device=dev)

    src_parent = torch.randn((4, 80, 100), dtype=torch.bfloat16, device=dev)
    mel_dst = torch.zeros((4, 80, 100), dtype=torch.bfloat16, device=dev)

    def fail_foreach(*_args, **_kwargs):
        raise AssertionError("contiguous CUDA mel slices must not call torch._foreach_copy_")

    monkeypatch.setattr(torch, "_foreach_copy_", fail_foreach)
    enc._stage_mel(mel_dst, [src_parent[i : i + 1] for i in range(4)])
    torch.cuda.current_stream(dev).synchronize()
    assert torch.equal(mel_dst, src_parent)

    enc._stage_mel(mel_dst, [mel_dst[i] for i in range(1, 4)])
    assert torch.equal(mel_dst[:3], src_parent[1:])
