# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Session B cross-toxic-review hardening fixes."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request, RequestStatus

from vllm_omni.core.sched.fast_allocate import install_decode_allocate_fast_path
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.incremental_fbank import _same_float32_bytes

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_fast_allocate_handles_num_decode_step_tokens_and_unknown_kwargs() -> None:
    block = 16
    spec = AttentionSpec(block_size=block, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    config = KVCacheConfig(
        num_blocks=6,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup({"layer0": layer.spec}, layer.manager_config, layer.spec.block_size, layer.spec.dcp_sharded)
        ],
    )
    fallback_calls: list[int] = []

    class _DecodeStepAwareKVCacheManager(KVCacheManager):
        def allocate_slots(
            self,
            request,
            num_new_tokens,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_lookahead_tokens=0,
            num_external_computed_tokens=0,
            delay_cache_blocks=False,
            num_encoder_tokens=0,
            full_sequence_must_fit=False,
            reserved_blocks=0,
            has_scheduled_reqs=True,
            skip_zeroing_group_ids=(),
            num_decode_step_tokens=0,
        ):
            fallback_calls.append(num_decode_step_tokens)
            if num_decode_step_tokens > 0 and full_sequence_must_fit:
                return None
            return super().allocate_slots(
                request,
                num_new_tokens,
                num_new_computed_tokens=num_new_computed_tokens,
                new_computed_blocks=new_computed_blocks,
                num_lookahead_tokens=num_lookahead_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
                delay_cache_blocks=delay_cache_blocks,
                num_encoder_tokens=num_encoder_tokens,
                full_sequence_must_fit=full_sequence_must_fit,
                reserved_blocks=reserved_blocks,
                has_scheduled_reqs=has_scheduled_reqs,
                skip_zeroing_group_ids=skip_zeroing_group_ids,
            )

    mgr = _DecodeStepAwareKVCacheManager(
        config, max_model_len=256, scheduler_block_size=block, hash_block_size=block, enable_caching=False
    )
    req = Request("r1", list(range(block)), SamplingParams(max_tokens=32), None)
    assert mgr.allocate_slots(req, block) is not None
    fallback_calls.clear()
    assert install_decode_allocate_fast_path(mgr) is True
    req.status = RequestStatus.RUNNING
    req.num_computed_tokens = block - 1
    free = mgr.block_pool.get_num_free_blocks()
    # Passing num_decode_step_tokens=1 pushes full_need to 17 > 16, bypassing fast path cleanly.
    res = mgr.allocate_slots(
        req,
        1,
        full_sequence_must_fit=True,
        reserved_blocks=free,
        num_decode_step_tokens=1,
    )
    assert res is None
    assert fallback_calls == [1]
    with pytest.raises(TypeError, match="unknown_option"):
        mgr.allocate_slots(req, 1, unknown_option=True)  # type: ignore[call-arg]


def test_same_float32_bytes_native_memoryview_semantics() -> None:
    a = np.array([0.0, np.nan, 1.5], dtype=np.float32)
    b = np.array([0.0, np.nan, 1.5], dtype=np.float32)
    neg_zero = np.array([-0.0, np.nan, 1.5], dtype=np.float32)
    assert _same_float32_bytes(a, b) is True
    assert _same_float32_bytes(a, neg_zero) is False
    assert _same_float32_bytes(a[::2], b[::2]) is True


def test_stage0_ref_audio_cache_honors_explicit_false_and_bundled_only_default(monkeypatch) -> None:
    """Verify duplex_cache_ref_audio=False disables all caching, and omitted default caches bundled refs only."""
    import base64
    from types import SimpleNamespace

    import numpy as np

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45Stage0SessionState
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import OPTIONS_KEY
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    pcm = np.linspace(-0.2, 0.2, 320, dtype=np.float32)
    b64 = base64.b64encode(pcm.tobytes()).decode("ascii")

    def _run_two_sessions(cfg_cache_ref: bool | None, *, bundled: bool) -> int:
        rt = MiniCPMO55Stage0DuplexRuntime.__new__(MiniCPMO55Stage0DuplexRuntime)
        rt.thinker = SimpleNamespace(
            get_audio_embedding=lambda *a, **k: torch.ones((2, 4)),
            parameters=lambda: iter([torch.zeros(1)]),
        )
        rt.stage_model = rt.thinker
        rt.processor = SimpleNamespace(process_audio=lambda *a, **k: {})
        rt.slot_ids = None
        rt._cache_default_reference = cfg_cache_ref is not False
        rt._cache_ref_audio = cfg_cache_ref is True
        rt._last_ref = None
        rt._last_ref_raw_key = None
        rt._ref_raw_embed_cache = {}
        rt._session_context_cache = {}
        rt._context_embedding_signature = None
        rt.unit_token_id = 1
        rt.audio_start_token_id = 2
        rt.audio_end_token_id = 3

        encode_calls = 0

        def _fake_encode(ref_audio, *, state=None):
            nonlocal encode_calls
            encode_calls += 1
            return torch.ones((2, 4))

        monkeypatch.setattr(rt, "_stage_runtime_ready", lambda: True)
        monkeypatch.setattr(rt, "_require_special_token_ids", lambda: None)
        monkeypatch.setattr(rt, "_token_embedding_signature", lambda: ("sig",))
        monkeypatch.setattr(rt, "_reference_is_stateless", lambda: True)
        monkeypatch.setattr(rt, "_encode_text_cached", lambda text: [10] if text else [])
        monkeypatch.setattr(rt, "_embed_tokens_batch", lambda ids: [torch.zeros((1, 4)) for _ in ids])
        monkeypatch.setattr(rt, "_stage_ref_audio_embeddings", _fake_encode)
        monkeypatch.setattr(rt, "_vision_embedding_placeholder_token_id", lambda: 9)
        monkeypatch.setattr(rt, "_required_token_id", lambda name: 1)

        runtime_cfg = {
            "ref_audio_data": b64,
            "ref_audio_format": "pcm_f32le",
            "duplex_default_reference": bundled,
            OPTIONS_KEY: {"slot_protocol": False},
        }
        for sid in ("s1", "s2"):
            state = _MiniCPMO45Stage0SessionState(session_id=sid)
            rt._prepare_session_context(state, {}, runtime_config=runtime_cfg)
        return encode_calls

    assert _run_two_sessions(False, bundled=True) == 2
    assert _run_two_sessions(False, bundled=False) == 2
    assert _run_two_sessions(None, bundled=False) == 2
    assert _run_two_sessions(None, bundled=True) == 1
    assert _run_two_sessions(True, bundled=False) == 1
