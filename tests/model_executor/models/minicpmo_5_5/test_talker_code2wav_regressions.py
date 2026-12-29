# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Session A joint Toxic Review fixes (SHM, Stage 1, Stage 2)."""

from __future__ import annotations

import gc
import os
import tempfile
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors.shm_connector import (
    _VERIFIED_F32_DIGEST_LOCK,
    PermanentTransferError,
    SharedMemoryConnector,
    lookup_verified_f32_digest,
    register_verified_f32_digest,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import _u8_bytes_equal
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
    _STOP_INDEX_CACHE,
    _STOP_INDEX_CACHE_MAX,
    _stop_index_tensor,
)
from vllm_omni.model_executor.stage_input_processors import minicpmo_5_5 as proc55
from vllm_omni.utils.seeded_exponential import fill_exponential_steps

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_minicpmo55_tts2code2wav_exports_update_streaming_prompt_for_condition() -> None:
    """Ensure Stage 1->2 streaming prompt update hook is exposed on tts2code2wav."""
    assert hasattr(proc55.tts2code2wav, "update_streaming_prompt_for_condition")
    assert (
        proc55.tts2code2wav.update_streaming_prompt_for_condition
        is proc55.tts2code2wav_async_chunk.update_streaming_prompt_for_condition
    )


@pytest.mark.cpu
def test_shm_verified_f32_digest_detects_mid_tensor_mutation_and_rlock_evicts() -> None:
    """Full byte-for-byte memcmp must catch stealth mid-tensor writes even without _version bump."""
    t = torch.arange(4096, dtype=torch.float32)
    digest = b"\xaa" * 32
    register_verified_f32_digest(t, digest)
    assert lookup_verified_f32_digest(t) == digest

    # Mutate via NumPy view at index 1000 (between prefix and midpoint, without bumping _version).
    t.numpy()[1000] = -999.5
    assert lookup_verified_f32_digest(t) is None

    # Re-registering and dropping reference under RLock must not deadlock on GC.
    temp = torch.ones(128, dtype=torch.float32)
    register_verified_f32_digest(temp, b"\xbb" * 32)
    with _VERIFIED_F32_DIGEST_LOCK:
        del temp
        gc.collect()


@pytest.mark.cpu
def test_shm_resolve_ref_blob_rejects_bool_numel_and_corrupt_atomic_raises() -> None:
    """SHM ref blobs must reject bool numel and corrupt unlinked atomic payloads must raise."""
    with tempfile.TemporaryDirectory() as tmpdir:
        conn = SharedMemoryConnector({})
        conn._atomic_dir = tmpdir
        try:
            ref = {conn._SHM_BLOB_MARKER: "a" * 64, "kind": "f32_1d", "numel": True}
            with pytest.raises(ValueError, match="Invalid SHM blob metadata"):
                conn._resolve_ref_blob({"codes": {"ref": ref}})

            conn.shm_directory = tmpdir
            bad_key = "corrupt_key"
            bad_path = os.path.join(tmpdir, conn._shm_name(bad_key))
            os.makedirs(os.path.dirname(bad_path), exist_ok=True)
            with open(bad_path, "wb") as f:
                f.write(b"not-valid-serialized-payload")
            with pytest.raises(PermanentTransferError):
                conn._consume_atomic(bad_key)
            assert not os.path.exists(bad_path)
        finally:
            conn.close()
            assert len(conn._published_blobs) == 0


@pytest.mark.cpu
def test_serialization_writable_ndarray_and_datetime64() -> None:
    """Deserialized ndarrays must remain writable and datetime64 must round-trip cleanly."""
    arr = np.arange(16, dtype=np.float32)
    raw = OmniSerializer.serialize(arr)
    decoded = OmniSerializer.deserialize(raw)
    assert decoded.flags.writeable
    decoded[0] = 42.0
    assert decoded[0] == 42.0

    dt = np.array(["2026-12-29", "2026-12-30"], dtype="datetime64[D]")
    dt_raw = OmniSerializer.serialize(dt)
    dt_decoded = OmniSerializer.deserialize(dt_raw)
    assert np.array_equal(dt_decoded, dt)


@pytest.mark.cpu
def test_seeded_exponential_cpu_fallback_and_zero_numel() -> None:
    """fill_exponential_steps must safely handle CPU tensors and zero-numel tensors."""
    gens = [torch.Generator(device="cpu").manual_seed(123 + i) for i in range(3)]
    out = torch.empty((2, 3, 4), dtype=torch.float32, device="cpu")
    fill_exponential_steps(out, tuple(gens))
    assert torch.isfinite(out).all()
    assert (out > 0).all()

    empty = torch.empty((2, 3, 0), dtype=torch.float32, device="cpu")
    fill_exponential_steps(empty, tuple(gens))
    assert empty.numel() == 0


@pytest.mark.cpu
def test_u8_bytes_equal_native_memoryview_detects_single_byte_diff() -> None:
    """_u8_bytes_equal uses CPython memoryview C memcmp and detects single-byte diffs."""
    a = np.arange(4096, dtype=np.uint8)
    b = a.copy()
    assert _u8_bytes_equal(a, b) is True
    b[2047] ^= 1
    assert _u8_bytes_equal(a, b) is False


@pytest.mark.cpu
def test_stop_index_cache_is_bounded_lru_and_non_inference() -> None:
    """_STOP_INDEX_CACHE must cap size at _STOP_INDEX_CACHE_MAX and store non-inference tensors."""
    assert isinstance(_STOP_INDEX_CACHE, OrderedDict)
    saved = list(_STOP_INDEX_CACHE.items())
    try:
        _STOP_INDEX_CACHE.clear()
        with torch.inference_mode():
            for i in range(_STOP_INDEX_CACHE_MAX + 20):
                t = _stop_index_tensor((i, i + 1), torch.device("cpu"))
                assert not t.is_inference()
        assert len(_STOP_INDEX_CACHE) == _STOP_INDEX_CACHE_MAX
    finally:
        _STOP_INDEX_CACHE.clear()
        _STOP_INDEX_CACHE.update(saved)


@pytest.mark.cpu
def test_dit_fused_short_att_cache_raises_value_error() -> None:
    """blocks_forward_chunk_fused must reject att_cache shorter than len(blocks)."""
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.dit_fused import blocks_forward_chunk_fused

    fake_block = SimpleNamespace(
        attn=SimpleNamespace(num_heads=2, head_dim=8),
        norm1=SimpleNamespace(eps=1e-5),
        conv_block=SimpleNamespace(conv1=SimpleNamespace(kernel_size=(3,), dilation=(1,))),
    )
    fake_estimator = SimpleNamespace(
        in_proj=lambda t: t,
        blocks=[fake_block, fake_block],
    )
    x = torch.zeros((2, 16, 4), dtype=torch.float32)
    time_emb = torch.zeros((2, 16), dtype=torch.float32)
    cnn_cache = torch.zeros((2, 2, 16, 2), dtype=torch.float32)
    cnn_buf = torch.zeros_like(cnn_cache)
    att_buf = torch.zeros((2, 2, 2, 2, 8, 8), dtype=torch.float32)
    mod = torch.zeros((2, 9, 1, 1, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="att_cache"):
        blocks_forward_chunk_fused(
            fake_estimator,
            x,
            time_emb,
            None,
            cnn_cache,
            [None],  # shorter than depth=2
            cnn_buf,
            att_buf,
            [4],
            modulation=mod,
        )


@pytest.mark.cpu
def test_graph_wrapper_disable_syncs_streams_and_resets_graphs() -> None:
    """_F0PredictorGraphWrapper and _FastBvSourceGraphWrapper _disable must sync and reset."""
    from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import (
        _F0PredictorGraphWrapper,
        _FastBvSourceGraphWrapper,
    )

    for wrapper in (_F0PredictorGraphWrapper(lambda x, finalize=False: x), _FastBvSourceGraphWrapper()):
        s_primary, s_side = Mock(), Mock()
        g = Mock()
        wrapper._streams[0] = (s_primary, s_side)
        wrapper._graphs[("k",)] = (g, None, None)
        wrapper._disable()
        s_primary.synchronize.assert_called_once()
        s_side.synchronize.assert_called_once()
        g.reset.assert_called_once()
        assert len(wrapper._graphs) == 0
        assert len(wrapper._streams) == 0
