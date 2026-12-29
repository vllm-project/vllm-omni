# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Session B cross-toxic-review hardening fixes."""

from __future__ import annotations

import asyncio
import socket

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request, RequestStatus

from vllm_omni.clients.fast_ws import FastAsyncWebSocket, _close_writer
from vllm_omni.core.sched.fast_allocate import install_decode_allocate_fast_path
from vllm_omni.data_entry_keys import _flag_is_truthy
from vllm_omni.entrypoints.duplex.session_attachment import JournalEntry
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.incremental_fbank import _same_float32_bytes
from vllm_omni.utils.device_copy import PinnedHostBuffer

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


def test_pinned_host_buffer_prefers_exact_dtype_and_grows_before_evict(monkeypatch) -> None:
    class _DoneEvent:
        def __init__(self, device=None) -> None:
            self.device = device

        def query(self) -> bool:
            return True

        def record(self, _stream) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _FakeStream:
        def __init__(self, device) -> None:
            self.device = device

    monkeypatch.setattr(torch, "Event", _DoneEvent)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda dev: _FakeStream(dev))
    buf = PinnedHostBuffer(slots=4)
    dev = torch.device("cpu")
    with torch.inference_mode(), buf.stage((8,), torch.int32, dev) as t1:
        assert torch.is_inference_mode_enabled()
        assert not torch.is_inference(t1)
        assert t1.dtype == torch.int32
    with buf.stage((8,), torch.int64, dev) as t2:
        assert t2.dtype == torch.int64
    assert len(buf._ring) == 2
    assert {slot[0].dtype for slot in buf._ring} == {torch.int32, torch.int64}
    with buf.stage((8,), torch.int64, dev) as reused:
        assert reused.data_ptr() == t2.data_ptr()


def test_journal_entry_avoids_duplicate_payload_when_encoded_text_present() -> None:
    payload = {"type": "response.audio.delta", "delta": "AAAA", "big_int": 1 << 80}
    text = '{"type": "response.audio.delta", "delta": "AAAA", "big_int": 1208925819614629174706176}'
    entry = JournalEntry(sequence=1, created_monotonic=0.0, encoded_bytes=len(text), payload=payload, encoded_text=text)
    assert entry._payload is None
    assert entry.payload["big_int"] == 1 << 80


def test_flag_is_truthy_scalar_and_non_scalar() -> None:
    assert _flag_is_truthy(torch.tensor(1)) is True
    assert _flag_is_truthy(torch.tensor(0)) is False
    assert _flag_is_truthy(torch.tensor([1, 1])) is False


@pytest.mark.parametrize("prefix", [b"", b"\x01\x01x", b"\x02\x00\x8a\x00"])
def test_fast_ws_cancel_only_reuses_message_boundaries(prefix: bytes) -> None:
    async def run() -> None:
        sock, peer = socket.socketpair()
        with peer:
            reader, writer = await asyncio.open_connection(sock=sock)
            try:
                ws = FastAsyncWebSocket(reader, writer, max_size=64)
                reader.feed_data(prefix)
                task = asyncio.create_task(ws.recv())
                await asyncio.sleep(0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert writer.is_closing() == bool(prefix)
                if not prefix:
                    reader.feed_data(b"\x81\x02ok")
                    assert await ws.recv() == "ok"
            finally:
                writer.close()
                await writer.wait_closed()

    asyncio.run(run())


def test_fast_ws_close_writer_aborts_on_timeout() -> None:
    aborted = False

    class _FakeTransport:
        def abort(self) -> None:
            nonlocal aborted
            aborted = True

    class _FakeWriter:
        transport = _FakeTransport()

        def close(self) -> None:
            pass

        async def wait_closed(self) -> None:
            raise TimeoutError("FIN timeout")

    asyncio.run(_close_writer(_FakeWriter()))  # type: ignore[arg-type]
    assert aborted is True


def test_fast_ws_write_lock_serializes_concurrent_drains() -> None:
    active_drains = 0
    max_concurrent = 0
    written: list[bytes] = []

    class _FakeWriter:
        def write(self, data: bytes) -> None:
            written.append(data)

        async def drain(self) -> None:
            nonlocal active_drains, max_concurrent
            active_drains += 1
            max_concurrent = max(max_concurrent, active_drains)
            await asyncio.sleep(0.01)
            active_drains -= 1

    async def _run() -> None:
        ws = FastAsyncWebSocket(asyncio.StreamReader(), _FakeWriter(), max_size=1024)  # type: ignore[arg-type]
        await asyncio.gather(ws.send("hello"), ws.send("world"))

    asyncio.run(_run())
    assert max_concurrent == 1
    assert len(written) == 2
