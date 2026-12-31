# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compact KV frames between Python and optional Rust SHM peers."""

import importlib
import importlib.util
import uuid
from contextlib import ExitStack, closing, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVCacheTransferData,
    KVPrefetchConsumeError,
    OmniKVCacheConfig,
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.utils.kv_utils import KVTPTopology

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.cache]


@pytest.fixture(autouse=True)
def native():
    if importlib.util.find_spec("_omni_connector") is None:
        pytest.skip("requires the optional Rust SHM extension")
    return importlib.import_module("_omni_connector")


@contextmanager
def _pair(send="rust", recv="rust", *, atomic=False, to_tp=1):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:

        def endpoint(stage, backend):
            cfg = OmniKVCacheConfig(
                connector_config={
                    "type": "SharedMemoryConnector",
                    "wakeup_scope": scope,
                    "shm_backend": backend,
                    "atomic_chunk_shm": atomic,
                },
                stage_id=stage,
                from_stage="0",
                to_stage="1",
                to_tp=to_tp,
                need_send_cache=stage == 0,
                need_recv_cache=stage == 1,
                recv_timeout=0,
            )
            mgr = OmniKVTransferManager(cfg)
            stack.callback(mgr.close)
            assert mgr.connector is not None
            return mgr

        yield endpoint(0, send), endpoint(1, recv), scope


def _data(rid):
    t = torch.arange(3 * 4 * 4, dtype=torch.bfloat16).reshape(3, 4, 4)[:, 1:-1]
    assert not t.is_contiguous()
    return KVCacheTransferData(
        rid,
        {"key_cache": [t, None, t], "value_cache": [None, t, None]},
        [2, 0, 2],
        {"tag": "图", "factor": 1e-7},
    )


@pytest.mark.parametrize("atomic", [False, True], ids=["locked", "atomic"])
@pytest.mark.parametrize(("send", "recv"), [("python", "rust"), ("rust", "python"), ("rust", "rust")])
def test_shm_kv_transfer(native, atomic, send, recv):
    key = torch.arange(4 * 2 * 3 * 2, dtype=torch.bfloat16).reshape(4, 2, 3, 2)
    value = key[:3] + 50
    block_ids = [2, 0, 2, -1, 3]
    selected = [t[[2, 0, 2]].flatten(0, 1)[:5] for t in (key, value)]
    with _pair(send, recv, atomic=atomic) as (tx, rx, rid):
        req = SimpleNamespace(request_id=rid, sampling_params=SimpleNamespace())
        with (
            patch.object(native, "kv_pack", wraps=native.kv_pack) as pack,
            patch.object(native, "kv_unpack", wraps=native.kv_unpack) as unpack,
        ):
            assert tx.handle_finished_requests_kv_transfer(
                {"local": {"block_ids": block_ids, "seq_len": 5}},
                [(key, value)],
                2,
                "bfloat16",
                request_id_resolver=lambda _: rid,
            ) == ["local"]
            key.zero_()
            value.zero_()
            assert rx.receive_multi_kv_cache_distributed(req)
            assert pack.call_count == int(send == "rust")
            assert unpack.call_count == int(recv == "rust")
        assert rx.receive_kv_cache_for_request(rid) == (None, 0)
        tx.connector.reap_consumed()
        assert not tx.connector._pending_keys
    assert req.past_key_values is req.sampling_params.past_key_values
    assert req.kv_metadata["seq_len"] == 5
    torch.testing.assert_close(req.past_key_values.key_cache[0], selected[0])
    torch.testing.assert_close(req.past_key_values.value_cache[0], selected[1])


def test_immutable_frame_reused_on_distinct_keys(native):
    with _pair() as (tx, rx, rid):
        packet = _data(rid)
        expected = packet.to_bytes()
        keys = [rid + "_a", rid + "_b"]
        tx.kv_send_key_builder = lambda *_: keys
        with (
            patch.object(native, "kv_pack", wraps=native.kv_pack) as pack,
            patch.object(tx.connector, "put", wraps=tx.connector.put) as put,
        ):
            tx._transfer_kv_cache(packet, rid)
        pack.assert_called_once()
        first, second = [call.kwargs["data"] for call in put.call_args_list]
        assert isinstance(first, bytes) and first is second and first == expected
        for key in keys:
            rx.kv_recv_key_builder = lambda *_, k=key: [(k, None)]
            decoded, _ = rx.receive_kv_cache_for_request(rid)
            assert decoded["request_id"] == rid
            assert decoded["metadata"] == packet.metadata and decoded["block_ids"] == packet.block_ids
            torch.testing.assert_close(decoded["layer_blocks"], packet.layer_blocks)


def test_owned_storage_survives_input_reuse():
    with _pair() as (_, rx, rid):
        packet = _data(rid)
        raw = packet.to_bytes()
        header, body = packet._load_header_from_memoryview(memoryview(raw))
        header["td"][0]["n"] = "key_cache_extra_suffix"
        del header["td"][2]["i"]
        buffer = bytearray(packet._build_header_bytes(header["td"]) + body)
        with patch.object(rx.connector, "get", return_value=(buffer, len(buffer))):
            decoded, _ = rx.receive_kv_cache_for_request(rid)
        buffer[:] = b"\0" * len(buffer)
        del buffer, raw, body
    key = decoded["layer_blocks"]["key_cache"]
    torch.testing.assert_close(decoded["layer_blocks"], packet.layer_blocks)
    with torch.inference_mode():
        key[0].fill_(-1)
    assert torch.all(key[0] == -1)
    torch.testing.assert_close(key[2], packet.layer_blocks["key_cache"][2])


@pytest.mark.parametrize(
    "bad",
    [
        {"o": -1},
        {"o": 8},
        {"b": 7},
        {"s": [1, -1]},
        {"s": [False]},
        {"s": [2**62, 4]},
        {"i": 3},
        {"i": 2},
        {"d": "cuda"},
    ],
)
def test_bad_descriptor_is_terminal(bad):
    with _pair() as (_, rx, rid):
        packet = _data(rid)
        header, body = packet._load_header_from_memoryview(memoryview(packet.to_bytes()))
        header["td"][0].update(bad)
        corrupt = packet._build_header_bytes(header["td"]) + body
        with patch.object(rx.connector, "get", return_value=(corrupt, len(corrupt))) as get:
            with pytest.raises(KVPrefetchConsumeError, match=rid):
                rx.receive_kv_cache_for_request(rid)
        get.assert_called_once()


def test_native_rejects_invalid_span_and_unexpected_chunks(native):
    packet = _data("r")
    desc, chunks, _, _ = packet._build_tensors_desc(cpu=False)
    header = packet._build_header_bytes(desc)
    with pytest.raises(ValueError, match="count"):
        native.kv_pack(header, desc, [*chunks, chunks[0]])
    desc[0]["b"] += 1
    with pytest.raises(ValueError, match="length"):
        native.kv_pack(header, desc, chunks)


def test_native_sender_splits_heads_by_target_rank(native):
    key = torch.arange(16, dtype=torch.float32).reshape(1, 2, 4, 2)
    value = key + 100
    with (
        patch(f"{OmniKVTransferManager.__module__}.get_local_tp_rank", side_effect=(0, 0, 1)),
        _pair(atomic=True, to_tp=2) as (tx, rx0, rid),
        closing(OmniKVTransferManager(rx0.config)) as rx1,
        patch.object(native, "kv_pack", wraps=native.kv_pack) as pack,
        patch.object(native, "kv_unpack", wraps=native.kv_unpack) as unpack,
        patch.object(tx.connector, "put", wraps=tx.connector.put) as put,
    ):
        assert tx.handle_finished_requests_kv_transfer(
            {rid: {"block_ids": [0], "seq_len": 2}}, [(key, value)], 2, "float32"
        ) == [rid]
        assert pack.call_count == 2
        first, second = [call.kwargs for call in put.call_args_list]
        assert first["put_key"] != second["put_key"]
        assert first["data"] != second["data"]
        for rank, rx in enumerate((rx0, rx1)):
            data, _ = rx.receive_kv_cache_for_request(rid)
            heads = slice(2 * rank, 2 * rank + 2)
            torch.testing.assert_close(data["layer_blocks"]["key_cache"][0], key[0, :, heads])
            torch.testing.assert_close(data["layer_blocks"]["value_cache"][0], value[0, :, heads])
            assert data["metadata"]["tp_head_slice"] == {
                "applied": True,
                "side": "sender",
                "target_rank": rank,
                "source_rank": 0,
                "from_tp": 1,
                "to_tp": 2,
                "offset_in_shard": rank,
                "num_slices": 2,
            }
            assert rx.receive_kv_cache_for_request(rid) == (None, 0)
        assert unpack.call_count == 2
        tx.connector.reap_consumed()
        assert not tx.connector._pending_keys


def test_failure_packing_second_shard_never_publishes_or_falls_back(native):
    with _pair() as (tx, _, rid):
        tx._tp_topo = KVTPTopology(1, 2, 0)
        t = torch.ones(2, 3, 2, 4, 2)
        with (
            patch.object(native, "kv_pack", side_effect=[b"first", ValueError("pack failed")]) as pack,
            patch.object(KVCacheTransferData, "to_dict") as fallback,
            patch.object(tx.connector, "put") as put,
        ):
            assert tx.handle_finished_requests_kv_transfer(
                {rid: {"block_ids": [2, 0], "seq_len": 3}},
                [t],
                2,
                "float32",
            ) == [rid]
            assert pack.call_count == 2
            fallback.assert_not_called()
            put.assert_not_called()


def test_native_requires_shm_and_codec(native, monkeypatch):
    cfg = OmniKVCacheConfig(connector_config={"type": "NixlConnector", "shm_backend": "rust"})
    with pytest.raises(ValueError, match="SharedMemoryConnector"):
        OmniKVTransferManager(cfg)
    cfg.connector_config = {"type": "SharedMemoryConnector", "shm_backend": "rust"}
    monkeypatch.delattr(native, "kv_unpack")
    with pytest.raises(RuntimeError, match="KV support"):
        OmniKVTransferManager(cfg)
