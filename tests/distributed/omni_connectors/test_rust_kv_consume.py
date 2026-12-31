# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A failed native KV claim is not a prefetch miss."""

import importlib.util
import queue
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVCacheTransferData,
    KVPrefetchConsumeError,
    OmniKVCacheConfig,
    OmniKVTransferManager,
    ReceiveRole,
    _TransferTopoConfig,
)
from vllm_omni.distributed.omni_connectors.utils.kv_utils import (
    PER_SAMPLE_KV_COUNT_KEY,
    KVTPTopology,
    build_rank_aware_recv_keys,
    build_rank_aware_send_keys,
)
from vllm_omni.model_executor.stage_input_processors.bagel import collect_cfg_kv_caches

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.cache]


@pytest.fixture(params=[False, True], ids=["locked", "atomic"])
def receiver(request):
    if importlib.util.find_spec("_omni_connector") is None:
        pytest.skip("requires the optional Rust SHM extension")
    cfg = OmniKVCacheConfig(
        connector_config={
            "type": "SharedMemoryConnector",
            "shm_backend": "rust",
            "atomic_chunk_shm": request.param,
            "wakeup_scope": uuid.uuid4().hex,
        },
        stage_id=1,
        from_stage="0",
        need_recv_cache=True,
        recv_timeout=0,
    )
    manager = OmniKVTransferManager(cfg, async_prefetch=True)
    try:
        yield manager
    finally:
        manager.close()


def _request():
    return SimpleNamespace(request_id=uuid.uuid4().hex, sampling_params=SimpleNamespace())


def _frame(rid, tokens=2):
    t = torch.ones(tokens, 1, 2)
    return KVCacheTransferData(rid, {"key_cache": [t], "value_cache": [t]}, [0], {}).to_bytes()


def _publish(receiver, rid, *frames):
    pairs = build_rank_aware_recv_keys(rid, "0", "1", receiver.tp_topology)
    for (key, _), frame in zip(pairs, frames, strict=True):
        if frame is not None:
            assert receiver.connector.put("0", "1", key, frame)[0]
    return [key for key, _ in pairs]


def _start_prefetch(receiver, req):
    receiver.start_prefetch({"request_id": req.request_id, "kv_sender_info": {"host": "127.0.0.1", "zmq_port": 50051}})
    assert req.request_id in receiver._prefetch_futures


def _prefetch(receiver, req):
    _start_prefetch(receiver, req)
    assert not receiver.consume_and_distribute_kv_cache(req)
    assert not hasattr(req, "past_key_values")


@pytest.mark.parametrize("outer", [False, True], ids=["compact", "messagepack"])
def test_corruption_does_not_retry_and_sync_reaches_consensus(receiver, outer):
    a, b, sibling = _request(), _request(), _request()
    for req in (a, b):
        _publish(receiver, req.request_id, b"bad")
    _publish(receiver, sibling.request_id, _frame(sibling.request_id))
    with (
        patch.object(receiver.connector, "get", wraps=receiver.connector.get) as get,
        patch.object(receiver, "_tp_local_receive_consensus", wraps=receiver._tp_local_receive_consensus) as consensus,
    ):
        with ExitStack() as faults:
            if outer:
                faults.enter_context(
                    patch.object(receiver.connector._serde, "deserialize", side_effect=FileNotFoundError)
                )
            _prefetch(receiver, a)
            assert not receiver.receive_multi_kv_cache_distributed(b)
        consensus.assert_called_with(b, False)
        assert not hasattr(b, "past_key_values")
        assert get.call_count == 2
        assert receiver.receive_multi_kv_cache_distributed(sibling)
        assert sibling.past_key_values.key_cache[0].shape == (2, 1, 2)
        assert get.call_count == 3


def test_corrupt_sample_and_companion_do_not_skip_remaining_keys(receiver):
    req = _request()
    req.sampling_params.extra_args = {PER_SAMPLE_KV_COUNT_KEY: 3}
    for index in range(3):
        rid = f"{req.request_id}-sample{index}"
        _publish(receiver, rid, b"bad" if index == 1 else _frame(rid))
    assert not receiver.receive_multi_kv_cache_distributed(req)
    assert not hasattr(req, "past_key_values")
    assert not receiver.connector._pending_keys

    req = _request()
    rid = req.request_id
    ids = {"cfg_text": rid + "__cfg_text", "cfg_img": rid + "__cfg_img"}
    req.sampling_params.cfg_kv_request_ids = ids
    _publish(receiver, rid, _frame(rid))
    _publish(receiver, ids["cfg_text"], b"bad")
    _publish(receiver, ids["cfg_img"], _frame(ids["cfg_img"]))
    assert receiver.receive_multi_kv_cache_distributed(req, collect_cfg_kv_caches)
    assert not hasattr(req.sampling_params, "cfg_text_past_key_values")
    assert req.sampling_params.cfg_img_past_key_values.key_cache[0].shape == (2, 1, 2)
    assert not receiver.connector._pending_keys


@pytest.mark.parametrize("failure", ["timeout", "merge", "slice", "corrupt"])
def test_partial_claim_never_refetches_shards(receiver, failure):
    req = _request()
    rid = req.request_id
    if failure == "slice":
        receiver._tp_topo = KVTPTopology(1, 2, 0)
        frames = [_frame(rid)]
    else:
        receiver._tp_topo = KVTPTopology(2, 1, 0)
        frames = [b"bad" if failure == "corrupt" else _frame(rid), None if failure == "timeout" else _frame(rid, 3)]
    keys = _publish(receiver, rid, *frames)
    with patch.object(receiver.connector, "get", wraps=receiver.connector.get) as get:
        _prefetch(receiver, req)
    assert [call.kwargs["get_key"] for call in get.call_args_list] == keys
    assert not receiver.connector._pending_keys


def test_native_error_requires_a_consumed_key(receiver):
    rid = uuid.uuid4().hex
    assert receiver.receive_kv_cache_for_request(rid) == (None, 0)
    _publish(receiver, rid, b"bad")
    with pytest.raises(KVPrefetchConsumeError, match=rid) as error:
        receiver.receive_kv_cache_for_request(rid)
    assert isinstance(error.value.__cause__, ValueError)


class _TPGroup:
    def __init__(self, rank, links):
        self.rank_in_group = rank
        self.links = links
        self.verdict = None

    def send_object(self, obj, dst):
        self.links[self.rank_in_group, dst].put(obj)

    def recv_object(self, src):
        return self.links[src, self.rank_in_group].get(timeout=5)

    def broadcast_object(self, obj, src):
        if self.rank_in_group == src:
            self.send_object(obj, 1 - src)
        else:
            obj = self.recv_object(src)
        self.verdict = obj
        return obj


@pytest.mark.parametrize("prefetch", [False, True], ids=["sync", "prefetch"])
@pytest.mark.parametrize("corrupt_rank", [0, 1])
def test_one_corrupt_tp_shard_drops_kv_on_both_ranks(receiver, prefetch, corrupt_rank):
    rid = uuid.uuid4().hex
    links: dict[tuple[int, int], queue.Queue[object]] = {(0, 1): queue.Queue(), (1, 0): queue.Queue()}

    def run(rank, manager):
        group = _TPGroup(rank, links)
        manager._tp_topo = KVTPTopology(2, 2, rank)
        manager._topo_config = _TransferTopoConfig(
            role=ReceiveRole.LOCAL,
            tp_active=True,
            cfg_size=1,
            cfg_rank=0,
            cfg_group=None,
            sp_size=1,
            sp_rank=0,
            sp_group=None,
            world=None,
            tp_group=group,
            tp_size=2,
        )
        req = SimpleNamespace(request_id=rid, sampling_params=SimpleNamespace())
        (key,) = build_rank_aware_send_keys(rid, "0", "1", manager.tp_topology)
        with (
            closing(SharedMemoryConnector(manager.connector.config)) as sender,
            patch.object(manager.connector, "get", wraps=manager.connector.get) as get,
            patch.object(
                manager, "_tp_local_receive_consensus", wraps=manager._tp_local_receive_consensus
            ) as consensus,
        ):
            assert sender.put("0", "1", key, b"bad" if rank == corrupt_rank else _frame(rid))[0]
            if prefetch:
                _start_prefetch(manager, req)
                assert not manager.consume_and_distribute_kv_cache(req)
            else:
                assert not manager.receive_multi_kv_cache_distributed(req)
            consensus.assert_called_once_with(req, rank != corrupt_rank)
            assert group.verdict is False
            get.assert_called_once()
            assert get.call_args.kwargs["get_key"] == key
            assert not manager._collect_request_kv_payload(req)
        return key

    with closing(OmniKVTransferManager(receiver.config, async_prefetch=True)) as peer, ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(run, rank, manager) for rank, manager in enumerate((receiver, peer))]
        assert len({future.result(timeout=15) for future in futures}) == 2
