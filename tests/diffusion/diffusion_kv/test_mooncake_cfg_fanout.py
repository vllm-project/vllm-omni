# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise upstream Mooncake completion accounting without device/network I/O."""

import asyncio
import queue
import threading
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import numpy as np
import pytest
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as mc
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import MooncakeWorkerConfig, resolve_connector_config
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput

from vllm_omni.diffusion.diffusion_kv.kv_connector import install_mooncake_cfg_fanout
from vllm_omni.worker.mixins import OmniWorkerMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def mooncake_clock(monkeypatch):
    # Freeze only Mooncake's deadline clock, not asyncio or the shared time
    # module. Slow CI scheduling must not expire a live fanout ticket.
    clock = Mock(return_value=1000.0)
    monkeypatch.setattr(mc, "time", SimpleNamespace(perf_counter=clock, monotonic=mc.time.monotonic))
    return clock


@pytest.fixture
def producer(monkeypatch, mooncake_clock):
    worker = object.__new__(mc.MooncakeConnectorWorker)
    worker.shutdown = Mock()  # No hardware constructor, sockets or listener thread.
    worker.is_kv_consumer = False
    worker.tp_rank, worker.tp_size = 0, 1
    # Default request-wise mode with the lease disabled, so send deadlines fall
    # back to the abort timeout.
    worker.connector_config = resolve_connector_config(KVTransferConfig())
    worker.worker_config = Mock(spec=MooncakeWorkerConfig, abort_request_timeout=0.05, kv_retention_timeout=0.05)
    worker._lease_reqs = {}
    worker._last_heartbeat_time = 0.0
    # vLLM 0.35 _expire_sends parks expired tickets here.
    worker._expired_transfer_ids = OrderedDict()
    # Drained by get_transfer_results alongside finished_sending_reqs.
    worker.finished_recving_reqs = set()
    worker._failed_recv_reqs = queue.Queue()
    worker._received_kv_checksums = queue.Queue()
    worker.transfer_topo = SimpleNamespace(
        handshake_target_ranks=lambda size: list(range(size)),
        total_num_kv_heads=1,
    )
    # vLLM 0.30 send_kv_to_decode also reads the PP size (ce08bb5b34,
    # #56033), the MLA/Mamba flags and the head-resharding validator.
    worker.pp_size = 1
    worker.use_mla = False
    worker.kv_cache_config = SimpleNamespace(has_mamba_layers=False)
    worker.reqs_need_send, worker.finished_sending_reqs = {}, set()
    # Address planning needs registered memory; the accounting under test does not.
    worker._prepare_push_plan = Mock()
    worker._plan_writes = Mock(return_value=(*(np.array([n], dtype=np.uint64) for n in (1, 2, 16)), [], None))
    worker._sender_transfer_semaphore = asyncio.Semaphore(8)
    worker._encoder = msgspec.msgpack.Encoder()
    worker._sender_executor = None
    # _send_blocks returns "why it failed, or None on success" at this pin
    # (eff4de9be3); the previous pin returned an int transfer-engine code
    # that the send path stringified itself.
    worker._send_blocks = Mock(return_value=None)
    worker.xfer_stats = Mock()
    connector = object.__new__(mc.MooncakeConnector)
    connector.connector_worker = worker
    return connector


def finished_sending(producer):
    """Report source completion the way a vLLM 0.35 producer Worker does.

    fetch_finished_sending_reqs is gone: the sender loop's periodic
    _expire_sends pass times out tickets with no in-flight write, and
    ActiveKVConnector reads completions through the connector's draining
    get_transfer_results. Tests run on the sender loop, so one expiry pass
    here stands in for the periodic task.
    """
    producer.connector_worker._expire_sends()
    results = producer.get_transfer_results(set())
    assert not results.finished_recving
    assert not results.failed_recving
    return results.finished_sending


async def register(worker, ticket):
    worker.sender_loop = asyncio.get_running_loop()
    for blocks in ([], [[10]]):
        meta = mc.MooncakeConnectorMetadata()
        meta.add_new_req(ticket, blocks, {"transfer_id": ticket}, load_remote_cache=False)
        await worker.record_send_reqs(meta)
    return worker.reqs_need_send[ticket]


def packet(rank, ranks, tickets, empty=False):
    return mc.MooncakeXferMetadata(
        remote_hostname="localhost",
        remote_port=1234 + rank,
        remote_tp_size=ranks,
        remote_tp_rank=rank,
        req_blocks={
            f"{ticket}/{row}": (ticket, [] if empty else [[100 + rank * 10 + row]])
            for ticket, rows in tickets.items()
            for row in range(rows)
        },
        regions=[],
    )


async def send(worker, rank, ranks, tickets, empty=False):
    sock = SimpleNamespace(send_multipart=AsyncMock())
    await worker.send_kv_to_decode(str(rank).encode(), sock, packet(rank, ranks, tickets, empty))
    return [
        msgspec.msgpack.decode(c.args[0][1], type=mc.MooncakeXferResponse) for c in sock.send_multipart.call_args_list
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("in_flight", [False, True])
async def test_source_pages_wait_for_every_rank_and_row(producer, rows, ranks, in_flight):
    worker = producer.connector_worker
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def write(remote_session, *_):  # Runs on an executor thread, like the real engine call.
        if in_flight and remote_session == f"localhost:{1234 + ranks - 1}":
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)

    worker._send_blocks = write
    install_mooncake_cfg_fanout(producer)
    adapted = worker.resolve_need_send
    install_mooncake_cfg_fanout(producer)
    assert worker.resolve_need_send is adapted  # Do not multiply twice.
    ticket = await register(worker, "request")
    pending = asyncio.create_task(send(worker, ranks - 1, ranks, {"request": rows})) if in_flight else None
    try:
        if pending is not None:
            await asyncio.wait_for(entered.wait(), 2)
        for rank in range(ranks - 1):
            await send(worker, rank, ranks, {"request": rows})
            assert ticket.need_send == ranks * rows
            assert ticket.sent == (rank + 1) * rows
            assert worker.reqs_need_send["request"] is ticket
            finished = finished_sending(producer)
            scheduler = SimpleNamespace(connector=None, requests={"request": object()}, _free_blocks=Mock())
            Scheduler._update_from_kv_xfer_finished(scheduler, KVConnectorOutput(finished_sending=finished))
            scheduler._free_blocks.assert_not_called()
        release.set()
        responses = (
            await asyncio.wait_for(pending, 2) if pending else await send(worker, ranks - 1, ranks, {"request": rows})
        )
        assert sum(len(response.ok_reqs or []) for response in responses) == rows
        assert all(not response.err_reqs for response in responses)
        assert "request" not in worker.reqs_need_send
        finished = finished_sending(producer)
        assert finished == {"request"}
        Scheduler._update_from_kv_xfer_finished(scheduler, KVConnectorOutput(finished_sending=finished))
        scheduler._free_blocks.assert_called_once()
        assert not finished_sending(producer)
    finally:
        release.set()
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("ranks", [1, 2])
async def test_mixed_tickets_and_empty_block_notifications(producer, empty, ranks):
    worker = producer.connector_worker
    if empty:
        worker._plan_writes.return_value = (*(np.empty(0, dtype=np.uint64) for _ in range(3)), [], None)
    install_mooncake_cfg_fanout(producer)
    single, cfg = await register(worker, "single"), await register(worker, "cfg")
    await asyncio.gather(*(send(worker, rank, ranks, {"single": 1, "cfg": 2}, empty) for rank in range(ranks)))
    assert (single.need_send, single.sent) == (ranks, ranks)
    assert (cfg.need_send, cfg.sent) == (2 * ranks, 2 * ranks)
    assert finished_sending(producer) == {"single", "cfg"}
    assert not worker.reqs_need_send


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["row_count", "transport"])
async def test_failed_rank_does_not_report_source_complete(producer, mooncake_clock, failure):
    worker = producer.connector_worker
    install_mooncake_cfg_fanout(producer)
    ticket = await register(worker, "request")
    await send(worker, 0, 2, {"request": 2})
    if failure == "transport":
        worker._send_blocks.return_value = "Mooncake transfer engine returned -1"
    responses = await send(worker, 1, 2, {"request": 1 if failure == "row_count" else 2})
    assert any(response.err_reqs for response in responses)
    assert ticket.sent == 2 and ticket.need_send == 4 and ticket.sending == 0
    assert worker.reqs_need_send["request"] is ticket
    assert not finished_sending(producer)
    # Preserve upstream timeout cleanup after all in-flight writes have stopped.
    mooncake_clock.return_value = ticket.expire_time + 1
    assert finished_sending(producer) == {"request"}
    assert not worker.reqs_need_send


@pytest.mark.asyncio
async def test_repeated_pull_by_one_rank_does_not_replace_another_rank(producer):
    worker = producer.connector_worker
    install_mooncake_cfg_fanout(producer)
    ticket = await register(worker, "request")
    await send(worker, 0, 2, {"request": 2})
    responses = await send(worker, 0, 2, {"request": 2})
    assert sorted(req for response in responses for req in response.err_reqs) == ["request/0", "request/1"]
    assert (ticket.need_send, ticket.sent, ticket.sending) == (4, 2, 0)
    assert not finished_sending(producer)
    await send(worker, 1, 2, {"request": 2})
    assert finished_sending(producer) == {"request"}


@pytest.mark.asyncio
async def test_expired_ticket_waits_for_in_flight_writes(producer, mooncake_clock):
    worker = producer.connector_worker
    install_mooncake_cfg_fanout(producer)
    ticket = await register(worker, "request")
    assert not finished_sending(producer)
    ticket.sending = 1
    mooncake_clock.return_value = ticket.expire_time + 1
    assert not finished_sending(producer)
    assert worker.reqs_need_send["request"] is ticket
    ticket.sending = 0
    assert finished_sending(producer) == {"request"}
    assert not worker.reqs_need_send
    assert not finished_sending(producer)


def test_worker_installs_adapter_after_native_initialization(producer, monkeypatch):
    import vllm.distributed.kv_transfer as kv_transfer

    worker = producer.connector_worker
    original = worker._plan_writes

    class UpstreamWorker:
        def initialize_from_config(self, config):
            assert config == "config"
            assert worker._plan_writes is original

    class OmniWorker(OmniWorkerMixin, UpstreamWorker):
        pass

    monkeypatch.setattr(kv_transfer, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(kv_transfer, "get_kv_transfer_group", lambda: producer)
    object.__new__(OmniWorker).initialize_from_config("config")
    assert worker._plan_writes is not original


@pytest.mark.parametrize("role", ["other_connector", "scheduler", "consumer"])
def test_adapter_leaves_other_roles_untouched(producer, role):
    worker = producer.connector_worker
    original = worker._plan_writes
    if role == "scheduler":
        producer.connector_worker = None
    elif role == "consumer":
        worker.is_kv_consumer = True
    install_mooncake_cfg_fanout(object() if role == "other_connector" else producer)
    assert worker._plan_writes is original
