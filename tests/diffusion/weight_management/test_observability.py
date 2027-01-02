# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import logging
from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.weight_management import observability as obs

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clean_records(monkeypatch):
    monkeypatch.setattr(obs, "_host", {})
    monkeypatch.setattr(obs, "_registered", 0)
    monkeypatch.setattr(obs, "_staging", 0)
    monkeypatch.setattr(obs, "_slots", {})


def test_events_escape_to_one_line(caplog):
    obs.bind_context(2, 3, 4)
    with caplog.at_level(logging.INFO):
        obs.log_event(logging.getLogger(__name__), "meta_materialized", component='a\nb="c"', bytes=0, units=[1, 2])
    text = caplog.records[-1].message
    assert text.startswith("[weight-management][stage 2][rank 3/4][startup] meta_materialized ")
    assert 'component="a\\nb=\\"c\\""' in text
    assert "bytes=0 units=1,2" in text
    assert "\n" not in text


def test_memory_counts_physical_mapping_once_and_forgets(tmp_path):
    (tmp_path / "self").mkdir()
    (tmp_path / "self/smaps_rollup").write_text("Rss: 999 kB\nPss: 12 kB\nPss_Anon: 3 kB\n")
    mapping = SimpleNamespace(address=123, length=4096, kind="shared")
    obs.record_host_mapping(mapping)
    obs.record_host_mapping(mapping)
    obs.record_device_resources(registered=8192, staging=512, slots={"overlay": 16})
    report = obs.memory_report(proc_root=tmp_path)
    assert report.pss_bytes == 12288
    assert report.host_bytes == {"private": 0, "shared": 4096, "shard": 0, "checkpoint": 0}
    assert report.registered_bytes == 8192 and report.staging_bytes == 512
    assert report.device_slot_bytes["overlay"] == 16
    obs.forget_host_mapping(mapping)
    obs.forget_host_mapping(mapping)
    assert sum(obs.memory_report(proc_root=tmp_path).host_bytes.values()) == 0
    (tmp_path / "self/smaps_rollup").unlink()
    assert obs.memory_report(proc_root=tmp_path).pss_bytes is None
    obs.record_device_resources()
    assert obs.memory_report(proc_root=tmp_path).registered_bytes == 0


def test_recording_does_not_keep_owner_alive():
    import gc
    import weakref
    from dataclasses import dataclass

    @dataclass
    class Owner:
        address: int = 321
        length: int = 64
        kind: str = "private"

    owner = Owner()
    ref = weakref.ref(owner)
    obs.record_host_mapping(owner)
    del owner
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("slot", ["request-123", "arbitrary"])
def test_unbounded_resource_labels_rejected(slot):
    with pytest.raises(ValueError):
        obs.record_device_resources(slots={slot: 0})
    with pytest.raises(ValueError):
        obs.record_host_mapping(SimpleNamespace(address=1, length=1, kind=slot))


def test_collector_elapsed_time_changes_and_failure_once(monkeypatch, caplog):
    now = [0.0]
    monkeypatch.setattr(obs.time, "monotonic", lambda: now[0])
    collector = obs.MemoryReportCollector()
    calls = []
    report = obs.WeightMemoryReport(0, "boot", "host", None, {}, 0, 0, {})

    def rpc():
        calls.append(1)
        return [report, None]

    async def run():
        assert await collector.collect(rpc, None, logging.getLogger(__name__)) == [report.to_dict()]
        now[0] = 29
        assert await collector.collect(rpc, None, logging.getLogger(__name__)) is None
        assert len(calls) == 1
        now[0] = 30
        assert await collector.collect(rpc, None, logging.getLogger(__name__)) is None
        assert len(calls) == 2

        def fail():
            raise OSError("smaps/rpc failure")

        for tick in (60, 90):
            now[0] = tick
            assert await collector.collect(fail, None, logging.getLogger(__name__)) is None

    asyncio.run(run())
    assert sum("memory collection failed" in record.message for record in caplog.records) == 1


def test_mapping_close_forgets_even_if_exporter_survives():
    from vllm_omni.diffusion.weight_management.host.sysapi import HostMapping

    mapping = HostMapping(-1, 4096)
    view = mapping.buffer
    obs.record_host_mapping(SimpleNamespace(address=mapping.address, length=4096, kind="private"))
    with pytest.raises(BufferError):
        mapping.close()
    assert sum(obs.memory_report().host_bytes.values()) == 0
    view.release()


def test_collector_cancellation_drains_rpc_before_teardown():
    import threading

    entered, release = threading.Event(), threading.Event()

    def rpc():
        entered.set()
        assert release.wait(timeout=10)
        return []

    async def run():
        collector = obs.MemoryReportCollector()
        task = asyncio.create_task(collector.collect(rpc, None, logging.getLogger(__name__)))
        assert await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


def test_private_allocation_records_full_mapping_and_storage_close_forgets():
    from tests.diffusion.weight_management.host.test_layout import Entry
    from tests.diffusion.weight_management.host.test_local_storage import allocate

    storage = allocate(Entry("encoder.weight", aliases=("encoder.tied",)))
    tensor = storage.view("encoder.weight")
    report = obs.memory_report()
    assert report.host_bytes["private"] >= tensor.numel() * tensor.element_size()
    assert report.host_bytes["shared"] == report.host_bytes["shard"] == 0
    storage.close()
    assert obs.memory_report().host_bytes["private"] == 0
    assert tensor.numel() > 0


def test_single_quotes_are_json_escaped():
    assert obs.format_event("example", component="it's").endswith('component="it\'s"')


def test_host_manager_reports_worker_rank_without_restarting_existing_timer(tmp_path, monkeypatch):
    from tests.diffusion.weight_management.fakes import make_startup_context
    from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl

    monkeypatch.setattr(obs, "_context", (0, 0, 1))
    monkeypatch.setattr(obs, "_started", 0.0)
    ctx = make_startup_context(stage_id=2, rank=3, world_size=4)
    HostWeightManagerImpl(ctx)
    assert obs.memory_report(proc_root=tmp_path).rank == 3
    assert "[stage 2][rank 3/4]" in obs.format_event("host_admission")
    obs.bind_context(2, 3, 4)
    started = obs._started
    HostWeightManagerImpl(ctx)
    assert obs._started == started
