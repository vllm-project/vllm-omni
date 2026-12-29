# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import multiprocessing
import os

import pytest

from vllm_omni.diffusion.weight_management import observability as obs
from vllm_omni.diffusion.weight_management.host.local_storage import Mapping
from vllm_omni.diffusion.weight_management.host.sysapi import HostMapping

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_two_processes_map_one_file_with_apportioned_pss():
    ctx = multiprocessing.get_context("fork")
    ready, results = ctx.Queue(), ctx.Queue()
    first, baseline, mapped, reported = ctx.Event(), ctx.Event(), ctx.Event(), ctx.Event()
    fd = os.memfd_create("weight-memory-pss", os.MFD_CLOEXEC)
    size = 16 * 1024 * 1024
    os.ftruncate(fd, size)

    def worker(rank):
        obs.bind_context(0, rank, 2)
        ready.put(rank)
        assert first.wait(timeout=30)
        before = obs.memory_report().pss_bytes
        ready.put(rank)
        assert baseline.wait(timeout=30)
        mapping = HostMapping(fd, size)
        obs.record_host_mapping(Mapping("shared-pss", mapping.address, size, "shared"))
        view = mapping.buffer
        for offset in range(0, len(view), 4096):
            view[offset] = 1
        ready.put(rank)
        assert mapped.wait(timeout=30)
        after = obs.memory_report()
        results.put((before, after.pss_bytes, dict(after.host_bytes)))
        ready.put(rank)
        assert reported.wait(timeout=30)
        view.release()
        mapping.close()

    workers = [ctx.Process(target=worker, args=(rank,)) for rank in range(2)]
    try:
        for process in workers:
            process.start()
        for _ in workers:
            ready.get(timeout=30)
        first.set()
        for _ in workers:
            ready.get(timeout=30)
        baseline.set()
        for _ in workers:
            ready.get(timeout=30)
        mapped.set()
        snapshots = [results.get(timeout=30) for _ in workers]
        for _ in workers:
            ready.get(timeout=30)
        assert all(before is not None and after is not None for before, after, _ in snapshots)
        delta = sum(after - before for before, after, _ in snapshots)
        # Small process bookkeeping and copy-on-write activity can change PSS.
        assert size * 0.75 < delta < size * 1.5
        assert [host["shared"] for _, _, host in snapshots] == [size, size]
        reported.set()
        for process in workers:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        first.set()
        baseline.set()
        mapped.set()
        reported.set()
        for process in workers:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
        os.close(fd)
        ready.close()
        results.close()
