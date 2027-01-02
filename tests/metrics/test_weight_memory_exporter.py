# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("multiprocess", [False, True])
def test_api_weight_memory_lifecycle(tmp_path, multiprocess):
    env = dict(os.environ)
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    if multiprocess:
        env["PROMETHEUS_MULTIPROC_DIR"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _exercise_exporter():
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from prometheus_client.parser import text_string_to_metric_families
    from vllm.entrypoints.serve.instrumentator.metrics import attach_router

    from vllm_omni.engine.orchestrator import Orchestrator
    from vllm_omni.entrypoints.serve.metrics import mount_omni_metrics
    from vllm_omni.metrics import definitions as defs
    from vllm_omni.metrics.prometheus import OmniPrometheusMetrics

    model = "weight-exporter-test"
    app = FastAPI()
    attach_router(app)
    assert sum(getattr(route, "path", None) == "/metrics" for route in app.routes) == 2
    mount_omni_metrics(app)
    assert sum(getattr(route, "path", None) == "/metrics" for route in app.routes) == 1
    client = TestClient(app)
    worker_names = {
        defs.DIFFUSION_WORKER_PSS_BYTES,
        defs.DIFFUSION_HOST_STORAGE_BYTES,
        defs.DIFFUSION_HOST_REGISTERED_BYTES,
        defs.DIFFUSION_STAGING_BYTES,
        defs.DIFFUSION_DEVICE_SLOT_BYTES,
    }
    weight_names = worker_names | {defs.DIFFUSION_MACHINE_PSS_BYTES}
    schemas = {name: set(defs.DIFFUSION_MEMORY_LABELS) for name in worker_names}
    schemas[defs.DIFFUSION_HOST_STORAGE_BYTES] |= {"kind"}
    schemas[defs.DIFFUSION_DEVICE_SLOT_BYTES] |= {"slot"}
    schemas[defs.DIFFUSION_MACHINE_PSS_BYTES] = {"model_name", "machine"}

    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from prometheus_client import Counter, Gauge, Histogram; "
                "Counter('exporter_external_events', 'Independent writer').inc(7); "
                "Gauge('exporter_external_depth', 'Independent writer').set(9); "
                "Histogram('exporter_external_size', 'Independent writer').observe(11)",
            ],
            check=True,
            timeout=30,
        )

    def report(pss):
        return dict(
            rank=0,
            boot_id="boot",
            machine="machine",
            pss_bytes=pss,
            host_bytes={"private": 0, "shared": 4096, "shard": 0, "checkpoint": 8192},
            registered_bytes=128,
            staging_bytes=256,
            device_slot_bytes={"ring_rank_local": 512},
        )

    def values(rows, name, **labels):
        return [s.value for s in rows if s.name == name and all(s.labels.get(k) == str(v) for k, v in labels.items())]

    def scrape():
        rows = []
        for path in ("/metrics", "/metrics/"):
            response = client.get(path, follow_redirects=False)
            assert response.status_code == 200
            assert "text/plain" in response.headers["content-type"]
            samples = [s for family in text_string_to_metric_families(response.text) for s in family.samples]
            if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
                assert values(samples, "exporter_external_events_total") == [7]
                assert values(samples, "exporter_external_depth") == [9]
                assert values(samples, "exporter_external_size_sum") == [11]
                assert values(samples, "exporter_external_size_count") == [1]
            assert not any(
                s.labels.get("model_name") == model + "-disabled" and s.name in weight_names for s in samples
            )
            selected = [s for s in samples if s.labels.get("model_name") == model]
            for sample in selected:
                if sample.name in weight_names:
                    assert set(sample.labels) == schemas[sample.name]
            assert values(selected, defs.NUM_REQUESTS_RUNNING) == [2]
            assert values(selected, defs.REQUESTS_SUCCESS + "_total", finished_reason="stop") == [1]
            assert values(selected, defs.E2E_REQUEST_LATENCY_S + "_count") == [1]
            assert values(selected, defs.E2E_REQUEST_LATENCY_S + "_sum") == [1.5]
            rows.append(selected)
        assert rows[0] == rows[1]
        return rows[0]

    class Pool:
        def __init__(self):
            self.live = {0, 1}

        @property
        def live_num_replicas(self):
            return len(self.live)

        def evict_replica(self, replica):
            self.live.discard(replica)

        def shutdown_replica(self, replica):
            self.live.discard(replica)

        def live_replica_ids(self):
            return sorted(self.live)

    async def run():
        metrics = OmniPrometheusMetrics(model)
        disabled = OmniPrometheusMetrics(model + "-disabled", log_stats=False)
        disabled.replace_weight_memory({(0, 0): [report(999)]}, {"machine": 999})
        metrics.set_running(2)
        metrics.request_succeeded(1.5)
        orch = Orchestrator(
            request_async_queue=asyncio.Queue(),
            output_async_queue=asyncio.Queue(),
            rpc_async_queue=asyncio.Queue(),
            stage_pools=[],
            stage_metadata=[],
            prom_metrics=metrics,
        )
        pool = Pool()
        orch.stage_pools = [pool]
        orch._update_stage_replica_weight_memory(0, 0, [report(300)])
        orch._update_stage_replica_weight_memory(0, 1, [report(400)])
        before = scrape()
        assert values(before, defs.DIFFUSION_MACHINE_PSS_BYTES) == [700]
        assert values(before, defs.DIFFUSION_HOST_STORAGE_BYTES, kind="checkpoint", replica=0) == [8192]
        assert {s.name for s in before if s.labels.get("replica") == "0"} == worker_names
        await orch._handle_dead_replica(0, 0, RuntimeError("test worker death"))
        after = scrape()
        assert not any(s.name in worker_names and s.labels.get("replica") == "0" for s in after)
        assert values(after, defs.DIFFUSION_MACHINE_PSS_BYTES) == [400]
        pool.live.add(0)
        orch._update_stage_replica_weight_memory(0, 0, [report(350)])
        rejoined = scrape()
        assert values(rejoined, defs.DIFFUSION_WORKER_PSS_BYTES, replica=0) == [350]
        assert values(rejoined, defs.DIFFUSION_MACHINE_PSS_BYTES) == [750]
        orch._update_stage_replica_weight_memory(0, 0, [report(None)])
        unavailable = scrape()
        assert values(unavailable, defs.DIFFUSION_WORKER_PSS_BYTES, replica=0) == []
        assert values(unavailable, defs.DIFFUSION_STAGING_BYTES, replica=0) == [256]
        assert values(unavailable, defs.DIFFUSION_MACHINE_PSS_BYTES) == [400]
        orch._update_stage_replica_weight_memory(0, 0, [report(0)])
        assert values(scrape(), defs.DIFFUSION_WORKER_PSS_BYTES, replica=0) == [0]
        await orch._handle_replica_removed(0, 0)
        detached = scrape()
        assert not any(s.name in worker_names and s.labels.get("replica") == "0" for s in detached)
        await orch._handle_dead_replica(0, 1, RuntimeError("last worker death"))
        assert not any(s.name in weight_names for s in scrape())
        pool.live.add(0)
        orch._update_stage_replica_weight_memory(0, 0, [report(123)])
        orch._shutdown_stages()
        orch._shutdown_stages()
        assert not any(s.name in weight_names for s in scrape())

    asyncio.run(run())


if __name__ == "__main__":
    _exercise_exporter()
