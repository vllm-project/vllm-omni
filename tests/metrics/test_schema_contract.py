# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Schema, bounded-cardinality, and multi-stage contract tests for Prometheus metrics.

Enforces OBS-INV-002 (bounded metric schema and naming hygiene) and OBS-INV-003
(no unbounded per-request or high-cardinality labels) across all ``vllm_omni:*``
collectors, plus a representative multi-stage emission check.
"""

from __future__ import annotations

from functools import partial

import pytest
from prometheus_client import REGISTRY, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.metrics import MetricWrapperBase

from vllm_omni.metrics import definitions as defs
from vllm_omni.metrics import hy_simulmt  # noqa: F401 - register hy_simulmt collectors
from vllm_omni.metrics import prometheus as prom_module
from vllm_omni.metrics.live import LiveSessionMetrics
from vllm_omni.metrics.modality import OmniModalityMetrics
from vllm_omni.metrics.prometheus import OmniPrometheusMetrics
from vllm_omni.metrics.realtime import RealtimeVADMetrics
from vllm_omni.metrics.stat_logger import (
    _ENGINE_INDEX_MAP,
    _get_stage_post_warmup_memory_families,
    _RelabelCounter,
    _RelabelGauge,
    _RelabelHistogram,
)
from vllm_omni.metrics.transfer import OmniTransferMetrics

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _collect_all_omni_collectors(monkeypatch: pytest.MonkeyPatch) -> dict[str, MetricWrapperBase]:
    """Return every registered ``vllm_omni:*`` collector, including lazy opt-in families."""
    collectors: dict[str, MetricWrapperBase] = {}

    for collector in list(REGISTRY._collector_to_names):
        name = getattr(collector, "_name", "")
        if isinstance(collector, MetricWrapperBase) and name.startswith(defs.METRIC_PREFIX):
            collectors[name] = collector

    # Exercise lazy opt-in families inside an isolated registry so global
    # REGISTRY state stays unchanged for tests asserting opt-in absence.
    isolated = CollectorRegistry()
    monkeypatch.setattr(prom_module, "_duplex_families", None)
    monkeypatch.setattr(prom_module, "_idle_wake_wait_family", None)
    monkeypatch.setattr(prom_module, "Gauge", partial(Gauge, registry=isolated))
    monkeypatch.setattr(prom_module, "Counter", partial(Counter, registry=isolated))
    monkeypatch.setattr(prom_module, "Histogram", partial(Histogram, registry=isolated))

    duplex_reserved, duplex_rejected = prom_module._duplex_metric_families()
    idle_wake = prom_module._idle_wake_wait_metric()
    mem_alloc, mem_reserved = _get_stage_post_warmup_memory_families(isolated)

    for collector in (duplex_reserved, duplex_rejected, idle_wake, mem_alloc, mem_reserved):
        collectors[collector._name] = collector

    return collectors


def _declared_omni_metric_names() -> set[str]:
    """Return all ``vllm_omni:*`` metric name constants declared in ``definitions.py``."""
    return {
        value
        for name, value in vars(defs).items()
        if name.isupper()
        and name != "METRIC_PREFIX"
        and isinstance(value, str)
        and value.startswith(defs.METRIC_PREFIX)
    }


class TestOmniPrometheusSchemaContract:
    """OBS-INV-002 and OBS-INV-003 structural contract across all ``vllm_omni:*`` families."""

    def test_declared_and_registered_metric_families_match(self, monkeypatch: pytest.MonkeyPatch) -> None:
        collectors = _collect_all_omni_collectors(monkeypatch)
        declared = _declared_omni_metric_names()

        registered = set(collectors)
        assert registered, "Expected at least one registered vllm_omni:* collector"
        assert registered == declared, (
            f"Mismatch between registered collectors and definitions.py constants: "
            f"unregistered={sorted(declared - registered)}, undeclared={sorted(registered - declared)}"
        )

    def test_naming_and_documentation_hygiene(self, monkeypatch: pytest.MonkeyPatch) -> None:
        collectors = _collect_all_omni_collectors(monkeypatch)

        for name, collector in sorted(collectors.items()):
            assert name.startswith(defs.METRIC_PREFIX), f"{name} missing {defs.METRIC_PREFIX} prefix"
            assert not name.endswith("_total"), (
                f"{name} must not include '_total' at registration (prometheus_client appends it automatically)"
            )
            assert not name.endswith("_ms"), f"{name} uses '_ms'; time-bearing Prometheus metrics must use '_s'"
            doc = getattr(collector, "_documentation", "")
            assert isinstance(doc, str) and doc.strip(), f"{name} has empty HELP documentation"

    def test_label_names_are_bounded_and_exclude_forbidden_dimensions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        collectors = _collect_all_omni_collectors(monkeypatch)

        for name, collector in sorted(collectors.items()):
            labelnames = set(getattr(collector, "_labelnames", ()))
            forbidden = labelnames & defs.FORBIDDEN_LABEL_NAMES
            assert not forbidden, f"{name} exposes forbidden high-cardinality labels: {sorted(forbidden)}"
            unknown = labelnames - defs.ALLOWED_OMNI_LABEL_NAMES
            assert not unknown, (
                f"{name} exposes label(s) outside ALLOWED_OMNI_LABEL_NAMES: {sorted(unknown)}. "
                f"Review cardinality bounds before adding new label dimensions."
            )


class TestBoundedCardinalityEnforcement:
    """OBS-INV-003 runtime enforcement: arbitrary strings collapse to bounded fallbacks."""

    def test_normalize_bounded_label(self) -> None:
        allowed = frozenset({"ok", "bad", "unknown"})
        assert defs.normalize_bounded_label("ok", allowed) == "ok"
        assert defs.normalize_bounded_label("req-12345", allowed) == "unknown"
        assert defs.normalize_bounded_label("", allowed) == "unknown"
        assert defs.normalize_bounded_label(None, allowed) == "unknown"
        assert defs.normalize_bounded_label("unexpected", allowed, default="bad") == "bad"

    def test_prometheus_methods_bound_high_cardinality_inputs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model = "contract-bounded-prom"
        leaked_reason = "CUDA_OOM_req_9f8e7d6c"
        leaked_finish = "custom_stop_token_abc123"
        leaked_stage_type = "custom_stage_xyz789"
        leaked_duplex = "session_12345_rejected"

        # Isolate lazy duplex families so we do not mutate global REGISTRY registration.
        isolated = CollectorRegistry()
        monkeypatch.setattr(prom_module, "_duplex_families", None)
        monkeypatch.setattr(prom_module, "Gauge", partial(Gauge, registry=isolated))
        monkeypatch.setattr(prom_module, "Counter", partial(Counter, registry=isolated))

        prom = OmniPrometheusMetrics(model_name=model, log_stats=True)
        prom.inc_requests_failed("stage_error")
        prom.inc_requests_failed(leaked_reason)
        prom.inc_requests_failed("")

        prom.request_succeeded(e2e_seconds=0.5, finished_reason="stop")
        prom.request_succeeded(e2e_seconds=0.6, finished_reason=leaked_finish)

        prom.observe_stage_gen_time(stage=0, stage_type="llm", gen_time_s=0.1)
        prom.observe_stage_gen_time(stage=1, stage_type=leaked_stage_type, gen_time_s=0.2)

        prom.inc_duplex_admission_rejected("global_capacity_exhausted")
        prom.inc_duplex_admission_rejected(leaked_duplex)

        global_out = generate_latest(REGISTRY).decode()
        isolated_out = generate_latest(isolated).decode()

        assert leaked_reason not in global_out
        assert leaked_finish not in global_out
        assert leaked_stage_type not in global_out
        assert leaked_duplex not in isolated_out

        assert f'{defs.REQUESTS_FAILED}_total{{model_name="{model}",reason="stage_error"}} 1.0' in global_out
        assert f'{defs.REQUESTS_FAILED}_total{{model_name="{model}",reason="unknown"}} 2.0' in global_out
        assert f'{defs.REQUESTS_SUCCESS}_total{{finished_reason="stop",model_name="{model}"}} 1.0' in global_out
        assert f'{defs.REQUESTS_SUCCESS}_total{{finished_reason="unknown",model_name="{model}"}} 1.0' in global_out
        assert f'{defs.STAGE_GEN_TIME_S}_count{{model_name="{model}",stage="0",stage_type="llm"}} 1.0' in global_out
        assert (
            f'{defs.STAGE_GEN_TIME_S}_count{{model_name="{model}",stage="1",stage_type="unknown"}} 1.0' in global_out
        )
        assert (
            f'{defs.DUPLEX_ADMISSION_REJECTED}_total{{model_name="{model}",reason="global_capacity_exhausted"}} 1.0'
            in isolated_out
        )
        assert f'{defs.DUPLEX_ADMISSION_REJECTED}_total{{model_name="{model}",reason="unknown"}} 1.0' in isolated_out

    def test_modality_live_and_realtime_methods_bound_reason_labels(self) -> None:
        model = "contract-bounded-modality"
        leaked_audio = "codec_err_req_55555"
        leaked_speech = "ws_abort_session_77777"
        leaked_live = "live_exception_trace_88888"
        leaked_vad = "vad_crash_session_99999"

        mod = OmniModalityMetrics(model_name=model, log_stats=True)
        mod.inc_audio_skipped("1", "0", "no_audio_data")
        mod.inc_audio_skipped("1", "0", leaked_audio)
        mod.inc_speech_stream_aborted("cancelled")
        mod.inc_speech_stream_aborted(leaked_speech)

        live_m = LiveSessionMetrics(model_name=model, log_stats=True)
        live_m.error("backlog")
        live_m.error(leaked_live)

        vad_m = RealtimeVADMetrics(model_name=model, log_stats=True)
        vad_m.error("input_overflow")
        vad_m.error(leaked_vad)

        out = generate_latest(REGISTRY).decode()
        for leaked in (leaked_audio, leaked_speech, leaked_live, leaked_vad):
            assert leaked not in out

        assert (
            f'{defs.AUDIO_SKIPPED_REQUESTS_METRIC}_total{{model_name="{model}",reason="no_audio_data",replica="0",stage="1"}} 1.0'
            in out
        )
        assert (
            f'{defs.AUDIO_SKIPPED_REQUESTS_METRIC}_total{{model_name="{model}",reason="unknown",replica="0",stage="1"}} 1.0'
            in out
        )
        assert f'{defs.SPEECH_STREAM_ABORTED_METRIC}_total{{model_name="{model}",reason="cancelled"}} 1.0' in out
        assert f'{defs.SPEECH_STREAM_ABORTED_METRIC}_total{{model_name="{model}",reason="error"}} 1.0' in out
        assert f'{defs.LIVE_ERRORS}_total{{model_name="{model}",reason="backlog"}} 1.0' in out
        assert f'{defs.LIVE_ERRORS}_total{{model_name="{model}",reason="unknown"}} 1.0' in out
        assert f'{defs.REALTIME_VAD_ERRORS}_total{{model_name="{model}",reason="input_overflow"}} 1.0' in out
        assert f'{defs.REALTIME_VAD_ERRORS}_total{{model_name="{model}",reason="unknown"}} 1.0' in out


class TestMultiStageEmissionContract:
    """Representative multi-stage pipeline emits per-stage omni and relabeled upstream metrics."""

    def test_two_stage_pipeline_emits_per_stage_and_transfer_series(self) -> None:
        model = "contract-multistage-qwen-omni"

        # 1. Pipeline-level and per-stage omni metrics (stage 0 LLM -> stage 1 audio/diffusion).
        prom = OmniPrometheusMetrics(model_name=model, log_stats=True)
        mod = OmniModalityMetrics(model_name=model, log_stats=True)
        xfer = OmniTransferMetrics(model_name=model, log_stats=True)

        prom.observe_stage_gen_time(stage=0, stage_type="llm", gen_time_s=0.18)
        prom.observe_stage_gen_time(stage=1, stage_type="diffusion", gen_time_s=0.64)
        prom.request_succeeded(e2e_seconds=0.85, finished_reason="stop")

        mod.observe_audio_ttfp(stage="1", replica="0", ttfp_seconds=0.12)
        mod.observe_audio_duration(stage="1", replica="0", duration_seconds=1.5)
        mod.observe_diffusion_exec(stage="1", replica="0", seconds=0.60)

        xfer.observe_size(from_stage=0, from_replica=0, to_stage=1, to_replica=0, size_bytes=8192)
        xfer.observe_tx_time(from_stage=0, from_replica=0, to_stage=1, to_replica=0, tx_time_s=0.004)
        xfer.observe_rx_time(from_stage=0, from_replica=0, to_stage=1, to_replica=0, rx_time_s=0.003)

        out = generate_latest(REGISTRY).decode()
        assert f'{defs.STAGE_GEN_TIME_S}_count{{model_name="{model}",stage="0",stage_type="llm"}} 1.0' in out
        assert f'{defs.STAGE_GEN_TIME_S}_count{{model_name="{model}",stage="1",stage_type="diffusion"}} 1.0' in out
        assert f'{defs.AUDIO_TTFP_S}_count{{model_name="{model}",replica="0",stage="1"}} 1.0' in out
        assert f'{defs.AUDIO_DURATION_S}_count{{model_name="{model}",replica="0",stage="1"}} 1.0' in out
        assert f'{defs.DIFFUSION_EXEC_S}_count{{model_name="{model}",replica="0",stage="1"}} 1.0' in out
        assert (
            f'{defs.TRANSFER_SIZE_BYTES}_count{{from_replica="0",from_stage="0",model_name="{model}",to_replica="0",to_stage="1"}} 1.0'
            in out
        )

    def test_relabeled_upstream_vllm_families_expose_stage_and_replica_without_engine(self) -> None:
        saved_map = dict(_ENGINE_INDEX_MAP)
        try:
            _ENGINE_INDEX_MAP.clear()
            _ENGINE_INDEX_MAP[0] = ("thinker", "0")
            _ENGINE_INDEX_MAP[1] = ("talker", "0")

            isolated = CollectorRegistry()
            running = _RelabelGauge(
                name="vllm:num_requests_running",
                documentation="Running requests per stage replica.",
                labelnames=["model_name", "engine"],
                registry=isolated,
            )
            tokens = _RelabelCounter(
                name="vllm:generation_tokens",
                documentation="Generated tokens per stage replica.",
                labelnames=["model_name", "engine"],
                registry=isolated,
            )
            ttft = _RelabelHistogram(
                name="vllm:time_to_first_token_seconds",
                documentation="TTFT per stage replica.",
                labelnames=["model_name", "engine"],
                registry=isolated,
            )

            for idx in (0, 1):
                running.labels(model_name="m", engine=idx).set(idx + 1)
                tokens.labels("m", str(idx)).inc(10 * (idx + 1))
                ttft.labels(model_name="m", engine=idx).observe(0.05 * (idx + 1))

            for collector in (running, tokens, ttft):
                labels = set(collector._labelnames)
                assert labels == {"model_name", "stage", "replica"}
                assert not (labels & defs.FORBIDDEN_LABEL_NAMES)

            out = generate_latest(isolated).decode()
            assert 'vllm:num_requests_running{model_name="m",replica="0",stage="thinker"} 1.0' in out
            assert 'vllm:num_requests_running{model_name="m",replica="0",stage="talker"} 2.0' in out
            assert 'vllm:generation_tokens_total{model_name="m",replica="0",stage="thinker"} 10.0' in out
            assert 'vllm:generation_tokens_total{model_name="m",replica="0",stage="talker"} 20.0' in out
            assert 'vllm:time_to_first_token_seconds_count{model_name="m",replica="0",stage="thinker"} 1.0' in out
            assert 'vllm:time_to_first_token_seconds_count{model_name="m",replica="0",stage="talker"} 1.0' in out
            assert 'engine="' not in out
        finally:
            _ENGINE_INDEX_MAP.clear()
            _ENGINE_INDEX_MAP.update(saved_map)
