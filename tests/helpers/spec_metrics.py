# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lightweight Prometheus speculative decoding metric parsers for tests."""

from __future__ import annotations

from prometheus_client.parser import text_string_to_metric_families

STAGE0_SPEC_COUNTER_NAMES: dict[str, str] = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}


def parse_stage0_spec_counters(body: str) -> dict[str, float]:
    """Aggregate Stage 0 speculative decoding counters from Prometheus exposition text."""
    totals = dict.fromkeys(STAGE0_SPEC_COUNTER_NAMES, 0.0)
    by_metric = {metric: key for key, metric in STAGE0_SPEC_COUNTER_NAMES.items()}
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            key = by_metric.get(sample.name)
            if key is not None and sample.labels.get("stage") == "0":
                totals[key] += float(sample.value)
    return totals
