---
title: Observability
kind: module
status: draft
owners:
  - "@lishunyang12"
  - "@vraiti"
primary_code_paths:
  - vllm_omni/metrics/**
related_code_paths:
  - vllm_omni/engine/**
  - vllm_omni/entrypoints/**
depends_on:
  - engine_orchestration.md
validation_paths:
  - tests/metrics/**
upstream_refs:
  - vllm.v1.metrics
last_reviewed: 2026-07-16
---

# Observability

Observability defines stable metrics, logs, and correlation fields for tracing a
request across entrypoints, orchestration, stages, and workers.

## Candidate invariants

### OBS-INV-001: Request correlation survives stage boundaries

**Rule:** Logs and metrics for the same request SHOULD carry a stable request
identifier and stage identity.

### OBS-INV-002: Metric meaning is stable

**Rule:** A metric's unit, labels, aggregation, and lifecycle MUST be documented;
changing any of them is a contract change.

### OBS-INV-003: Labels are bounded

**Rule:** Metrics MUST NOT use request IDs, prompts, outputs, or other unbounded
values as labels.

### OBS-INV-004: Request diagnostics are bounded and opt-in

**Rule:** Response diagnostics SHOULD require an explicit request or server
opt-in, retain fixed field sets and configured stage/replica keys, and exclude
per-token arrays unless the caller explicitly requests them.

## Safe-change guide

Test registration, label sets, units, lifecycle resets, and representative
multi-stage emission.

Unified diffusion memory collection uses metrics-only stage outputs. The
orchestrator stores the latest replica and rank snapshots and removes them when
a replica leaves or the engine stops. One locked, immutable collector snapshot
keeps worker values and machine totals consistent in both ordinary and
multiprocess API scrapes. [Diffusion weight memory](../metrics.md#path-6-diffusion-weight-memory)
defines the six Gauge families, fixed label domains, and accounting boundaries.
