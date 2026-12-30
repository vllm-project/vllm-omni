# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validated, opt-in MiniMax-H3 reference-KV serving configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReferenceKVConfig:
    mode: str
    kv_refresh_interval: int = 2
    kv_host_quantization: str = "none"
    kv_packet_io: bool = False
    kv_packet_resident: bool = False


def parse_reference_kv_config(value: dict[str, Any] | None) -> ReferenceKVConfig | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("kv_offload_config must be a JSON object")
    allowed = {"mode", "kv_refresh_interval", "kv_host_quantization", "kv_packet_io", "kv_packet_resident"}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unknown kv_offload_config keys: {sorted(unknown)}")
    mode = value.get("mode")
    if mode != "on":
        raise ValueError("kv_offload_config.mode must be on")
    interval = value.get("kv_refresh_interval", 2)
    if type(interval) is not int or interval < 0:
        raise ValueError("kv_refresh_interval must be an integer >= 0")
    quantization = value.get("kv_host_quantization", "none")
    if quantization not in ("none", "fp8", "int8"):
        raise ValueError("kv_host_quantization must be none, fp8, or int8")
    packet_io = value.get("kv_packet_io", False)
    if type(packet_io) is not bool:
        raise ValueError("kv_packet_io must be a boolean")
    resident = value.get("kv_packet_resident", False)
    if type(resident) is not bool:
        raise ValueError("kv_packet_resident must be a boolean")
    if resident and (not packet_io or quantization != "none"):
        raise ValueError("kv_packet_resident requires kv_packet_io and kv_host_quantization=none")
    return ReferenceKVConfig(mode, interval, quantization, packet_io, resident)


REFERENCE_ISOLATION = "minimax_h3_reference_isolation"
REFERENCE_ISOLATION_METRICS = "minimax_h3_isolation_metrics"
REFERENCE_ISOLATION_STATE = "reference_isolation"


def validate_kv_isolate(value: object) -> None:
    """Reject truthy strings or integers before serialized stage construction."""
    if value is not None and type(value) is not bool:
        raise ValueError("kv_isolate must be a boolean")
