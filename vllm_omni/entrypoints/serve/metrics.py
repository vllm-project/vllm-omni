# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compose API-local weight snapshots with existing Prometheus collectors."""

import regex as re
from fastapi import FastAPI
from prometheus_client import REGISTRY, make_asgi_app
from starlette.routing import Mount
from vllm.v1.metrics.prometheus import get_prometheus_registry

from vllm_omni.entrypoints.serve.utils.routes import _remove_route_from_router
from vllm_omni.metrics.prometheus import _weight_memory_collector


def mount_omni_metrics(app: FastAPI) -> None:
    """Replace both inherited metrics routes without repeating instrumentation."""
    registry = get_prometheus_registry()
    if registry is not REGISTRY:
        registry.register(_weight_memory_collector)
    _remove_route_from_router(app.router, "/metrics")
    route = Mount("/metrics", make_asgi_app(registry=registry))
    route.path_regex = re.compile("^/metrics(?P<path>.*)$")
    app.routes.append(route)
