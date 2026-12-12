# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket

from .env import AUTO_HOST_VALUES
from .logging import get_connector_logger

logger = get_connector_logger(__name__)


def is_auto_host(value: object) -> bool:
    """Recognize an unset or automatic host for NIXL bind and dial."""
    return value is None or str(value).strip().lower() in AUTO_HOST_VALUES


def resolve_local_host() -> str:
    """Resolve the local IPv4 address shared by NIXL bind and dial."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            return str(probe.getsockname()[0])
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            logger.warning("NIXL could not resolve a local IP; using loopback")
            return "127.0.0.1"
