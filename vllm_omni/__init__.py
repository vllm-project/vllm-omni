# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
vLLM-Omni: Multi-modality models inference and serving with
non-autoregressive structures.

This package extends vLLM beyond traditional text-based, autoregressive
generation to support multi-modality models with non-autoregressive
structures and non-textual outputs.

Architecture:
- 🟡 Modified: vLLM components modified for multimodal support
- 🔴 Added: New components for multimodal and non-autoregressive
  processing
"""

# We import version early, because it will warn if vLLM / vLLM Omni
# are not using the same major + minor version (if vLLM is installed).
# We should do this before applying patch, because vLLM imports might
# throw in patch if the versions differ.
# mooncake-transfer-engine 0.3.14: dlopen of libmooncake_py.so
# segfaults once vllm_omni's patch chain has loaded conflicting NPU symbols
# (repro: import vllm_omni; import mooncake).  Preload mooncake before the
# patch chain runs so every vllm_omni process (APIServer + workers) on the
# Ascend NPU has the store .so mapped with a still-clean symbol table.
# Optional dependency / other platforms: mooncake is not touched.
try:
    from vllm_omni.platforms import current_omni_platform

    if current_omni_platform.is_npu():
        import mooncake  # noqa: F401
        import mooncake.store  # noqa: F401
        from mooncake.store import MooncakeDistributedStore, ReplicateConfig  # noqa: F401
except Exception:
    pass

from .version import __version__, __version_tuple__  # isort:skip # noqa: F401

try:
    from . import patch  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
    if exc.name != "vllm":
        raise
    # Allow importing vllm_omni without vllm (e.g., documentation builds)
    patch = None  # type: ignore

# Register custom configs (AutoConfig, AutoTokenizer) as early as possible.
try:
    from vllm_omni.transformers_utils import configs as _configs  # noqa: F401, E402
    from vllm_omni.transformers_utils import parsers as _parsers  # noqa: F401, E402
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
    if exc.name != "vllm":
        raise
    # Allow importing vllm_omni without vllm (e.g., documentation builds)
    pass

from .config import OmniModelConfig

# Apply the process-wide default at vllm_omni import; later backend policies
# take precedence.
from . import env_override as _env_override  # isort:skip # noqa: F401, E402


def __getattr__(name: str):
    # Lazy import for AsyncOmni and Omni to avoid pulling in heavy
    # dependencies (vllm model_loader → fused_moe → pynvml) at package
    # import time.  This prevents crashes in lightweight subprocesses
    # (e.g. model-architecture inspection) that lack a CUDA context.
    # See: https://github.com/vllm-project/vllm-omni/issues/1793
    if name == "AsyncOmni":
        from .entrypoints.async_omni import AsyncOmni

        return AsyncOmni
    if name == "Omni":
        from .entrypoints.omni import Omni

        return Omni
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "__version_tuple__",
    # Main components
    "Omni",
    "AsyncOmni",
    # Configuration
    "OmniModelConfig",
    # All other components are available through their respective modules
    # processors.*, schedulers.*, executors.*, etc.
]

import logging as _logging  # noqa: E402

_log = _logging.getLogger(__name__)

# Runtime adapter for vLLM native Mooncake connector on Ascend NPU views
# (monkeypatch only; no vllm/vllm-ascend source edits). Installed whenever
# workers load the package; idempotent. Import failures are ignored here and
# covered by the worker-side install point.
try:
    from vllm_omni import _ascend_kv_adapt as _ascend_kv_adapt_mod

    _ascend_kv_adapt_mod.install()

    def _ascend_kv_adapt_installed() -> bool:
        return _ascend_kv_adapt_mod.install()
except Exception as _exc:  # pragma: no cover - vllm may not be importable yet
    # Do not fail the import (vllm may be absent, e.g. doc builds), but do
    # log adapt drift so a silently missing NPU KV adapter stays visible.
    _log.warning("failed to install Ascend KV adapter: %s", _exc)
