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


# Before vLLM or the attention backends can load deepklox: the deepklox Sage V3 pure ring needs deep_symm loaded
# first (both ship the same pure-MXFP4 kernel names; see vllm_omni/platforms/xpu/sycl_pure_owner.py).
# The module needs only the standard library. Run its file directly, so this does not import vllm_omni.platforms
# (torch, vLLM) before the version check and the patches below; it is not kept in sys.modules, so later imports load
# it normally through its packages (the preload leaves no state behind except the deep_symm load itself).
def _preload_deep_symm_for_klox_pure_ring() -> None:
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(__file__), "platforms", "xpu", "sycl_pure_owner.py")
    spec = importlib.util.spec_from_file_location("vllm_omni.platforms.xpu.sycl_pure_owner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.preload_deep_symm_for_klox_pure_ring()


_preload_deep_symm_for_klox_pure_ring()
del _preload_deep_symm_for_klox_pure_ring

# We import version early, because it will warn if vLLM / vLLM Omni
# are not using the same major + minor version (if vLLM is installed).
# We should do this before applying patch, because vLLM imports might
# throw in patch if the versions differ.
from .version import __version__, __version_tuple__  # isort:skip # noqa: E402, F401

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

from .config import OmniModelConfig  # noqa: E402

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
