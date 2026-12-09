# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runtime adapters for vLLM's native Mooncake KV connector on Ascend NPU.

Installed monkeypatch-style at import time -- no edits to the vllm or
vllm-ascend source trees. Two adaptations mirror what the Ascend NPU KV
layout requires:

1. ``register_kv_caches``: vllm-ascend registers each layer's KV as a
   ``(K_view, V_view)`` tuple of interleaved buffers shaped
   ``(n_blocks, n_heads, 2, head_dim)``. The native connector expects a single
   per-layer page tensor; both aliases share one storage, so the K view covers
   the buffer.

2. Stride bypass: for these interleaved views the physical per-block stride
   (``stride(0) * element_size``) is authoritative and peers use the identical
   layout, so transfers proceed in view-stride units instead of the
   CUDA-style derived page size (which would otherwise exceed the view
   stride and raise).

The patch is applied once, idempotently, when a worker/runner that uses the
connector imports this module.
"""

from __future__ import annotations

import logging

_log = logging.getLogger(__name__)

_MARK = "_omni_ascend_kv_adapted"

_TUPLE_NORMALIZE_OLD = "            storage = cache.untyped_storage()\n"
_TUPLE_NORMALIZE_NEW = (
    "            if isinstance(cache, (tuple, list)):\n"
    "                # Ascend NPU registers each layer as (K_view, V_view) aliases\n"
    "                # of one interleaved buffer: (n_blocks, n_heads, 2, head_dim).\n"
    "                cache = cache[0]\n"
    "            storage = cache.untyped_storage()\n"
)

_STRIDE_OLD = """                if kv_block_len > block_len:
                    raise RuntimeError(
                        "Mooncake transfer length exceeds physical block stride "
                        f"for {layer_name}: kv_block_len={kv_block_len}, "
                        f"block_len={block_len}."
                    )"""
_STRIDE_NEW = """                if kv_block_len > block_len:
                    _log.warning(
                        "Mooncake block len %s > view stride %s for %s; using "
                        "view stride as transfer unit.",
                        kv_block_len,
                        block_len,
                        layer_name,
                    )
                    kv_block_len = block_len"""


def install() -> bool:
    """Apply the adapters to vLLM's MooncakeConnector (idempotent).

    Strictly Ascend-NPU-only: on any other platform the upstream
    vLLM connector keeps its original behavior, including the physical
    block-stride guard (raising on P/D layout disagreement) and the
    CUDA-style page-size derivation.
    """
    try:
        from vllm_omni.platforms import current_omni_platform

        if not current_omni_platform.is_npu():
            return False
    except Exception:
        # Unknown platform (e.g. documentation build without vllm): fail
        # closed -- never modify the upstream connector off Ascend NPU.
        return False

    try:
        import vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector as mc
    except ImportError:
        _log.debug("vllm mooncake connector not importable yet; skipping adapt")
        return False

    # The complete per-layer registration logic lives on the worker
    # connector; MooncakeConnector.register_kv_caches only forwards to it.
    target_cls = getattr(mc, "MooncakeConnectorWorker", None)
    if target_cls is None or not hasattr(target_cls, "register_kv_caches"):
        raise RuntimeError("MooncakeConnectorWorker.register_kv_caches not found (vllm version drift)")
    cls = target_cls
    if getattr(cls, _MARK, False):
        return True

    import inspect
    import textwrap

    src = inspect.getsource(cls.register_kv_caches)
    if _TUPLE_NORMALIZE_OLD not in src:
        raise RuntimeError("Mooncake register_kv_caches tuple-normalize anchor missing (vllm version drift)")
    src = src.replace(_TUPLE_NORMALIZE_OLD, _TUPLE_NORMALIZE_NEW, 1)
    if _STRIDE_OLD not in src:
        raise RuntimeError("Mooncake register_kv_caches stride anchor missing (vllm version drift)")
    src = src.replace(_STRIDE_OLD, _STRIDE_NEW, 1)
    src = textwrap.dedent(src)

    code = compile(src, "<omni-ascend-kv-adapt-register_kv_caches>", "exec")
    ns = dict(mc.__dict__)
    ns["_log"] = _log
    exec(code, ns)  # noqa: S102  (built from vLLM's own source)
    adapted = ns["register_kv_caches"]
    if not callable(adapted):
        raise RuntimeError("adapted register_kv_caches did not bind")
    cls.register_kv_caches = adapted  # plain function; descriptor binds per instance
    setattr(cls, _MARK, True)
    _log.info("[OmniKVADAPT] MooncakeConnector.register_kv_caches adapted for Ascend NPU views")
    return True
