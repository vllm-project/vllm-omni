# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""LMCache KV-connector wrapper for vLLM versions that dropped the preemption fields.

Omni pins ``lmcache==0.5.6`` (``requirements/cuda-runtime.txt``). Its in-process
adapter reads the scheduler's cached-request batch to decide whether a request was
resumed from preemption::

    if hasattr(cached_reqs, "resumed_req_ids"):            # newer vLLM
        preempted = req_id in cached_reqs.resumed_req_ids
    elif hasattr(cached_reqs, "resumed_from_preemption"):  # older vLLM
        preempted = cached_reqs.resumed_from_preemption[i]
    else:
        raise AttributeError("Unable to determine preemption status ...")

vLLM no longer carries either field: ``CachedRequestData`` holds only ``req_ids``,
``new_token_ids``, ``new_block_ids``, ``num_computed_tokens`` and ``num_output_tokens``
(vLLM's own ``lmcache_mp_connector`` notes "``CachedRequestData.resumed_req_ids``,
which this vLLM no longer has"), so every LMCache-enabled omni stage dies on the first
decode step.

The upstream scheduler makes the missing information unambiguous: a resumed request
is re-sent in full, like a new one (``scheduled_new_reqs.append(request)``), and a
request preempted during the step is removed from the scheduled running set. Every
entry of ``scheduled_cached_reqs`` is therefore a request that kept running, so the
correct answer to lmcache's question is "not resumed" for all of them.

``OmniLMCacheConnectorV1`` supplies exactly that answer through a read-only view of
the batch, for the duration of ``build_connector_meta`` only. It is a no-op on vLLM
versions that still expose either field, so it disappears once lmcache stops reading
the removed fields.

The module also re-exports the class under the upstream name because vLLM's
``KVConnectorFactory`` resolves ``kv_connector`` as an attribute of
``kv_connector_module_path``; that lets omni keep configuring
``kv_connector="LMCacheConnectorV1"`` while the factory picks up this subclass.
"""

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import (
    LMCacheConnectorV1 as _UpstreamLMCacheConnectorV1,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)

_RESUMED_FIELD = "resumed_req_ids"
_LEGACY_RESUMED_FIELD = "resumed_from_preemption"


class _CachedReqsWithResumedIds:
    """Read-only view over ``CachedRequestData`` that adds an empty ``resumed_req_ids``.

    Attribute access falls through to the wrapped batch, so lmcache keeps seeing the
    real ``req_ids`` / ``new_block_ids``; only the preemption field is supplied.
    """

    __slots__ = ("_inner", _RESUMED_FIELD)

    def __init__(self, inner: object) -> None:
        self._inner = inner
        # Empty by construction: see the module docstring for the upstream contract.
        self.resumed_req_ids: frozenset[str] = frozenset()

    def __getattr__(self, name: str) -> object:
        # Only reached for attributes the view does not define itself.
        return getattr(self._inner, name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._inner!r})"


def _needs_resumed_ids_bridge(cached_reqs: object) -> bool:
    """Whether lmcache would raise on this cached-request batch."""
    if cached_reqs is None or isinstance(cached_reqs, list):
        # Old list-shaped batches carry per-request flags; nothing to bridge.
        return False
    return not (hasattr(cached_reqs, _RESUMED_FIELD) or hasattr(cached_reqs, _LEGACY_RESUMED_FIELD))


class OmniLMCacheConnectorV1(_UpstreamLMCacheConnectorV1):
    """``LMCacheConnectorV1`` that tolerates vLLM's removal of the preemption fields.

    Behaviour is identical to the upstream connector except that lmcache is handed a
    view of ``scheduled_cached_reqs`` which reports "no request resumed from
    preemption" when the pinned vLLM no longer exposes that information.
    """

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if not _needs_resumed_ids_bridge(cached_reqs):
            return super().build_connector_meta(scheduler_output)

        try:
            scheduler_output.scheduled_cached_reqs = _CachedReqsWithResumedIds(cached_reqs)
        except (AttributeError, TypeError):
            # A frozen or slotted scheduler output cannot be swapped; fall through to
            # the upstream behaviour rather than failing in a new way.
            logger.warning(
                "Cannot bridge %s for LMCache's preemption check; passing the batch through unchanged.",
                _RESUMED_FIELD,
            )
            return super().build_connector_meta(scheduler_output)

        try:
            return super().build_connector_meta(scheduler_output)
        finally:
            scheduler_output.scheduled_cached_reqs = cached_reqs


# Name vLLM's KVConnectorFactory looks up inside ``kv_connector_module_path``.
LMCacheConnectorV1 = OmniLMCacheConnectorV1
