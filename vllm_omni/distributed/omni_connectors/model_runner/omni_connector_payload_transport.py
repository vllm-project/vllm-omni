# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Omni connector payload transport for model runners."""

from __future__ import annotations

import importlib
import inspect
import math
import os
import time
from collections import deque
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import fields as dataclasses_fields
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.distributed.parallel_state import get_tp_group

from vllm_omni.data_entry_keys import OmniPayload, OmniPayloadStruct, returns_stage_payload, to_dict
from vllm_omni.distributed.omni_connectors.connectors.base import OmniConnectorBase, PermanentTransferError
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime import (
    _OmniConnectorRuntimeMixin,
    logger,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.errors import OmniClientError
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput, SchedulingMetadataUpdate
from vllm_omni.worker.scheduling_metadata_adapter import DefaultSchedulingMetadataAdapter


def _is_full_payload_row_tensor(key: str, value: Any) -> bool:
    # MiniCPM's validity mask has one entry per codec row. Unlike scalar
    # status metadata, it must grow with codes.audio, including invalid/EOS
    # rows, so the consumer can filter the accumulated utterance correctly.
    return isinstance(value, torch.Tensor) and (
        value.dim() >= 2 or (key == "meta.codec_frame_valid" and value.dim() == 1)
    )


# No-progress recheck for connectors without a change notification (SHM polls).
def _recv_poll_seconds() -> float:
    """Resolve a finite positive poll interval, defaulting to 1 ms for low-latency serving."""
    raw = os.environ.get("VLLM_OMNI_CONNECTOR_RECV_POLL_MS", "1")
    try:
        value = float(raw) / 1000
        if math.isfinite(value) and value > 0:
            return value
    except ValueError:
        pass
    logger.warning("Invalid VLLM_OMNI_CONNECTOR_RECV_POLL_MS=%r; using 1 ms", raw)
    return 0.001


_RECV_POLL_S = _recv_poll_seconds()
_INPUT_WAIT_TIMEOUT_MODULE: Any = None
# Upper bound, in drain passes, on how long a missed request waits behind a burst.
_RECV_DRAIN_REPOLL_PASSES = 8

if TYPE_CHECKING:
    from vllm_omni.engine import AdditionalInformationPayload


class _OmniConnectorPayloadTransportMixin(_OmniConnectorRuntimeMixin):
    """Own payload caching, full/chunk transport, and connector I/O."""

    _full_payload_replace_keys_cached: frozenset[str]
    # request_id -> (client_index, reason), drained into OmniConnectorOutput.
    _permanent_send_failures: dict[str, tuple[int, str]]
    _permanent_recv_failures: dict[str, tuple[int, str]]
    _recv_waiting_since: dict[str, float]
    _paused_chunk_receivers: set[str]

    # ------------------------------------------------------------------ #
    #  Local payload cache (RFC §2.4 – Model Runner ownership)
    # ------------------------------------------------------------------ #

    def get_local_stage_payload(self, req_id: str) -> OmniPayload | None:
        """Read a stage payload without removing it."""
        return cast(OmniPayload | None, self._local_stage_payload_cache.get(req_id))

    def pop_local_stage_payload(self, req_id: str) -> OmniPayload | None:
        """Remove and return a stage payload (consume after use)."""
        return cast(OmniPayload | None, self._local_stage_payload_cache.pop(req_id, None))

    def _extract_scheduling_metadata_update(
        self, payload: dict[str, Any] | OmniPayload
    ) -> SchedulingMetadataUpdate | None:
        # Native async receive keeps the built-in interpretation. Configured
        # adapters remain scoped to the full-payload receive transaction.
        adapter = DefaultSchedulingMetadataAdapter() if self._async_chunk else self._scheduling_metadata_adapter
        update = adapter.extract(cast(OmniPayload, payload), model_mode=self._model_mode)
        if update is not None and not isinstance(update, SchedulingMetadataUpdate):
            raise TypeError(
                "scheduling_metadata_adapter.extract must return None or "
                f"SchedulingMetadataUpdate, got {type(update).__name__}"
            )
        if self._payload_finished(payload):
            update = replace(
                update or SchedulingMetadataUpdate(),
                input_terminal=True,
                skip_generation=(payload.get("meta") or {}).get("skip_generation") is True,
            )
        return update

    # ------------------------------------------------------------------ #
    #  Scheduling metadata extraction
    # ------------------------------------------------------------------ #

    _NON_CONSUMABLE_PAYLOAD_KEYS: set[tuple[str, str]] = {
        ("meta", "is_segment_finished"),
        ("meta", "replace_streaming_prompt"),
        ("meta", "finished"),
        ("meta", "skip_generation"),
        ("meta", "override_keys"),
        ("meta", "next_stage_prompt_len"),
        ("meta", "left_context_size"),
        ("ids", "output"),
        ("embed", "decode_token_start"),
        ("embed", "decode_token_end"),
    }

    @staticmethod
    def _payload_value_has_content(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, torch.Tensor):
            return value.numel() > 0
        if isinstance(value, (list, tuple, dict, set)):
            return len(value) > 0
        return True

    @staticmethod
    def _payload_segment_finished(payload: Any) -> bool:
        meta = payload.get("meta") if isinstance(payload, dict) else None
        flag = meta.get("is_segment_finished", False) if isinstance(meta, dict) else False
        return bool(flag)

    @staticmethod
    def _payload_finished(payload: Any) -> bool:
        if not isinstance(payload, dict):
            return False
        if "finished" in payload:
            logger.warning_once("legacy flat 'finished' key in payload; expected 'meta.finished'")
        meta = payload.get("meta")
        if not isinstance(meta, dict) or "finished" not in meta:
            return False
        flag = meta["finished"]
        if isinstance(flag, torch.Tensor):
            return flag.numel() == 1 and bool(flag.item())
        return bool(flag)

    @staticmethod
    def _payload_audio_codes(payload: Any) -> Any:
        if not isinstance(payload, dict):
            return None
        if "code_predictor_codes" in payload:
            logger.warning_once("legacy flat 'code_predictor_codes' key in payload; expected 'codes.audio'")
        codes = payload.get("codes")
        if isinstance(codes, dict):
            return codes.get("audio")
        return None

    @classmethod
    def _payload_is_consumable(cls, payload: dict[str, Any] | OmniPayload | None) -> bool:
        """Return True when an async payload can drive a real forward step.

        Metadata-only wake-ups should not transition WAITING_FOR_CHUNK requests
        back to schedulable state. In particular, a widened token horizon without
        any newly visible thinker decode embeds should not force a placeholder-only
        talker decode step.
        """
        if not isinstance(payload, dict) or not payload:
            return False

        embed = payload.get("embed")
        if isinstance(embed, dict):
            decode_embeddings = embed.get("decode")
            if isinstance(decode_embeddings, torch.Tensor):
                if decode_embeddings.ndim == 0:
                    return True
                return decode_embeddings.numel() > 0 and decode_embeddings.shape[0] > 0

        audio_codes = cls._payload_audio_codes(payload)
        if audio_codes is not None:
            if isinstance(audio_codes, torch.Tensor):
                return audio_codes.numel() > 0
            if hasattr(audio_codes, "__len__"):
                return len(audio_codes) > 0
            return True

        for key, value in payload.items():
            if isinstance(value, dict):
                for sk, sv in value.items():
                    if (key, sk) in cls._NON_CONSUMABLE_PAYLOAD_KEYS:
                        continue
                    if cls._payload_value_has_content(sv):
                        return True
                continue
            if cls._payload_value_has_content(value):
                return True
        return False

    def _get_local_tp_group(self) -> Any | None:
        """Return the local TP group when tensor parallelism is initialized.

        The group does not change after distributed init, and the receive
        loop calls this on every poll. Cache a resolved group. A call made
        before init returns None without caching, so a later call can succeed.
        """
        group = getattr(self, "_local_tp_group", None)
        if group is not None:
            return group
        try:
            group = get_tp_group()
        except Exception:
            return None
        if group is not None:
            self._local_tp_group = group
        return group

    def _recv_ordinary_stage_result(
        self,
        connector: OmniConnectorBase,
        from_stage: str,
        to_stage: str,
        connector_get_key: str | None,
        metadata: dict[str, Any] | None = None,
        deadline: float | None = None,
    ) -> Any:
        """Receive one ordinary non-KV stage payload on the local leader rank only."""
        if connector_get_key is None:
            return None
        if self._stage_payload_broadcast_groups() and not self.is_data_transfer_rank():
            return None
        return self._get_stage_payload(connector, from_stage, to_stage, connector_get_key, metadata, deadline)

    def _get_stage_payload(
        self,
        connector: OmniConnectorBase,
        from_stage: str,
        to_stage: str,
        connector_get_key: str,
        metadata: dict[str, Any] | None,
        deadline: float | None,
    ) -> Any:
        """Use a deadline-aware get when this connector implements one.

        A mock connector grows ``get_with_deadline`` automatically. Only a
        method defined on the connector class counts, so tests that stub
        ``get`` keep that stub.
        """
        deadline_get = getattr(type(connector), "get_with_deadline", None)
        if (
            deadline is not None
            and deadline_get is not None
            and deadline_get is not OmniConnectorBase.get_with_deadline
        ):
            try:
                return connector.get_with_deadline(from_stage, to_stage, connector_get_key, metadata, deadline=deadline)
            except NotImplementedError:
                pass
        if metadata is None:
            return connector.get(from_stage, to_stage, connector_get_key)
        return connector.get(from_stage, to_stage, connector_get_key, metadata)

    def _recv_full_payload_result(
        self,
        connector: OmniConnectorBase,
        from_stage: str,
        to_stage: str,
        connector_get_key: str | None,
        metadata: dict[str, Any] | None = None,
        deadline: float | None = None,
    ) -> Any:
        """Receive one full-payload transfer on the local leader rank only."""
        return self._recv_ordinary_stage_result(
            connector,
            from_stage,
            to_stage,
            connector_get_key,
            metadata,
            deadline,
        )

    def _recv_async_chunk_result(
        self,
        connector: OmniConnectorBase,
        from_stage: str,
        to_stage: str,
        connector_get_key: str | None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Receive one ordinary async chunk on the local leader rank only."""
        return self._recv_ordinary_stage_result(
            connector,
            from_stage,
            to_stage,
            connector_get_key,
            metadata,
        )

    @staticmethod
    def _snapshot_payload(payload: Any) -> Any:
        if isinstance(payload, dict):
            return dict(payload)
        return payload

    def _stage_payload_broadcast_groups(self) -> tuple[Any, ...]:
        """Return ordered orthogonal payload groups; runners may supply TP x SP."""
        cached = getattr(self, "_cached_stage_payload_broadcast_groups", None)
        if cached is not None:
            return cached
        tp_group = self._get_local_tp_group()
        if tp_group is None:
            return ()
        groups = () if getattr(tp_group, "world_size", 1) <= 1 else (tp_group,)
        self._cached_stage_payload_broadcast_groups = groups
        return groups

    def _broadcast_tp_payload_packet(self, packet: Any, *, tensor_payload: bool = False) -> Any:
        """Fan out in group order, using each group's local leader as source."""
        for group in self._stage_payload_broadcast_groups():
            leader_packet = packet if group.rank_in_group == 0 else None
            if tensor_payload:
                delivered = group.broadcast_object(
                    isinstance(packet, dict) if group.rank_in_group == 0 else None, src=0
                )
                if delivered:
                    packet = group.broadcast_tensor_dict(leader_packet, src=0)
            else:
                packet = group.broadcast_object(leader_packet, src=0)
        return packet

    def _stage_payload_connector(self) -> Any | None:
        try:
            if getattr(self, "_synchronous_payload_transport", False):
                return self._kv_transfer_manager.connector
            return self._omni_connector
        except Exception as exc:
            logger.warning("Stage payload connector unavailable: %s", exc)
            return None

    def recv_stage_payload(
        self,
        external_req_id: str,
        from_stage: str,
        to_stage: str,
        *,
        sender_info: Any = None,
        handle: dict[str, Any] | None = None,
        retry_seconds: float = 2.0,
    ) -> Any:
        """Synchronously receive one payload, then fan out on the model thread.

        The same monotonic deadline covers discovery and backend transfer waits.
        This path does not register work with the asynchronous poller.
        """
        from_stage, to_stage, get_key, metadata = self._stage_payload_recv_spec(
            external_req_id, from_stage, to_stage, sender_info=sender_info, handle=handle
        )
        if not get_key:
            return None
        result = None
        if self.is_data_transfer_rank():
            connector = self._stage_payload_connector()
            if connector is not None:
                deadline = time.monotonic() + retry_seconds
                try:
                    while True:
                        result = connector.get_with_deadline(from_stage, to_stage, get_key, metadata, deadline=deadline)
                        if result is not None:
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        time.sleep(min(0.05, remaining))
                except Exception as exc:
                    logger.warning("Stage payload get failed for %s: %s", get_key, exc)
                finally:
                    try:
                        connector.abandon_get(get_key)
                    except Exception as exc:
                        logger.warning("Stage payload claim retirement failed for %s: %s", get_key, exc)
        payload = self._broadcast_tp_payload_packet(result[0] if result else None, tensor_payload=True)
        if payload is None and self.is_data_transfer_rank():
            logger.warning("Stage payload %s was not delivered; caller must validate inline fallback", get_key)
        return payload

    def _return_stage_payload(
        self,
        req_id: str,
        tags: Mapping[str, object] | AdditionalInformationPayload | None,
        payload: OmniPayload,
    ) -> bool:
        """Keep the payload for the connector output instead of sending it if the tags ask for it."""
        if not returns_stage_payload(tags):
            return False
        with self._lock:
            self._run_stage_payloads[req_id] = OmniSerializer.serialize(payload)
        return True

    def _stage_full_payload_locked(self, req_id: str, payload: OmniPayload) -> None:
        """Cache a received full payload for recv_full_payload_inputs() to publish."""
        self._local_stage_payload_cache[req_id] = self._snapshot_payload(payload)
        # Publish full-payload readiness only after the aligned TP broadcast
        # path in recv_full_payload_inputs() has materialized the payload on all
        # local ranks. Publishing metadata / stage_recv from the background recv
        # thread can let the scheduler observe a request before the payload is
        # actually visible to the model thread.
        self._full_payload_pending_broadcast_req_ids.add(req_id)
        self._pending_load_reqs.pop(req_id, None)

    def _apply_staged_payloads_locked(self, staged_payloads: dict[str, Any]) -> None:
        for req_id, payload in staged_payloads.items():
            self._local_stage_payload_cache[req_id] = self._snapshot_payload(payload)

    def _snapshot_full_payload_results_locked(self) -> dict[str, Any] | None:
        if not self._full_payload_pending_broadcast_req_ids:
            return None
        results: dict[str, Any] = {}
        missing_req_ids: list[str] = []
        for req_id in tuple(self._full_payload_pending_broadcast_req_ids):
            payload = self._local_stage_payload_cache.get(req_id)
            if payload is None:
                missing_req_ids.append(req_id)
                continue
            results[req_id] = self._snapshot_payload(payload)
            # The caller clears this marker only after metadata extraction
            # validates, so an adapter failure leaves the receive retryable.
        if missing_req_ids:
            logger.warning(
                "[Stage-%s] _snapshot_full_payload_results_locked: "
                "pending full-payload reqs missing from local cache: %s",
                self._stage_id,
                missing_req_ids,
            )
        return results or None

    def _collect_async_chunk_fanout_packet_locked(self) -> dict[str, Any] | None:
        payload_req_ids = set(self._async_chunk_updated_req_ids)
        payload_req_ids.update(self._finished_load_reqs)
        payload_req_ids.update(self._chunk_finished_req_ids)
        payload_req_ids.update(self._local_request_metadata)
        if not (
            payload_req_ids or self._finished_load_reqs or self._chunk_finished_req_ids or self._local_request_metadata
        ):
            return None

        staged_payloads = {
            req_id: self._snapshot_payload(self._local_stage_payload_cache[req_id])
            for req_id in payload_req_ids
            if req_id in self._local_stage_payload_cache
        }
        packet = {
            "staged_payloads": staged_payloads,
            "request_metadata": dict(self._local_request_metadata),
            "newly_finished": set(self._finished_load_reqs),
            "chunk_finished": set(self._chunk_finished_req_ids),
        }

        self._async_chunk_updated_req_ids.clear()
        self._finished_load_reqs.clear()
        self._chunk_finished_req_ids.clear()
        self._local_request_metadata.clear()

        for req_id in packet["chunk_finished"]:
            if req_id not in self._local_stage_payload_cache:
                continue
            ext_req_id = self._request_ids_mapping.get(req_id, req_id)
            self._send_side_request_payload.pop(ext_req_id, None)
            if ext_req_id != req_id:
                self._send_side_request_payload.pop(req_id, None)

        return packet

    def _apply_async_chunk_fanout_packet(self, packet: dict[str, Any]) -> None:
        staged_payloads = packet.get("staged_payloads", {})
        chunk_finished = set(packet.get("chunk_finished", ()))
        with self._lock:
            self._apply_staged_payloads_locked(staged_payloads)
            for req_id in chunk_finished:
                self._pending_load_reqs.pop(req_id, None)
                self._chunk_stream_completed.add(req_id)

    #  Output aggregation
    # ------------------------------------------------------------------ #

    def get_omni_connector_output(self) -> OmniConnectorOutput:
        """Collect and reset transfer results for this execute_model cycle.

        ``request_metadata`` carries only lightweight scheduling metadata.
        Full payloads remain owned by the Model Runner local cache for all
        paths.
        """
        if not hasattr(self, "_lock"):
            return OmniConnectorOutput()
        drain_lock = getattr(self, "_omni_connector_output_drain_lock", None)
        if drain_lock is None:
            return self._drain_omni_connector_output()
        with drain_lock:
            return self._drain_omni_connector_output()

    @staticmethod
    def _connector_output_has_signals(output: OmniConnectorOutput) -> bool:
        return bool(
            output.chunk_ready_req_ids
            or output.chunk_finished_req_ids
            or output.request_metadata
            or output.kv_sent_req_ids
            or output.stage_recv_req_ids
            or output.stage_payloads
            or output.permanent_send_failures
            or output.permanent_recv_failures
        )

    def attach_omni_connector_output(self, result: Any | None) -> Any:
        omni_output = self.get_omni_connector_output()
        if not self._connector_output_has_signals(omni_output):
            return result

        from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

        base = result if result is not None else EMPTY_MODEL_RUNNER_OUTPUT
        if isinstance(base, OmniModelRunnerOutput):
            return replace(base, omni_connector_output=omni_output)
        if isinstance(base, ModelRunnerOutput):
            # ModelRunnerOutput is a slots dataclass upstream; rebuild the copy as
            # omni's runner-output subclass, which declares the connector field.
            field_values = {f.name: getattr(base, f.name) for f in dataclasses_fields(ModelRunnerOutput)}
            return OmniModelRunnerOutput(**field_values, omni_connector_output=omni_output)
        wrapped = copy(base)
        wrapped.omni_connector_output = omni_output
        return wrapped

    # ------------------------------------------------------------------ #
    #  Properties for compatibility with custom_process funcs that access
    #  transfer_manager.put_req_chunk / request_payload / code_prompt_token_ids
    # ------------------------------------------------------------------ #

    @property
    def put_req_chunk(self) -> dict[str, int]:
        return self._put_req_chunk

    @property
    def ramp_chunk_count(self) -> dict[str, int]:
        return self._ramp_chunk_count

    @property
    def request_payload(self) -> dict[str, dict[str, Any]]:
        return self._send_side_request_payload

    @request_payload.setter
    def request_payload(self, value: dict[str, dict[str, Any]]) -> None:
        self._send_side_request_payload = value

    @property
    def code_prompt_token_ids(self) -> dict[str, list[list[int]]]:
        return self._code_prompt_token_ids

    @property
    def connector(self) -> Any | None:
        return self._omni_connector

    # ------------------------------------------------------------------ #
    #  full_payload_mode (recv_full_payload_inputs / send_full_payload_outputs)
    # ------------------------------------------------------------------ #

    def recv_full_payload_inputs(self, scheduler_output: Any) -> dict[str, Any] | None:
        """Check for incoming full_payload_mode stage inputs (non-blocking).

        Returns a dict mapping ``request_id -> engine_inputs`` for data
        that has arrived, or ``None`` if nothing is ready.  Stores full
        payloads in the local cache and extracts scheduling metadata.
        """
        # Fast path: when TP is trivial (no peer ranks waiting on a broadcast)
        # and the bg recv thread has not staged anything, skip the lock + TP
        # broadcast cycle entirely. _broadcast_tp_payload_packet already
        # returns its input unchanged under the same world_size<=1 condition,
        # so the original code path was a no-op here on every empty step.
        tp_group = self._get_local_tp_group()
        if (
            tp_group is None or getattr(tp_group, "world_size", 1) <= 1
        ) and not self._full_payload_pending_broadcast_req_ids:
            return None
        is_data_transfer_rank = self.is_data_transfer_rank()
        with self._lock:
            results = self._snapshot_full_payload_results_locked() if is_data_transfer_rank else None
        results = self._broadcast_tp_payload_packet(results)
        if not results:
            return None

        # Validate every update before committing any one-shot readiness state.
        request_metadata: dict[str, SchedulingMetadataUpdate] = {}
        for req_id, payload in results.items():
            update = self._extract_scheduling_metadata_update(payload)
            if update is not None:
                request_metadata[req_id] = update

        with self._lock:
            self._apply_staged_payloads_locked(results)
            self._local_request_metadata.update(request_metadata)
            self._stage_recv_req_ids.update(results)
            if is_data_transfer_rank:
                self._full_payload_pending_broadcast_req_ids.difference_update(results)
            for req_id in results:
                self._pending_load_reqs.pop(req_id, None)
        logger.debug(
            "[Stage-%s] recv_full_payload_inputs: consumed %s reqs: %s, stage_recv_req_ids now=%s",
            self._stage_id,
            len(results),
            list(results.keys()),
            self._stage_recv_req_ids,
        )
        return results

    def _get_model_config(self) -> Any:
        model_config = getattr(self, "model_config", None)
        if model_config is not None:
            return model_config
        return getattr(getattr(self, "vllm_config", None), "model_config", None)

    @staticmethod
    def _new_full_payload_accumulator(output: dict[str, Any]):
        chunks: dict[str, list[torch.Tensor]] = {}
        latest: dict[str, Any] = {}
        rows: dict[str, int] = {}
        for k, v in output.items():
            if _is_full_payload_row_tensor(k, v):
                chunks[k] = [v]
                rows[k] = int(v.shape[0])
            else:
                latest[k] = v
        return chunks, latest, rows

    @staticmethod
    def _materialize_full_payload_entry(entry):
        if len(entry) == 2:
            return entry
        chunks, latest, _rows, request = entry
        output = dict(latest)
        for k, tensors in chunks.items():
            if tensors:
                output[k] = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
        return output, request

    def _resolve_full_payload_replace_keys(self) -> frozenset[str]:
        """Per-model REPLACE-key set for the full-payload accumulator.

        Looked up from the stage-input-processor module that ships the model's sync builder
        (`model_config.custom_process_input_func.__module__`).  The module
        declares ``_FULL_PAYLOAD_REPLACE_KEYS: frozenset[str]``; if absent,
        returns the empty set.

        Cached per instance.  Keys in this set use REPLACE semantics in the
        accumulator (subsequent emissions discard prior chunks) instead of
        the default CONCAT semantics.  Use for tensors that carry the full
        result so far rather than per-step deltas (e.g. ``model_outputs``).
        """
        cached = getattr(self, "_full_payload_replace_keys_cached", None)
        if cached is not None:
            return cached
        proc = getattr(self, "_custom_process_func", None)
        if proc is None:
            self._full_payload_replace_keys_cached = frozenset()
            return self._full_payload_replace_keys_cached
        module_name = getattr(proc, "__module__", None)
        if module_name is None:
            self._full_payload_replace_keys_cached = frozenset()
            return self._full_payload_replace_keys_cached
        try:
            import sys as _sys

            mod = _sys.modules.get(module_name) or importlib.import_module(module_name)
            keys: Any = getattr(mod, "_FULL_PAYLOAD_REPLACE_KEYS", frozenset())
        except ImportError:
            logger.debug(
                "Could not import stage input processor module %s while resolving "
                "_FULL_PAYLOAD_REPLACE_KEYS; using CONCAT semantics for all keys.",
                module_name,
                exc_info=True,
            )
            keys = frozenset()
        if not isinstance(keys, (frozenset, set)):
            logger.debug(
                "Ignoring non-set _FULL_PAYLOAD_REPLACE_KEYS from %s: %s",
                module_name,
                type(keys).__name__,
            )
            keys = frozenset()
        self._full_payload_replace_keys_cached = frozenset(keys)
        logger.debug(
            "Resolved _FULL_PAYLOAD_REPLACE_KEYS for %s: %s",
            module_name,
            sorted(self._full_payload_replace_keys_cached),
        )
        return self._full_payload_replace_keys_cached

    def _full_payload_token_ends_map(self) -> dict[str, dict[str, int]]:
        ends = getattr(self, "_full_payload_token_ends", None)
        if ends is None:
            ends = {}
            self._full_payload_token_ends = ends
        return ends

    def _drop_full_payload_token_end(self, req_id: str) -> None:
        ends = getattr(self, "_full_payload_token_ends", None)
        if ends is not None:
            ends.pop(req_id, None)

    def _reconcile_full_payload_output(
        self,
        req_id: str,
        output: dict[str, Any],
        token_range: tuple[int, int],
        replace_keys: frozenset[str],
        prefix_cache_keys: frozenset[str],
    ) -> dict[str, Any]:
        """Keep previously emitted positions when an AR step replays a prefix."""
        start, end = token_range
        token_ends = self._full_payload_token_ends_map().setdefault(req_id, {})
        reconciled: dict[str, Any] = {}
        for key, value in output.items():
            if value is None:
                continue
            previous_end = token_ends.get(key)
            if previous_end is not None:
                if end <= previous_end:
                    continue
                if _is_full_payload_row_tensor(key, value) and key not in replace_keys:
                    num_rows = int(value.shape[0])
                    # Only cache-merged token-aligned tensors carry rows before this step.
                    row_start = end - num_rows if key in prefix_cache_keys else start
                    overlap = previous_end - row_start
                    if overlap > 0:
                        if num_rows != end - row_start:
                            raise ValueError(
                                f"Cannot reconcile replayed full payload {key!r} for {req_id!r}: "
                                f"{num_rows} rows do not align with token range [{row_start}, {end})."
                            )
                        # Drop the replayed prefix so the accumulator retains only the new suffix.
                        value = value[overlap:].clone()
            reconciled[key] = value
        token_ends.update({key: end for key in reconciled})
        return reconciled

    def accumulate_full_payload_output(
        self,
        req_id: str,
        pooler_output: Any,
        request: Any,
        *,
        token_range: tuple[int, int] | None = None,
        prefix_cache_keys: frozenset[str] = frozenset(),
    ) -> None:
        """Accumulate pooler_output for a request across steps (full_payload_mode).

        Per-token tensors (2-D+, matching trailing dims) and the 1-D codec
        validity mask are concatenated along dim-0. Scalar / global tensors
        are replaced with the latest value.

        AR callers provide the executed input-token range [start, end).
        ``prefix_cache_keys`` identifies token-aligned tensors that the prefix
        cache merged, which may include rows before this step. Previously
        emitted positions survive preemption: replayed prefixes are skipped
        and only a new suffix is appended. A partially overlapping
        non-token-aligned tensor raises, because its rows cannot be sliced by
        token position. One-shot generation outputs omit ``token_range`` and
        keep the append/replace policy below.

        Note: codec rows are NOT filtered for zero placeholders here. The
        downstream consumer ``_extract_qwen3_full_payload_codec_rows`` crops
        codec rows using ``output_token_ids`` as the authoritative source,
        which makes any sender-side zero filtering redundant. Skipping the
        sender-side ``t.any()`` scan also avoids a per-tensor GPU->CPU device
        sync that stalled the decode pipeline.

        The data is actually sent when ``flush_full_payload_outputs`` is called
        with the finished request IDs from the next scheduler cycle.
        """
        replace_keys = self._resolve_full_payload_replace_keys()
        existing = self._pending_full_payload_send.get(req_id)
        if token_range is not None:
            if existing is None:
                self._drop_full_payload_token_end(req_id)
            pooler_output = self._reconcile_full_payload_output(
                req_id, pooler_output, token_range, replace_keys, prefix_cache_keys
            )
            if not pooler_output:
                return

        if existing is None:
            chunks, latest, rows = self._new_full_payload_accumulator(pooler_output)
            self._pending_full_payload_send[req_id] = (chunks, latest, rows, request)
            return

        if len(existing) == 2:
            chunks, latest, rows = self._new_full_payload_accumulator(existing[0])
        else:
            chunks, latest, rows, _ = existing

        for k, v in pooler_output.items():
            if v is None:
                continue
            if k in replace_keys:
                # Explicit REPLACE semantics: the new value supersedes any
                # prior chunks (e.g. `model_outputs` carries the full result
                # so far, not an appendable per-step delta).
                latest.pop(k, None)
                if _is_full_payload_row_tensor(k, v):
                    chunks[k] = [v]
                    rows[k] = int(v.shape[0])
                else:
                    chunks.pop(k, None)
                    rows.pop(k, None)
                    latest[k] = v
                continue
            if _is_full_payload_row_tensor(k, v):
                if k in chunks and chunks[k] and v.shape[1:] == chunks[k][0].shape[1:]:
                    chunks[k].append(v)
                    rows[k] += int(v.shape[0])
                else:
                    latest.pop(k, None)
                    chunks[k] = [v]
                    rows[k] = int(v.shape[0])
            else:
                chunks.pop(k, None)
                rows.pop(k, None)
                latest[k] = v

        self._pending_full_payload_send[req_id] = (chunks, latest, rows, request)

    def flush_full_payload_outputs(self, finished_req_ids: set[str]) -> None:
        """Send accumulated full-payload outputs for finished requests."""
        pending_req_ids = set(self._pending_full_payload_send.keys())
        if not (finished_req_ids & pending_req_ids):
            return

        logger.debug(
            "[Stage-%s] flush_full_payload_outputs: finished_req_ids=%s, pending=%s",
            self._stage_id,
            finished_req_ids,
            list(self._pending_full_payload_send.keys()),
        )
        to_send: dict[str, tuple[Any, Any]] = {}
        for req_id in finished_req_ids:
            entry = self._pending_full_payload_send.pop(req_id, None)
            self._drop_full_payload_token_end(req_id)
            if entry is not None:
                to_send[req_id] = self._materialize_full_payload_entry(entry)
        logger.debug("[Stage-%s] flush_full_payload_outputs: to_send=%s", self._stage_id, list(to_send.keys()))
        if to_send:
            self.send_full_payload_outputs(scheduler_output=None, outputs=to_send)

    def send_full_payload_outputs(
        self,
        scheduler_output: Any,
        outputs: dict[str, tuple[Any, Any] | Any],
    ) -> list[str]:
        """Send full_payload stage outputs to the next stage via connector.

        Args:
            outputs: Mapping of ``req_id`` to either a
                ``(pooling_output, request)`` tuple (preferred) or a raw
                payload dict.  When a tuple is supplied the request object
                is forwarded to ``custom_process_stage_input_func``.

        Returns list of request IDs successfully enqueued.
        """
        if self._omni_connector is None:
            logger.debug("[Stage-%s] send_full_payload_outputs: connector is None, skip", self._stage_id)
            return []
        if not self.is_data_transfer_rank():
            logger.debug(
                "[Stage-%s] send_full_payload_outputs: not data_transfer_rank (rank=%s), skip",
                self._stage_id,
                self._local_rank,
            )
            return list(outputs.keys())
        sent_ids: list[str] = []
        next_stage_id = self._next_stage_id
        for req_id, value in outputs.items():
            if isinstance(value, tuple) and len(value) == 2:
                raw_output, request = value
            else:
                raw_output, request = value, None

            payload = raw_output
            if self._custom_process_func is not None:
                payload = self._build_custom_process_payload(
                    request_id=req_id,
                    request=request,
                    pooling_output=raw_output,
                )
                if payload is None:
                    continue
            if payload is None:
                logger.debug("[Stage-%s] send_full_payload_outputs: payload is None for %s", self._stage_id, req_id)
                continue
            # V1 request state only has decoded tags when the request carried some.
            if self._return_stage_payload(req_id, getattr(request, "additional_information_cpu", None), payload):
                continue
            if isinstance(payload, dict):
                audio_codes = self._payload_audio_codes(payload)
                if isinstance(audio_codes, torch.Tensor):
                    code_len = int(audio_codes.numel())
                elif hasattr(audio_codes, "__len__"):
                    code_len = len(audio_codes)
                else:
                    code_len = None
                raw_meta = payload.get("meta")
                meta = raw_meta if isinstance(raw_meta, dict) else {}
                logger.debug(
                    "[Stage-%s] send_full_payload_outputs: req=%s payload_keys=%s code_len=%s left_context_size=%s",
                    self._stage_id,
                    req_id,
                    sorted(payload.keys()),
                    code_len,
                    meta.get("left_context_size"),
                )

            external_req_id = self._resolve_external_req_id(request, req_id)
            chunk_id = self._put_req_chunk[req_id]
            self._put_req_chunk[req_id] += 1
            self._ramp_chunk_count[req_id] += 1
            connector_put_key = f"{external_req_id}_{self._stage_id}_{chunk_id}"

            logger.debug(
                "[Stage-%s] send_full_payload_outputs: enqueue req=%s put_key=%s next_stage=%s",
                self._stage_id,
                req_id,
                connector_put_key,
                next_stage_id,
            )
            task = {
                "stage_id": self._stage_id,
                "next_stage_id": next_stage_id,
                "put_key": connector_put_key,
                "data": payload,
                "request_id": req_id,
                "client_index": self._task_client_index(request),
            }
            with self._lock:
                self._pending_save_reqs.setdefault(req_id, deque()).append(task)
                self._pending_save_counts[req_id] += 1
            sent_ids.append(req_id)
        if sent_ids:
            self._save_work_available.set()
        return sent_ids

    # ------------------------------------------------------------------ #
    #  Streaming chunk mode  (recv_chunk / send_chunk)
    # ------------------------------------------------------------------ #

    def register_chunk_recv(self, request: Any) -> None:
        """Register a request for async chunk retrieval by the bg thread.

        Stage-0 has no upstream producer so this is a no-op there.
        Skips requests whose batch data has already been received to
        prevent the bg thread from polling for non-existent chunks.
        """
        if self._stage_id == 0:
            return
        request_id = request.request_id
        # Explicit external_req_id=None must fall back to request_id;
        # otherwise recv keys become `None_<stage>_<chunk>` and collide
        # across requests.
        ext = getattr(request, "external_req_id", None)
        self._request_ids_mapping[request_id] = ext if ext is not None else request_id
        with self._lock:
            if request_id in self._stage_recv_req_ids:
                return
            # Don't re-register if the finish sentinel was already received
            if request_id in self._chunk_stream_completed or request_id in getattr(self, "_paused_chunk_receivers", ()):
                return
            if isinstance(request.payload_sender_info, bytes):
                # The payload came on the request: stage it as if fetched, on the rank that fetches.
                if self.is_data_transfer_rank():
                    self._stage_full_payload_locked(request_id, OmniSerializer.deserialize(request.payload_sender_info))
                return
            self._pending_load_reqs[request_id] = request
            # Chunk streams reset their wait in the scheduling coordinator when a
            # chunk arrives. Starting one clock here fails a healthy stream
            # that simply runs longer than the timeout. Full payload has no
            # such reset: the clock covers the one get.
            if not self._async_chunk:
                self._recv_wait_since().setdefault(request_id, time.monotonic())
        self._work_available.set()

    def recv_chunk(self) -> dict[str, Any]:
        """Collect chunks received by the bg thread since last call.

        Returns a dict ``{request_id: chunk_payload}`` for newly arrived
        chunks.  Empty dict when nothing is ready.

        This method reads from ``_finished_load_reqs`` without clearing
        it -- ``get_omni_connector_output()`` is the sole consumer that
        drains and resets ``_finished_load_reqs`` at the end of each
        ``execute_model`` cycle.

        Returns **shallow copies** of the cached payloads so that the
        caller can read them without racing against the background recv
        thread, which may concurrently mutate the live cache entries via
        ``dict.update()``.
        """
        with self._lock:
            finished = set(self._finished_load_reqs)
            if not finished:
                return {}
            # Snapshot the payloads under the lock to avoid racing with
            # _poll_single_request which does existing.update(payload_data)
            # on the same dict objects.
            result = {}
            for rid in finished:
                payload = self._local_stage_payload_cache.get(rid)
                result[rid] = dict(payload) if isinstance(payload, dict) else payload

        self._chunk_ready_req_ids.update(finished)
        return result

    def send_chunk(
        self,
        request: Any,
        pooling_output: Any | None = None,
        *,
        propagate_errors: bool = False,
        wait_for_delivery: bool = False,
    ) -> bool:
        """Derive and enqueue one chunk for async sending.

        Payload extraction runs in the caller thread (via
        ``custom_process_stage_input_func``); the actual
        ``connector.put()`` is done by the background save thread.
        Non-KV data is identical across TP ranks; only rank 0 sends.
        """
        if self._omni_connector is None:
            logger.warning("[Stage-%s] send_chunk: connector is None", self._stage_id)
            return False
        if not self.is_data_transfer_rank():
            return True
        raw_req_id = getattr(request, "request_id", None) or getattr(request, "req_id", None)
        if not isinstance(raw_req_id, str):
            logger.warning("[Stage-%s] send_chunk: missing request_id", self._stage_id)
            return False
        request_id = self._resolve_external_req_id(request, raw_req_id)
        # Cache the internal→external mapping so that finish sentinels can
        # resolve the external ID even after the request is freed.
        if raw_req_id and raw_req_id != request_id:
            self._request_ids_mapping.setdefault(raw_req_id, request_id)
        chunk_id = self._put_req_chunk[request_id]

        payload_data = self._build_custom_process_payload(
            request_id=request_id,
            request=request,
            pooling_output=pooling_output,
            propagate_errors=propagate_errors,
        )
        if payload_data is None:
            if chunk_id == 0:
                logger.debug(
                    "[Stage-%s] send_chunk: payload is None for req=%s chunk=%s (process_func=%s)",
                    self._stage_id,
                    request_id,
                    chunk_id,
                    self._custom_process_func,
                )
            return False

        enqueued, completion = self._enqueue_chunk_payload(
            request,
            payload_data,
            wait_for_delivery=wait_for_delivery,
        )
        if enqueued and completion is not None:
            completion.wait()
        return enqueued

    # ------------------------------------------------------------------ #
    #  Background I/O threads
    # ------------------------------------------------------------------ #

    def _recv_loop(self) -> None:
        """Background thread: poll connector for incoming data.

        Drain chunks that are already queued, then wait. A request that just
        returned a chunk may already have the next one, so only those
        requests are polled again. A miss means that chunk is not in the
        connector yet; rescanning it opens a missing lock file and holds the
        GIL against the model thread for the whole burst. Requests registered
        during a burst join it on the next pass, and every
        ``_RECV_DRAIN_REPOLL_PASSES`` passes the requests that missed are
        polled again, so a long stream does not hold back another request's
        first or next chunk. The wait is also the
        recheck for a non-AR payload deferred until the scheduler takes the
        previous one.
        """
        _recv_poll_count = 0
        while not self._stop_event.is_set():
            snapshot = getattr(self._omni_connector, "get_wakeup_generation", None)
            generation = snapshot() if callable(snapshot) else None
            self._drain_recv_claim_abandons()
            with self._lock:
                pending_ids = list(self._pending_load_reqs.keys())

            if not pending_ids:
                self._work_available.wait(timeout=0.01)
                self._work_available.clear()
                continue

            _recv_poll_count += 1
            if _recv_poll_count % 5000 == 1:
                logger.debug(
                    "[Stage-%s] _recv_loop: polling %s pending reqs: %s (poll#%s)",
                    self._stage_id,
                    len(pending_ids),
                    pending_ids[:5],
                    _recv_poll_count,
                )

            known = set(pending_ids)
            active = pending_ids
            passes = 0
            while active and not self._stop_event.is_set():
                active = self._poll_pending_requests_once(active)
                if not active:
                    break
                passes += 1
                with self._lock:
                    if passes % _RECV_DRAIN_REPOLL_PASSES == 0:
                        polled = set(active)
                        joined = [req_id for req_id in self._pending_load_reqs if req_id not in polled]
                    else:
                        joined = [req_id for req_id in self._pending_load_reqs if req_id not in known]
                if joined:
                    known.update(joined)
                    active = [*active, *joined]

            if not self._stop_event.is_set():
                self._wait_for_next_payload(generation)

    def _wait_for_next_payload(self, generation: int | None) -> None:
        """Block until a new payload arrives, or until the recheck interval."""
        wait_for_change = getattr(self._omni_connector, "wait_for_change", None)
        if generation is not None and callable(wait_for_change):
            wait_for_change(generation, timeout=_RECV_POLL_S)
            return
        self._work_available.wait(timeout=_RECV_POLL_S)
        self._work_available.clear()

    _MAX_SEND_RETRIES = 3
    _MAX_SAVE_BATCH = 64

    _DEFERRED_WAKE_CACHE: dict[tuple[type, Any, Any], bool] = {}

    @classmethod
    def _connector_supports_deferred_wake(cls, connector: Any) -> bool:
        """Require a real connector protocol and compatible bound methods."""
        cache_key = None
        try:
            conn_type = type(connector)
            inst_dict = getattr(connector, "__dict__", None)
            has_override = isinstance(inst_dict, dict) and ("wake_receiver" in inst_dict or "put" in inst_dict)
            if not has_override:
                cache_key = (conn_type, getattr(conn_type, "wake_receiver", None), getattr(conn_type, "put", None))
                cached = cls._DEFERRED_WAKE_CACHE.get(cache_key)
                if cached is not None:
                    return cached
            if not callable(getattr(conn_type, "wake_receiver", None)):
                supported = False
            else:
                # Instance overrides can shadow either method. A generic **kwargs
                # signature (including a mock) is not an opt-in to deferred wakes.
                wake = inspect.signature(connector.wake_receiver, follow_wrapped=False)
                wake.bind("stage")
                if not any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in wake.parameters.values()):
                    supported = False
                else:
                    put = inspect.signature(connector.put, follow_wrapped=False)
                    param = put.parameters.get("wake")
                    if param is None or param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                        supported = False
                    else:
                        put.bind(from_stage="", to_stage="", put_key="", data=None, wake=False)
                        supported = True
        except Exception:
            # Introspection of a custom descriptor must not kill the save thread.
            supported = False
        if cache_key is not None:
            if len(cls._DEFERRED_WAKE_CACHE) >= 64:
                cls._DEFERRED_WAKE_CACHE.clear()
            cls._DEFERRED_WAKE_CACHE[cache_key] = supported
        return supported

    def _save_loop(self) -> None:
        """Send one chunk per request per pass, so retries stay ahead of later chunks."""
        cancelled: list[dict[str, Any]] = []
        while not self._stop_event.is_set():
            batch: list[dict[str, Any]] = []
            with self._lock:
                inline_in_flight = getattr(self, "_inline_in_flight_reqs", None)
                for req_id in list(self._pending_save_reqs):
                    if inline_in_flight and req_id in inline_in_flight:
                        continue
                    dq = self._pending_save_reqs.pop(req_id)
                    if dq:
                        batch.append(dq.popleft())
                    if dq:
                        # Rotate busy requests behind those outside this batch.
                        self._pending_save_reqs[req_id] = dq
                    if len(batch) >= self._MAX_SAVE_BATCH:
                        break

            if not batch:
                self._save_work_available.wait(timeout=0.01)
                self._save_work_available.clear()
                continue

            connector = self._omni_connector
            send = self._send_single_request
            defer_wake = (
                len(batch) > 1
                and getattr(send, "__func__", None) is _OmniConnectorPayloadTransportMixin._default_send_single_request
                and self._connector_supports_deferred_wake(connector)
            )
            pending_wakes: set[str] = set()
            completions: list[Any] = []
            try:
                for index, task in enumerate(batch):
                    if self._stop_event.is_set():
                        cancelled.extend(batch[index:])
                        break
                    send_error = None
                    try:
                        if defer_wake:
                            success = send(task, pending_wakes=pending_wakes, deferred_completions=completions)
                        else:
                            success = send(task)
                    except Exception as error:
                        success = False
                        send_error = error
                        logger.exception("Error saving data for %s", task.get("request_id"))
                    if not success:
                        self._requeue_or_drop_failed_send(
                            task, error=send_error, deferred_completions=completions if defer_wake else None
                        )
            except BaseException:
                # The batch was removed from _pending_save_reqs before any
                # sends ran. Stop the worker after returning every unhandled
                # task to the cancellation path so pending counts and tickets
                # cannot remain stranded when a connector or callback raises
                # a thread-level BaseException.
                cancelled.extend(batch[index:])
                self._stop_event.set()
            finally:
                for to_stage in pending_wakes:
                    try:
                        connector.wake_receiver(to_stage)
                    except BaseException:
                        self._stop_event.set()
                        logger.warning("Deferred wake_receiver failed for stage %s", to_stage, exc_info=True)
                for completion in completions:
                    try:
                        self._finish_send_completion(completion)
                    except BaseException:
                        self._stop_event.set()
                        logger.warning("Deferred connector completion failed", exc_info=True)

        # MRv2 already cancels its tickets on shutdown. Ordinary synchronous
        # waiters also need a terminal result, including retries left in the queue.
        with self._lock:
            cancelled.extend(task for queue in self._pending_save_reqs.values() for task in queue)
            self._pending_save_reqs.clear()
        for task in cancelled:
            self._decrement_pending_save_count(task["request_id"])
            completion = task.get("completion")
            if completion is not None:
                try:
                    completion.set_error(RuntimeError("Connector stopped before delivery"))
                except BaseException:
                    logger.exception("Error cancelling connector delivery")

    @staticmethod
    def _finish_send_completion(completion: Any, deferred: list[Any] | None = None) -> None:
        if completion is None:
            return
        if deferred is not None:
            deferred.append(completion)
            return
        try:
            completion.set_result()
        except Exception:
            # A callback error must not retry an already published key or
            # prevent the remaining tickets in the cohort from completing.
            logger.exception("Error completing connector delivery")

    def _on_permanent_send_failure(self, req_id: str) -> None:
        """Hook for subclasses to suppress further sends for a failed request."""

    def _record_permanent_send_failure(self, req_id: str, client_index: int, reason: str) -> None:
        sink = getattr(self, "_omni_connector_output_sink", None)
        if sink is not None:
            try:
                sink(OmniConnectorOutput(permanent_send_failures={req_id: (client_index, reason)}))
                return
            except Exception:
                logger.exception("Connector output sink failed for send give-up %s", req_id)
        with self._lock:
            self._permanent_send_failure_map().setdefault(req_id, (client_index, reason))

    def _permanent_send_failure_map(self) -> dict[str, tuple[int, str]]:
        failures = getattr(self, "_permanent_send_failures", None)
        if failures is None:
            failures = {}
            self._permanent_send_failures = failures
        return failures

    def _permanent_recv_failure_map(self) -> dict[str, tuple[int, str]]:
        failures = getattr(self, "_permanent_recv_failures", None)
        if failures is None:
            failures = {}
            self._permanent_recv_failures = failures
        return failures

    def _recv_wait_since(self) -> dict[str, float]:
        waits = getattr(self, "_recv_waiting_since", None)
        if waits is None:
            waits = {}
            self._recv_waiting_since = waits
        return waits

    def _clear_recv_delivery_state(self, req_id: str) -> None:
        # A sender never starts a recv clock. Creating the map here would
        # attach it to every finished request, including stage 0.
        waits = getattr(self, "_recv_waiting_since", None)
        if waits is not None:
            waits.pop(req_id, None)
        super()._clear_recv_delivery_state(req_id)

    def _full_payload_recv_deadline(self, req_id: str) -> float | None:
        timeout_s = self._input_wait_timeout_s()
        if timeout_s <= 0:
            return None
        with self._lock:
            started = self._recv_wait_since().get(req_id)
        if started is None:
            return None
        return started + timeout_s

    def _input_wait_timeout_s(self) -> float:
        global _INPUT_WAIT_TIMEOUT_MODULE
        if _INPUT_WAIT_TIMEOUT_MODULE is None:
            from vllm_omni.core.sched import omni_scheduler_mixin as module

            _INPUT_WAIT_TIMEOUT_MODULE = module
        return float(_INPUT_WAIT_TIMEOUT_MODULE.DEFAULT_INPUT_WAIT_TIMEOUT_S)

    def _expire_recv_if_needed(self, req_id: str) -> bool:
        """Stop polling a receive that has waited past the stage-input deadline."""
        timeout_s = self._input_wait_timeout_s()
        if timeout_s <= 0:
            return False
        with self._lock:
            started = self._recv_wait_since().get(req_id)
        if started is None or time.monotonic() - started < timeout_s:
            return False
        # The previous poll may have returned before this deadline and left a
        # read claim on this thread. Drop it here; the post-get path only
        # abandons when the get itself observes the deadline.
        self._abandon_recv_claim(req_id)
        self._record_permanent_recv_failure(
            req_id,
            f"timed out waiting for connector input after {timeout_s:g}s",
        )
        return True

    def _remember_recv_claim_key(self, req_id: str, connector_get_key: str | None) -> bool:
        """Save the claim key only if this receive is still pending.

        Returns False when runner cleanup already dropped the receive. The
        caller must skip the connector get in that case so a late empty get
        cannot leave a claim that neither expiry nor the abandon queue will
        see.
        """
        with self._lock:
            pending = getattr(self, "_pending_load_reqs", None)
            if pending is None or req_id not in pending:
                return False
            if connector_get_key:
                claim_keys = getattr(self, "_active_recv_claim_keys", None)
                if claim_keys is None:
                    claim_keys = self._active_recv_claim_keys = {}
                claim_keys[req_id] = connector_get_key
            return True

    def _drain_recv_claim_abandons(self) -> None:
        """Drop queued read claims on the receive thread."""
        connector = getattr(self, "_omni_connector", None)
        abandon = getattr(connector, "abandon_get", None)
        if not callable(abandon):
            with self._lock:
                self._recv_claim_abandons.clear()
            return
        while True:
            with self._lock:
                if not self._recv_claim_abandons:
                    return
                connector_get_key = self._recv_claim_abandons.popleft()
            try:
                abandon(connector_get_key)
            except Exception:
                logger.debug("abandon_get failed for %s", connector_get_key, exc_info=True)

    def _abandon_recv_claim(self, req_id: str) -> None:
        """Drop this thread's unresolved read claim for one request."""
        connector = getattr(self, "_omni_connector", None)
        abandon = getattr(connector, "abandon_get", None)
        if not callable(abandon):
            return
        with self._lock:
            connector_get_key = self._active_recv_claim_keys.pop(req_id, None)
        if not connector_get_key:
            request = self._pending_load_reqs.get(req_id)
            external_req_id = self._request_ids_mapping.get(req_id, req_id)
            chunk_id = self._get_req_chunk[req_id]
            _from_stage, _to_stage, connector_get_key, _metadata = self._stage_payload_recv_spec(
                external_req_id,
                str(self._stage_id - 1),
                str(self._stage_id),
                chunk_id,
                getattr(request, "payload_sender_info", None),
            )
        if not connector_get_key:
            return
        try:
            abandon(connector_get_key)
        except Exception:
            logger.debug("abandon_get failed for %s", connector_get_key, exc_info=True)

    def _record_permanent_recv_failure(self, req_id: str, reason: str) -> None:
        with self._lock:
            request = self._pending_load_reqs.pop(req_id, None)
            self._recv_wait_since().pop(req_id, None)
            stage_id = getattr(self, "_stage_id", "?")
            message = f"Stage-{stage_id} connector receive failed for request {req_id!r}: {reason}"
            self._permanent_recv_failure_map().setdefault(req_id, (self._task_client_index(request), message))
        logger.error("%s", message)

    @staticmethod
    def _task_client_index(request: Any | None) -> int:
        raw = getattr(request, "client_index", 0) if request is not None else 0
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0

    def _requeue_or_drop_failed_send(
        self,
        task: dict,
        *,
        error: BaseException | None = None,
        deferred_completions: list[Any] | None = None,
    ) -> None:
        """Re-enqueue a failed send task or drop it after max retries."""
        retry_count = task.get("_retry_count", 0) + 1
        req_id = task.get("request_id")
        if not isinstance(req_id, str):
            logger.error(
                "[Stage-%s] Failed send task is missing request_id; dropping it",
                getattr(self, "_stage_id", "?"),
            )
            return
        if error is not None:
            task["_last_send_error"] = error
        if retry_count <= self._MAX_SEND_RETRIES:
            task["_retry_count"] = retry_count
            logger.warning(
                "[Stage-%s] Re-enqueuing failed send for %s (retry %d/%d)",
                getattr(self, "_stage_id", "?"),
                req_id,
                retry_count,
                self._MAX_SEND_RETRIES,
            )
            with self._lock:
                dq = self._pending_save_reqs.setdefault(req_id, deque())
                dq.appendleft(task)
        else:
            cause = error or task.get("_last_send_error")
            stage_id = getattr(self, "_stage_id", "?")
            reason = (
                f"Stage-{stage_id} connector send failed permanently for "
                f"request {req_id!r}, key {task.get('put_key')!r} "
                f"after {self._MAX_SEND_RETRIES + 1} attempts"
            )
            if cause is not None:
                reason = f"{reason}: {type(cause).__name__}: {cause}"
            client_index = task.get("client_index", 0)
            try:
                client_index = int(client_index)
            except (TypeError, ValueError):
                client_index = 0
            self._record_permanent_send_failure(req_id, client_index, reason)
            logger.error(
                "[Stage-%s] Giving up on send for %s after %d retries",
                stage_id,
                req_id,
                self._MAX_SEND_RETRIES,
            )
            # The scheduler output above is the client-visible request error.
            # set_error() on an MRv2 ticket quarantines the stage and wait()
            # then escapes execute_model, so the engine dies before that
            # request error can be emitted.
            # A receiver waiting for the missing key cannot consume its suffix.
            with self._lock:
                suffix = self._pending_save_reqs.pop(req_id, ())
            for dropped in (task, *suffix):
                self._decrement_pending_save_count(req_id)
                self._finish_send_completion(dropped.get("completion"), deferred_completions)

    @staticmethod
    def _stage_payload_recv_spec(
        external_req_id: str,
        from_stage: str,
        to_stage: str,
        chunk_id: int = 0,
        sender_info: Any = None,
        handle: dict[str, Any] | None = None,
    ) -> tuple[str, str, str | None, dict[str, Any] | None]:
        """Resolve a connector-independent request key and transfer metadata."""
        metadata = None
        if isinstance(sender_info, dict):
            host = sender_info.get("host")
            port = sender_info.get("zmq_port")
            if host and port:
                metadata = {"source_host": str(host), "source_port": int(port)}
        if isinstance(handle, dict):
            return (
                str(handle.get("from_stage", from_stage)),
                str(handle.get("to_stage", to_stage)),
                handle.get("key"),
                handle.get("metadata") or metadata,
            )
        return str(from_stage), str(to_stage), f"{external_req_id}_{from_stage}_{chunk_id}", metadata

    def _is_atomic_local_shm_recv_connector(self, connector: Any) -> bool:
        if connector is None or not getattr(connector, "_atomic_dir", None):
            return False
        from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

        return (
            type(connector) is SharedMemoryConnector
            and "get" not in vars(connector)
            and "_consume_atomic" not in vars(connector)
            and getattr(self._poll_single_request, "__func__", None)
            is _OmniConnectorPayloadTransportMixin._poll_single_request
            and getattr(self._recv_async_chunk_result, "__func__", None)
            is _OmniConnectorPayloadTransportMixin._recv_async_chunk_result
            and getattr(self._recv_full_payload_result, "__func__", None)
            is _OmniConnectorPayloadTransportMixin._recv_full_payload_result
            and getattr(self._get_stage_payload, "__func__", None)
            is _OmniConnectorPayloadTransportMixin._get_stage_payload
        )

    def _poll_single_request(
        self,
        req_id: str,
        *,
        publish_ready: bool = True,
        _ready_atomic_names: set[str] | None = None,
    ) -> bool:
        """Poll connector for one chunk of a request (non-blocking)."""
        connector = self._omni_connector
        if connector is None:
            return False

        if self._async_chunk and self._model_mode != "ar":
            with self._lock:
                staged_payload = self._local_stage_payload_cache.get(req_id)
                metadata_in_flight = req_id in self._local_request_metadata
                scheduler_wakeup_pending = req_id in self._finished_load_reqs
                pending_generation_hold = req_id in getattr(self, "_pending_generation_recv_hold", ())
            if (
                self._payload_is_consumable(staged_payload)
                or metadata_in_flight
                or scheduler_wakeup_pending
                or pending_generation_hold
            ):
                logger.debug(
                    "[Stage-%s] delaying recv for req=%s until staged async payload is handed to scheduler",
                    self._stage_id,
                    req_id,
                )
                return False

        target_stage_id = self._stage_id - 1
        chunk_id = self._get_req_chunk[req_id]
        external_req_id = self._request_ids_mapping.get(req_id, req_id)
        request = self._pending_load_reqs.get(req_id)
        from_stage, to_stage, connector_get_key, metadata = self._stage_payload_recv_spec(
            external_req_id,
            str(target_stage_id),
            str(self._stage_id),
            chunk_id,
            getattr(request, "payload_sender_info", None),
        )
        if (
            _ready_atomic_names is not None
            and connector_get_key is not None
            and connector.atomic_segment_digest(connector_get_key) not in _ready_atomic_names
        ):
            return False
        # Retain the key before get: a lost handshake reply leaves a claim on
        # this thread, and runner cleanup may remove the pending receive before
        # the next poll can recompute the key. Recheck pending under the same
        # lock; if cleanup already won, skip the get entirely.
        if not self._remember_recv_claim_key(req_id, connector_get_key):
            return False

        if self._async_chunk:
            result = self._recv_async_chunk_result(
                connector,
                from_stage,
                to_stage,
                connector_get_key,
                metadata,
            )
        else:
            deadline = self._full_payload_recv_deadline(req_id)
            result = self._recv_full_payload_result(
                connector,
                from_stage,
                to_stage,
                connector_get_key,
                metadata,
                deadline,
            )
            if result is None and deadline is not None and time.monotonic() >= deadline and connector_get_key:
                # The read stopped at the request deadline. Drop its claim so a
                # later poll cannot publish the buffer after the request fails.
                self._abandon_recv_claim(req_id)

        if result is None:
            return False

        with self._lock:
            self._active_recv_claim_keys.pop(req_id, None)

        payload_data, _size = result
        if not payload_data:
            return False
        if isinstance(payload_data, dict):
            logger.debug(
                "[Stage-%s] recv_chunk_result: req=%s ext=%s key=%s keys=%s finished=%s",
                self._stage_id,
                req_id,
                external_req_id,
                connector_get_key,
                sorted(payload_data.keys()),
                self._payload_finished(payload_data),
            )

        with self._lock:
            if self._async_chunk and request is not None and req_id not in self._pending_load_reqs:
                # A connector get can return after cancellation removed its
                # receiver. Do not recreate delivery state for that request.
                return False
            self._get_req_chunk[req_id] += 1

        if self._async_chunk:
            is_finished = self._payload_finished(payload_data)
            segment_finished = getattr(self, "_native_resumable", False) and self._payload_segment_finished(
                payload_data
            )
            incoming_payload_consumable = self._payload_is_consumable(payload_data)
            incoming_meta = payload_data.get("meta", {}) if isinstance(payload_data, dict) else {}
            replace_prompt = bool(
                getattr(self, "_native_resumable", False) and incoming_meta.get("replace_streaming_prompt")
            )

            if self._model_mode != "ar":
                new_ids = self._payload_audio_codes(payload_data)
                if not self._payload_value_has_content(new_ids) and not (is_finished or segment_finished):
                    return False
                payload_consumable = self._payload_is_consumable(payload_data)

            with self._lock:
                if request is not None and req_id not in self._pending_load_reqs:
                    # Receive may overlap cancellation; do not republish
                    # readiness after the request was torn down.
                    return False
                if self._model_mode == "ar":
                    # Accumulation, staging, and model-side consume/ack share
                    # this lock. Keeping the transition atomic prevents the
                    # model thread from clearing a just-merged decode span
                    # before the recv thread publishes it to the local cache.
                    payload_data = self._accumulate_payload(external_req_id, payload_data)
                    payload_consumable = incoming_payload_consumable
                if segment_finished:
                    self._paused_chunk_receivers.add(req_id)
                    self._pending_load_reqs.pop(req_id, None)
                if is_finished:
                    self._chunk_finished_req_ids.add(req_id)
                    self._chunk_stream_completed.add(req_id)
                # Local cache (RFC §2.4) — merge, don't replace, so that
                # earlier chunk keys (e.g. thinker_prefill_embeddings from
                # chunk 0) are not overwritten by later chunks.
                existing = self._local_stage_payload_cache.get(req_id)
                if existing is not None and isinstance(existing, dict) and isinstance(payload_data, dict):
                    existing.update(payload_data)
                else:
                    self._local_stage_payload_cache[req_id] = payload_data
                self._async_chunk_updated_req_ids.add(req_id)
                metadata_payload = (
                    payload_data
                    if self._model_mode != "ar" or not getattr(self, "_native_resumable", False)
                    else {"meta": incoming_meta}
                )
                update = self._extract_scheduling_metadata_update(metadata_payload)
                if segment_finished or replace_prompt:
                    update = replace(
                        update or SchedulingMetadataUpdate(),
                        segment_finished=segment_finished,
                        replace_prompt=replace_prompt,
                    )
                if (
                    getattr(self, "_native_resumable", False)
                    and self._model_mode != "ar"
                    and (is_finished or segment_finished)
                    and not payload_consumable
                ):
                    # A boundary-only message must retire without decoding a dummy codec frame.
                    update = replace(update or SchedulingMetadataUpdate(), prompt_token_ids=())
                if update is not None:
                    previous = self._local_request_metadata.get(req_id)
                    if previous is not None and previous.replace_prompt:
                        update = replace(update, replace_prompt=True, resize_prompt_to=previous.resize_prompt_to)
                    self._local_request_metadata[req_id] = update
                # A finish-only sentinel still needs one terminal wake-up so
                # the downstream stage can sync the merged local payload and
                # flush/finish even when the last recv carries no new
                # consumable chunk bytes.
                if payload_consumable or is_finished or segment_finished:
                    self._finished_load_reqs.add(req_id)
                if is_finished and not payload_consumable:
                    logger.debug(
                        "[Stage-%s] finish sentinel arrived for req=%s without new consumable payload",
                        self._stage_id,
                        req_id,
                    )
                elif not payload_consumable:
                    logger.debug(
                        "[Stage-%s] req=%s received metadata-only / non-consumable async payload; delaying wake-up",
                        self._stage_id,
                        req_id,
                    )
                if is_finished:
                    self._pending_load_reqs.pop(req_id, None)
        else:
            # full_payload_mode: the complete payload arrives in a single get(),
            # so always unregister immediately.
            if isinstance(payload_data, dict):
                engine_inputs = payload_data.get("engine_inputs", payload_data)
            else:
                engine_inputs = payload_data
            with self._lock:
                self._stage_full_payload_locked(req_id, engine_inputs)
            logger.debug(
                "[Stage-%s] full_payload recv complete: req=%s key=%s payload_type=%s",
                self._stage_id,
                req_id,
                connector_get_key,
                type(engine_inputs).__name__,
            )

        if publish_ready and self._async_chunk and (payload_consumable or is_finished or segment_finished):
            self.publish_omni_connector_output_to_sink()
        logger.debug("[Stage-%s] Received data for key %s", self._stage_id, connector_get_key)
        return True

    def _build_custom_process_payload(
        self,
        request_id: str | None,
        request: Any | None,
        pooling_output: Any | None,
        *,
        propagate_errors: bool = False,
    ) -> Any | None:
        """Run the custom process hook with a best-effort finished kwarg."""
        if self._custom_process_func is None:
            return None

        payload_kwarg = getattr(self, "_custom_process_payload_kwarg", None)
        if payload_kwarg is None:
            payload_kwarg = self._connector_payload_kwarg(self._custom_process_func)
            self._custom_process_payload_kwarg = payload_kwarg
        if payload_kwarg is None:
            message = f"custom process hook {self._custom_process_func} has no connector payload argument"
            logger.error(message)
            if propagate_errors:
                raise RuntimeError(message)
            return None

        kwargs = {
            "transfer_manager": self,
            payload_kwarg: pooling_output,
            "request": request,
        }
        # The signature check is cached at initialization; never re-inspect
        # the hook for every request of every model step.
        supports_is_finished = getattr(self, "_custom_process_supports_is_finished", None)
        if supports_is_finished is None:
            supports_is_finished = self._custom_process_supports_is_finished_kwarg()
            self._custom_process_supports_is_finished = supports_is_finished
        is_finished_fn = getattr(request, "is_finished", None)
        if callable(is_finished_fn):
            try:
                if supports_is_finished is not False:
                    kwargs["is_finished"] = bool(is_finished_fn())
            except Exception:
                logger.debug("request.is_finished() failed for %s", request_id, exc_info=True)
                if propagate_errors:
                    raise

        if request is not None and hasattr(request, "is_segment_finished"):
            if supports_is_finished is not False:
                kwargs["is_finished"] = kwargs.get("is_finished", False) or request.is_segment_finished
            if "new_token_ids" in inspect.signature(self._custom_process_func).parameters:
                kwargs["new_token_ids"] = request.sampled_token_ids
        try:
            return self._custom_process_func(**kwargs)
        except OmniClientError as exc:
            logger.warning("custom_process_stage_input_func rejected chunk %s: %s", request_id, exc)
            if propagate_errors:
                raise
            return None
        except TypeError as exc:
            if "is_finished" not in kwargs or not self._is_unexpected_is_finished_kwarg_error(exc):
                logger.exception("custom_process_stage_input_func failed for chunk %s", request_id)
                if propagate_errors:
                    raise
                return None
            kwargs.pop("is_finished", None)
            try:
                return self._custom_process_func(**kwargs)
            except OmniClientError as exc:
                logger.warning("custom_process_stage_input_func rejected chunk %s: %s", request_id, exc)
                if propagate_errors:
                    raise
                return None
            except Exception:
                logger.exception("custom_process_stage_input_func failed for chunk %s", request_id)
                if propagate_errors:
                    raise
                return None
        except Exception:
            logger.exception("custom_process_stage_input_func failed for chunk %s", request_id)
            if propagate_errors:
                raise
            return None

    def _custom_process_supports_is_finished_kwarg(self) -> bool | None:
        """Return whether the custom process hook accepts `is_finished`."""
        if self._custom_process_func is None:
            return None
        try:
            signature = inspect.signature(self._custom_process_func)
        except (TypeError, ValueError):
            return None

        for param in signature.parameters.values():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                return True

        is_finished_param = signature.parameters.get("is_finished")
        if is_finished_param is None:
            return False
        return is_finished_param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )

    @staticmethod
    def _is_unexpected_is_finished_kwarg_error(exc: TypeError) -> bool:
        message = str(exc)
        return (
            "unexpected keyword argument 'is_finished'" in message
            or 'unexpected keyword argument "is_finished"' in message
            or "positional-only arguments passed as keyword arguments: 'is_finished'" in message
        )

    def _send_single_request(
        self,
        task: dict,
        *,
        pending_wakes: set[str] | None = None,
        deferred_completions: list[Any] | None = None,
    ) -> bool:
        """Send one queued task via connector.put().

        Returns True when the task is consumed, either by a successful send or
        because its delivery completion was already terminal.  On transport
        failure (put() raises or returns ``success=False``), returns False
        **without** decrementing ``_pending_save_counts`` so the caller can
        retry or clean up.
        """
        connector = self._omni_connector
        if connector is None:
            return True

        request_id = task["request_id"]
        payload_data = task.get("data")
        if payload_data is None and task.get("request") is not None:
            payload_data = self._build_custom_process_payload(
                request_id=request_id,
                request=task.get("request"),
                pooling_output=task.get("pooling_output"),
            )
        put_key = task.get("put_key")
        completion = task.get("completion")
        if completion is not None and not completion.mark_in_flight():
            # MRv2 marks the ticket in flight on the first attempt. A retry of
            # that same ticket is still this send, not a finished delivery.
            state = getattr(completion, "state", None)
            if getattr(state, "name", None) != "IN_FLIGHT":
                logger.debug(
                    "[Stage-%s] Skipping terminal connector delivery: put_key=%s",
                    task["stage_id"],
                    put_key,
                )
                self._decrement_pending_save_count(request_id)
                return True

        to_stage = str(task["next_stage_id"])
        success, _size, _metadata = connector.put(
            from_stage=str(task["stage_id"]),
            to_stage=to_stage,
            put_key=put_key,
            data=payload_data,
            **({"wake": False} if pending_wakes is not None else {}),
        )
        logger.debug(
            "[Stage-%s] _send_single_request: put_key=%s success=%s size=%s",
            task["stage_id"],
            put_key,
            success,
            _size,
        )

        if not success:
            return False

        if pending_wakes is not None:
            pending_wakes.add(to_stage)
        self._decrement_pending_save_count(request_id)
        self._finish_send_completion(completion, deferred_completions)
        return True

    # Keep the original identity even when the mixin itself is monkeypatched.
    _default_send_single_request = _send_single_request

    def _decrement_pending_save_count(self, request_id: str) -> None:
        """Decrement pending save count and run deferred cleanup if zero."""
        cleanup_req_id = None
        with self._lock:
            remaining = self._pending_save_counts.get(request_id, 0)
            if remaining > 1:
                self._pending_save_counts[request_id] = remaining - 1
            elif remaining == 1:
                self._pending_save_counts.pop(request_id, None)
                if request_id in self._deferred_send_cleanup:
                    self._deferred_send_cleanup.remove(request_id)
                    cleanup_req_id = request_id
            if cleanup_req_id is not None:
                _OmniConnectorRuntimeMixin._clear_send_state_key(self, cleanup_req_id)

    def _accumulate_payload(self, req_id: str, payload_data: OmniPayload) -> OmniPayload:
        """Accumulate chunk payloads (concat tensors, extend lists)."""
        if req_id not in self._send_side_request_payload:
            self._send_side_request_payload[req_id] = dict(payload_data)
            return cast(OmniPayload, dict(self._send_side_request_payload[req_id]))

        origin = self._send_side_request_payload[req_id]
        merged = dict(origin)
        raw_ok = payload_data.get("meta", {}).get("override_keys", []) if isinstance(payload_data, dict) else []
        override_keys = {tuple(k) if isinstance(k, list) else k for k in raw_ok}

        for key, value in payload_data.items():
            if isinstance(value, dict):
                origin_sub = origin.get(key)
                merged_sub = dict(origin_sub) if isinstance(origin_sub, dict) else {}
                for qual, qval in value.items():
                    if key == "meta" and qual == "finished":
                        merged_sub[qual] = qval
                        continue
                    if (key, qual) in override_keys:
                        merged_sub[qual] = qval
                        continue
                    osv = merged_sub.get(qual)
                    if isinstance(qval, torch.Tensor) and isinstance(osv, torch.Tensor):
                        merged_sub[qual] = torch.cat([osv, qval], dim=0)
                    elif isinstance(qval, list) and isinstance(osv, list):
                        merged_sub[qual] = osv + qval
                    else:
                        merged_sub[qual] = qval
                merged[key] = merged_sub
            else:
                if key in override_keys:
                    merged[key] = value
                    continue
                ov = origin.get(key)
                if isinstance(value, torch.Tensor) and isinstance(ov, torch.Tensor):
                    merged[key] = torch.cat([ov, value], dim=0)
                elif isinstance(value, list) and isinstance(ov, list):
                    merged[key] = ov + value
                else:
                    merged[key] = value

        self._send_side_request_payload[req_id] = merged
        return cast(OmniPayload, dict(merged))

    def _drain_omni_connector_output(self) -> OmniConnectorOutput:
        tp_group = self._get_local_tp_group()
        # Stage zero has no upstream payload to fan out. In MRv2 its output
        # is materialized only on the reply rank, so a receive-side collective
        # here has no matching reader and eventually fills the TP SHM ring.
        if self._stage_id > 0 and self._async_chunk and tp_group is not None and getattr(tp_group, "world_size", 1) > 1:
            if self.is_data_transfer_rank():
                with self._lock:
                    fanout_packet = self._collect_async_chunk_fanout_packet_locked()
            else:
                fanout_packet = None
            fanout_packet = self._broadcast_tp_payload_packet(fanout_packet)
            if fanout_packet is None:
                newly_finished = set()
                chunk_finished = set()
                request_metadata = {}
            else:
                if not self.is_data_transfer_rank():
                    self._apply_async_chunk_fanout_packet(fanout_packet)
                newly_finished = set(fanout_packet["newly_finished"])
                chunk_finished = set(fanout_packet["chunk_finished"])
                request_metadata = dict(fanout_packet["request_metadata"])
        else:
            with self._lock:
                newly_finished = set(self._finished_load_reqs)
                self._finished_load_reqs.clear()
                chunk_finished = set(self._chunk_finished_req_ids)
                self._chunk_finished_req_ids.clear()
                request_metadata = dict(self._local_request_metadata)
                self._local_request_metadata.clear()
                # _send_side_request_payload is the async accumulation buffer for
                # future recv chunks. Clearing it on every consumable wake-up drops
                # intermediate
                # thinker decode spans before the model side can consume them.
                # Only terminal chunk_finished requests may release that buffer.
                for req_id in chunk_finished:
                    if req_id not in self._local_stage_payload_cache:
                        continue
                    ext_req_id = self._request_ids_mapping.get(req_id, req_id)
                    self._send_side_request_payload.pop(ext_req_id, None)
                    if ext_req_id != req_id:
                        self._send_side_request_payload.pop(req_id, None)
        self._chunk_ready_req_ids.update(newly_finished)
        with self._lock:
            stage_payloads, self._run_stage_payloads = self._run_stage_payloads, {}
            permanent_send_failures = dict(self._permanent_send_failure_map())
            self._permanent_send_failures.clear()
            permanent_recv_failures = dict(self._permanent_recv_failure_map())
            self._permanent_recv_failures.clear()

        output = OmniConnectorOutput(
            chunk_ready_req_ids=set(self._chunk_ready_req_ids),
            chunk_finished_req_ids=chunk_finished,
            request_metadata=request_metadata,
            kv_sent_req_ids=list(self._kv_sent_req_ids),
            stage_recv_req_ids=set(self._stage_recv_req_ids),
            stage_payloads=stage_payloads,
            permanent_send_failures=permanent_send_failures,
            permanent_recv_failures=permanent_recv_failures,
        )
        if output.stage_recv_req_ids or chunk_finished or newly_finished:
            logger.debug(
                "[Stage-%s] get_omni_connector_output: stage_recv=%s, chunk_finished=%s, chunk_ready=%s",
                self._stage_id,
                output.stage_recv_req_ids,
                chunk_finished,
                output.chunk_ready_req_ids,
            )
        self._chunk_ready_req_ids.clear()
        self._kv_sent_req_ids.clear()
        self._stage_recv_req_ids.clear()
        return output

    def _is_direct_local_shm_connector(self) -> bool:
        connector = getattr(self, "_omni_connector", None)
        if connector is None or not self._connector_supports_deferred_wake(connector):
            return False
        from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

        return type(connector) is SharedMemoryConnector

    def _reserve_chunk_task_locked(self, request: Any, payload_data: Any, wait_for_delivery: bool) -> dict[str, Any]:
        """Reserve chunk sequence and delivery state while holding ``self._lock``."""
        if getattr(self, "_stop_event", None) is not None and self._stop_event.is_set():
            raise RuntimeError("Connector stopped before enqueue")
        _, request_id = self._register_external_req_id(request)
        chunk_id = self._put_req_chunk[request_id]
        client_index = self._task_client_index(request)
        next_stage_id = self._next_stage_id
        connector_put_key = f"{request_id}_{self._stage_id}_{chunk_id}"
        completion = (
            self._create_send_completion(
                request_id=request_id,
                put_key=connector_put_key,
            )
            if wait_for_delivery
            else None
        )

        if chunk_id == 0:
            logger.debug(
                "[Stage-%s] send_chunk: first chunk enqueued, req=%s key=%s",
                self._stage_id,
                request_id,
                connector_put_key,
            )

        task = {
            "stage_id": self._stage_id,
            "next_stage_id": next_stage_id,
            "put_key": connector_put_key,
            "data": payload_data,
            "request_id": request_id,
            "client_index": client_index,
            "completion": completion,
        }
        self._pending_save_counts[request_id] += 1
        self._put_req_chunk[request_id] += 1
        self._ramp_chunk_count[request_id] += 1
        return task

    def _enqueue_chunk_locked(self, request: Any, payload_data: Any, wait_for_delivery: bool) -> Any | None:
        """Reserve the key and append under the same lock, including for scalar producers."""
        task = self._reserve_chunk_task_locked(request, payload_data, wait_for_delivery)
        self._pending_save_reqs.setdefault(task["request_id"], deque()).append(task)
        return task["completion"]

    def _enqueue_chunk_payload(
        self,
        request: Any,
        payload_data: Any,
        *,
        wait_for_delivery: bool = False,
    ) -> tuple[bool, Any | None]:
        """Enqueue an already-built payload under its per-request chunk key."""
        with self._lock:
            completion = self._enqueue_chunk_locked(request, payload_data, wait_for_delivery)
        self._save_work_available.set()
        return True, completion

    _default_enqueue_chunk_payload = _enqueue_chunk_payload

    def _poll_pending_requests_once(self, pending_ids: list[str]) -> list[str]:
        """Poll one pass and return requests that still have a stream open.

        A request whose terminal chunk arrived in this pass is not returned,
        so the drain does not poll it again. Ready requests are published as
        one cohort.
        """
        self._drain_recv_claim_abandons()
        default_expiry = (
            getattr(self._expire_recv_if_needed, "__func__", None)
            is _OmniConnectorPayloadTransportMixin._expire_recv_if_needed
        )
        expired_ids: set[str] | None = None
        if default_expiry:
            expired_ids = set()
            timeout_s = self._input_wait_timeout_s()
            if timeout_s > 0:
                now = time.monotonic()
                with self._lock:
                    wait_since = self._recv_wait_since()
                    overdue = [
                        req_id
                        for req_id in pending_ids
                        if (started := wait_since.get(req_id)) is not None and now - started >= timeout_s
                    ]
                for req_id in overdue:
                    if self._stop_event.is_set():
                        break
                    try:
                        if self._expire_recv_if_needed(req_id):
                            expired_ids.add(req_id)
                    except Exception:
                        logger.warning("Error receiving data for %s", req_id, exc_info=True)

        connector = self._omni_connector
        ready_atomic_names: set[str] | None = None
        if self._is_atomic_local_shm_recv_connector(connector):
            ready_atomic_names = connector.list_ready_atomic_names()
            if ready_atomic_names is not None and not ready_atomic_names:
                if not default_expiry:
                    for req_id in pending_ids:
                        if self._stop_event.is_set():
                            break
                        try:
                            self._expire_recv_if_needed(req_id)
                        except Exception:
                            logger.warning("Error receiving data for %s", req_id, exc_info=True)
                return []

        ready: list[str] = []
        for req_id in pending_ids:
            if self._stop_event.is_set():
                break
            if expired_ids is not None and req_id in expired_ids:
                continue
            try:
                if not default_expiry and self._expire_recv_if_needed(req_id):
                    continue
                polled = (
                    self._poll_single_request(req_id, publish_ready=False, _ready_atomic_names=ready_atomic_names)
                    if ready_atomic_names is not None
                    else self._poll_single_request(req_id, publish_ready=False)
                )
                if polled:
                    ready.append(req_id)
            except PermanentTransferError as exc:
                self._record_permanent_recv_failure(req_id, str(exc))
            except Exception:
                logger.warning("Error receiving data for %s", req_id, exc_info=True)
        if ready and self._async_chunk:
            self.publish_omni_connector_output_to_sink()
        if not ready:
            return ready
        with self._lock:
            pending = self._pending_load_reqs
            return [req_id for req_id in ready if req_id in pending]

    @staticmethod
    def _finish_marker_payload() -> OmniPayload:
        return {"meta": {"finished": torch.tensor(True, dtype=torch.bool)}}

    @staticmethod
    def _request_is_finished(request: Any) -> bool:
        is_finished = getattr(request, "is_finished", None)
        return bool(is_finished()) if callable(is_finished) else False

    def _annotate_resumable_chunk(self, request: Any, payload: Any) -> dict | None:
        from vllm_omni.data_entry_keys import OmniPayloadStruct, to_dict

        finished = self._request_is_finished(request)
        segment_finished = request.is_segment_finished
        if payload is None and not (finished or segment_finished):
            return None
        if isinstance(payload, OmniPayloadStruct):
            payload = to_dict(payload)
        payload = dict(payload or {})
        payload["meta"] = {**payload.get("meta", {}), "finished": finished, "is_segment_finished": segment_finished}
        return payload

    def _publish_chunk_cohort(self, entries: list[tuple[Any, Any]], *, wait_for_delivery: bool) -> int:
        entries = [
            (request, self._annotate_resumable_chunk(request, payload))
            if hasattr(request, "is_segment_finished")
            else (request, payload)
            for request, payload in entries
        ]
        entries = [
            (request, payload if payload is not None else self._finish_marker_payload())
            for request, payload in entries
            if payload is not None or self._request_is_finished(request)
        ]
        # MRv2 request snapshots carry the serialized tags.
        entries = [
            (request, payload)
            for request, result in entries
            for payload in (result if isinstance(result, tuple) else (result,))
            if not self._return_stage_payload(request.req_id, request.additional_information, payload)
        ]
        if not entries:
            return 0
        emitted = 0
        completions: list[Any] = []
        enqueue = self._enqueue_chunk_payload
        default_enqueue = (
            getattr(enqueue, "__func__", None) is _OmniConnectorPayloadTransportMixin._default_enqueue_chunk_payload
        )
        direct_inline_shm = (
            wait_for_delivery
            and default_enqueue
            and not getattr(self, "_synchronous_payload_transport", False)
            and getattr(self._send_single_request, "__func__", None)
            is _OmniConnectorPayloadTransportMixin._default_send_single_request
            and self._is_direct_local_shm_connector()
        )
        bulk_enqueue = (len(entries) > 1 or direct_inline_shm) and default_enqueue
        prepared = []
        for request, payload in entries:
            # Read only the tag frozen with this output, not a request buffer
            # that may already describe the next chunk. Builders can reuse
            # payloads, so keep request-specific metadata off shared objects.
            perf_chunk = getattr(request, "_omni_duplex_perf_chunk", None)
            if perf_chunk is not None:
                if isinstance(payload, OmniPayloadStruct):
                    payload = to_dict(payload)
                payload = {**payload, "meta": {**(payload.get("meta") or {}), "duplex_perf_chunk": list(perf_chunk)}}
            if bulk_enqueue:
                prepared.append((request, payload))
                continue
            enqueued, completion = enqueue(request, payload, wait_for_delivery=wait_for_delivery)
            if enqueued:
                emitted += 1
                if completion is not None:
                    completions.append(completion)
        if prepared:
            inline_tasks: list[dict[str, Any]] | None = None
            inline_req_ids: set[str] = set()
            if direct_inline_shm:
                queued_partial = False
                try:
                    with self._lock:
                        stop_event = getattr(self, "_stop_event", None)
                        if stop_event is not None and stop_event.is_set():
                            raise RuntimeError("Connector stopped before enqueue")
                        req_ids = [self._register_external_req_id(request)[1] for request, _ in prepared]
                        in_flight: set[str] | None = getattr(self, "_inline_in_flight_reqs", None)
                        if in_flight is None:
                            in_flight = set()
                            self._inline_in_flight_reqs = in_flight
                        if all(
                            self._pending_save_counts.get(req_id, 0) == 0 and req_id not in in_flight
                            for req_id in req_ids
                        ):
                            inline_tasks = []
                            try:
                                for request, payload in prepared:
                                    task = self._reserve_chunk_task_locked(request, payload, wait_for_delivery=True)
                                    inline_tasks.append(task)
                                    emitted += 1
                                    if task["completion"] is not None:
                                        completions.append(task["completion"])
                                inline_req_ids = {task["request_id"] for task in inline_tasks}
                                in_flight.update(inline_req_ids)
                            except BaseException:
                                # Hand any already-reserved tasks to _save_thread so
                                # _pending_save_counts and tickets cannot leak.
                                for reserved in inline_tasks:
                                    self._pending_save_reqs.setdefault(reserved["request_id"], deque()).append(reserved)
                                queued_partial = bool(inline_tasks)
                                raise
                finally:
                    if queued_partial:
                        self._save_work_available.set()
            if inline_tasks is not None:
                # Publish local SHM cohorts directly on the output worker thread
                # instead of bouncing through _save_thread and waiting on events.
                connector = self._omni_connector
                stop_event = getattr(self, "_stop_event", None)
                defer_wake = len(inline_tasks) > 1
                pending_wakes: set[str] = set()
                deferred_completions: list[Any] = []
                queued_tail = False
                cancelled_tail: list[dict[str, Any]] = []
                next_unprocessed = 0
                try:
                    for index, task in enumerate(inline_tasks):
                        if stop_event is not None and stop_event.is_set():
                            cancelled_tail.extend(inline_tasks[index:])
                            next_unprocessed = len(inline_tasks)
                            break
                        next_unprocessed = index + 1
                        send_error = None
                        try:
                            if defer_wake:
                                success = self._send_single_request(
                                    task,
                                    pending_wakes=pending_wakes,
                                    deferred_completions=deferred_completions,
                                )
                            else:
                                success = self._send_single_request(task)
                        except Exception as error:
                            success = False
                            send_error = error
                            logger.exception("Error saving data for %s", task.get("request_id"))
                        except BaseException:
                            cancelled_tail.append(task)
                            cancelled_tail.extend(inline_tasks[index + 1 :])
                            next_unprocessed = len(inline_tasks)
                            raise
                        if not success:
                            self._requeue_or_drop_failed_send(
                                task,
                                error=send_error,
                                deferred_completions=deferred_completions if defer_wake else None,
                            )
                            if index + 1 < len(inline_tasks):
                                with self._lock:
                                    for rest in inline_tasks[index + 1 :]:
                                        self._pending_save_reqs.setdefault(rest["request_id"], deque()).append(rest)
                            queued_tail = True
                            next_unprocessed = len(inline_tasks)
                            break
                finally:
                    if next_unprocessed < len(inline_tasks):
                        cancelled_tail.extend(inline_tasks[next_unprocessed:])
                    for to_stage in pending_wakes:
                        try:
                            connector.wake_receiver(to_stage)
                        except BaseException:
                            if stop_event is not None:
                                stop_event.set()
                            logger.warning("Deferred wake_receiver failed for stage %s", to_stage, exc_info=True)
                    for completion in deferred_completions:
                        try:
                            self._finish_send_completion(completion)
                        except BaseException:
                            if stop_event is not None:
                                stop_event.set()
                            logger.warning("Deferred connector completion failed", exc_info=True)
                    for task in cancelled_tail:
                        self._decrement_pending_save_count(task["request_id"])
                        completion = task.get("completion")
                        if completion is not None:
                            try:
                                completion.set_error(RuntimeError("Connector stopped before delivery"))
                            except BaseException:
                                logger.exception("Error cancelling connector delivery")
                    has_pending_for_inline = False
                    if inline_req_ids:
                        with self._lock:
                            in_flight = getattr(self, "_inline_in_flight_reqs", None)
                            if in_flight is not None:
                                in_flight.difference_update(inline_req_ids)
                            has_pending_for_inline = any(rid in self._pending_save_reqs for rid in inline_req_ids)
                    if queued_tail or has_pending_for_inline:
                        self._save_work_available.set()
            else:
                try:
                    with self._lock:
                        for request, payload in prepared:
                            completion = self._enqueue_chunk_locked(request, payload, wait_for_delivery)
                            emitted += 1
                            if completion is not None:
                                completions.append(completion)
                finally:
                    # A later ticket allocation may fail after an earlier task was accepted.
                    if emitted:
                        self._save_work_available.set()
        for completion in completions:
            completion.wait()
        return emitted

    def publish_omni_connector_output_to_sink(self) -> bool:
        """Drain pending readiness into the same-process scheduler inbox."""
        sink = getattr(self, "_omni_connector_output_sink", None)
        if sink is None:
            return False
        output = self.get_omni_connector_output()
        if not self._connector_output_has_signals(output):
            return False
        sink(output)
        return True

    def _register_external_req_id(self, request: Any) -> tuple[str | None, str]:
        raw_req_id = getattr(request, "request_id", None) or getattr(request, "req_id", None)
        request_id = self._resolve_external_req_id(request, raw_req_id)
        if raw_req_id and raw_req_id != request_id:
            self._request_ids_mapping.setdefault(raw_req_id, request_id)
        return raw_req_id, request_id

    def _handle_client_send_error(self, request: Any, exc: OmniClientError) -> None:
        raw_req_id = getattr(request, "request_id", None) or getattr(request, "req_id", None)
        if raw_req_id is None:
            raise exc
        self._on_permanent_send_failure(raw_req_id)
        self._record_permanent_send_failure(raw_req_id, self._task_client_index(request), str(exc))

    def send_chunks(
        self,
        entries: list[tuple[Any, Any | None]],
        *,
        propagate_errors: bool = False,
        wait_for_delivery: bool = False,
    ) -> int:
        """Build and enqueue all request payloads from one model step.

        A model-specific batch builder may coalesce GPU post-processing and
        D2H copies across requests. Models without one retain the scalar
        builder contract.
        """
        if not entries or self._omni_connector is None:
            return 0
        if not self.is_data_transfer_rank():
            return len(entries)

        batch_func = getattr(self, "_custom_process_batch_func", None)
        if batch_func is None:
            built = []
            for request, pooling_output in entries:
                _, request_id = self._register_external_req_id(request)
                try:
                    payload = self._build_custom_process_payload(
                        request_id=request_id,
                        request=request,
                        pooling_output=pooling_output,
                        propagate_errors=propagate_errors,
                    )
                except OmniClientError as exc:
                    self._handle_client_send_error(request, exc)
                    continue
                built.append((request, payload))
            return self._publish_chunk_cohort(built, wait_for_delivery=wait_for_delivery)

        requests = [request for request, _ in entries]
        pooling_outputs = [pooling_output for _, pooling_output in entries]
        is_finished: list[bool] = []
        for request in requests:
            self._register_external_req_id(request)
            finished_fn = getattr(request, "is_finished", None)
            req_finished = bool(finished_fn()) if callable(finished_fn) else False
            is_finished.append(req_finished or bool(getattr(request, "is_segment_finished", False)))

        try:
            payloads = batch_func(
                transfer_manager=self,
                pooling_outputs=pooling_outputs,
                requests=requests,
                is_finished=is_finished,
            )
        except OmniClientError as exc:
            if len(entries) == 1:
                self._handle_client_send_error(requests[0], exc)
                return 0
            if not getattr(batch_func, "supports_per_item_error_retry", False):
                logger.error(
                    "batch custom_process_stage_input_func %s raised OmniClientError across %d requests "
                    "without supports_per_item_error_retry=True; return per-item OmniClientError entries "
                    "to isolate failing requests without replaying stateful siblings: %s",
                    batch_func,
                    len(entries),
                    exc,
                )
                if propagate_errors:
                    raise
                return 0
            # Explicit opt-in fallback for stateless/pre-validated batch hooks
            # that raise before mutating sibling state. Stateful batch hooks
            # must return per-item OmniClientError entries instead.
            built = []
            for request, pooling_output, req_finished in zip(requests, pooling_outputs, is_finished):
                raw_req_id = getattr(request, "request_id", None) or getattr(request, "req_id", None)
                try:
                    single_payloads = batch_func(
                        transfer_manager=self,
                        pooling_outputs=[pooling_output],
                        requests=[request],
                        is_finished=[req_finished],
                    )
                except OmniClientError as item_exc:
                    self._handle_client_send_error(request, item_exc)
                    continue
                except Exception:
                    logger.exception(
                        "batch custom_process_stage_input_func failed for request %s",
                        raw_req_id,
                    )
                    if propagate_errors:
                        raise
                    continue
                if not isinstance(single_payloads, list) or len(single_payloads) != 1:
                    returned_desc = (
                        len(single_payloads) if isinstance(single_payloads, list) else type(single_payloads).__name__
                    )
                    message = f"batch custom process hook {batch_func} returned {returned_desc} payloads for 1 requests"
                    logger.error(
                        "batch custom process hook %s returned %s payloads for 1 requests",
                        batch_func,
                        returned_desc,
                    )
                    if propagate_errors:
                        raise RuntimeError(message)
                    continue
                item_payload = single_payloads[0]
                if isinstance(item_payload, OmniClientError):
                    self._handle_client_send_error(request, item_payload)
                    continue
                built.append((request, item_payload))
            return self._publish_chunk_cohort(built, wait_for_delivery=wait_for_delivery)
        except Exception:
            logger.exception(
                "batch custom_process_stage_input_func failed for %s requests",
                len(entries),
            )
            if propagate_errors:
                raise
            return 0
        if not isinstance(payloads, list) or len(payloads) != len(entries):
            message = (
                "batch custom process hook "
                f"{batch_func} returned "
                f"{len(payloads) if isinstance(payloads, list) else type(payloads).__name__} "
                f"payloads for {len(entries)} requests"
            )
            logger.error(
                "batch custom process hook %s returned %s payloads for %s requests",
                batch_func,
                len(payloads) if isinstance(payloads, list) else type(payloads).__name__,
                len(entries),
            )
            if propagate_errors:
                raise RuntimeError(message)
            return 0

        built = []
        for request, payload in zip(requests, payloads):
            if isinstance(payload, OmniClientError):
                self._handle_client_send_error(request, payload)
                continue
            built.append((request, payload))
        return self._publish_chunk_cohort(built, wait_for_delivery=wait_for_delivery)

    def set_omni_connector_output_sink(
        self,
        sink: Callable[[OmniConnectorOutput], None] | None,
    ) -> None:
        self._omni_connector_output_sink = sink
