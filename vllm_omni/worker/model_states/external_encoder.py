# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local failure isolation and async prefetch hooks for external encoders."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.utils import get_mm_features_in_window, group_and_batch_mm_kwargs
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch

from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError, EncoderRequestError
from vllm_omni.distributed.ec_transfer.prefetch import validate_mm_embeddings
from vllm_omni.distributed.ec_transfer.transport import detach_shared_storage
from vllm_omni.worker.model_states.omni_model_state import OmniModelState


class _EncoderInput(NamedTuple):
    req_id: str
    key: str
    rows: int
    kwargs: tuple[str, MultiModalKwargsItem]


class ExternalEncoderModelState(OmniModelState):
    """Keep failed external encoder RPCs out of the shared embedding cache.

    For standard stateless ``SupportsMultiModal`` models that set
    ``uses_external_encoder = True`` without a custom streaming runtime, this
    state also owns the generic ``StatelessEncoderClient`` lifecycle (launching
    or connecting to the encoder engine, background prefetch, exact token-count
    forwarding, and teardown). Stateful models (such as MiniCPM-o) continue to
    manage their own runtime while reusing the request-local error isolation.
    """

    _missing_cache_keys: set[str] | None = None
    _encoder_errors: dict[int, str] | None = None
    _recovery_idle = False
    _encoder_cache_epoch = 0
    _missing_input_reason = "Missing encoder input after an earlier failure"
    _external_encoder_client: Any = None

    def __init__(self, vllm_config, model, encoder_cache, device) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self._external_encoder_client = None
        if getattr(model, "uses_external_encoder", False):
            from vllm_omni.distributed.ec_transfer.stateless import (
                StatelessEncoderClient,
                resolve_external_encoder_spec,
            )

            spec = resolve_external_encoder_spec(model, getattr(model, "model_stage", None))
            client = StatelessEncoderClient(vllm_config, spec, device=device)
            self._external_encoder_client = client
            for target in self._client_targets():
                target.external_encoder_client = client

    def _client_targets(self):
        yield self.model
        inner = getattr(self.model, "model", None)
        if inner is not None and inner is not self.model and getattr(inner, "uses_encoder_engine", False):
            yield inner

    @property
    def external_encoder_client(self) -> Any:
        return self._external_encoder_client

    def _get_prefetcher(self) -> Any:
        client = self._external_encoder_client
        return None if client is None else client.prefetcher

    def close(self) -> None:
        client = self._external_encoder_client
        self._external_encoder_client = None
        if client is not None:
            for target in self._client_targets():
                if getattr(target, "external_encoder_client", None) is client:
                    target.external_encoder_client = None
            client.close()

    def get_request_lifecycle(self, scheduler_output: SchedulerOutput) -> None:
        """Keep failed cache reservations until eviction, scanning only while referenced."""
        prefetcher = self._get_prefetcher()
        if scheduler_output.encoder_cache_epoch != self._encoder_cache_epoch:
            self._encoder_cache_epoch = scheduler_output.encoder_cache_epoch
            self._missing_cache_keys = None
            if prefetcher is not None:
                prefetcher.clear()
        elif prefetcher is not None:
            if scheduler_output.finished_req_ids:
                prefetcher.finish_requests(scheduler_output.finished_req_ids)
            if scheduler_output.free_encoder_mm_hashes:
                prefetcher.discard_hashes(scheduler_output.free_encoder_mm_hashes)
            for new_req in scheduler_output.scheduled_new_reqs:
                num_computed = getattr(new_req, "num_computed_tokens", 0)
                if isinstance(num_computed, int) and num_computed > 0 and new_req.mm_features:
                    prefetcher.release_request_features(new_req.req_id, new_req.mm_features, num_computed)

        missing = self._missing_cache_keys
        if not missing:
            return
        missing.difference_update(scheduler_output.free_encoder_mm_hashes)
        if not missing:
            self._missing_cache_keys = None
            return

        finished = scheduler_output.finished_req_ids
        preempted = scheduler_output.preempted_req_ids
        if not self._recovery_idle and (finished or preempted or scheduler_output.free_encoder_mm_hashes):
            self._recovery_idle = not any(
                feature.identifier in missing
                for req_id, features in self.encoder_cache.mm_features.items()
                if req_id not in finished and not (preempted and req_id in preempted)
                for feature in features
            )
        if self._recovery_idle:
            self._recovery_idle = not any(
                feature.identifier in missing
                for req in scheduler_output.scheduled_new_reqs
                for feature in req.mm_features
            )

    def _missing_features(self, batch: InputBatch):
        cache = self.encoder_cache
        for row, req_id in enumerate(batch.req_ids):
            features = cache.mm_features.get(req_id)
            if not features:
                continue
            start = int(batch.num_computed_tokens_np[row])
            if start >= batch.prefill_len_np[row] or not batch.num_scheduled_tokens[row]:
                continue
            end = start + int(batch.num_scheduled_tokens[row])
            lo, hi = get_mm_features_in_window(features, start, end)
            for index in range(lo, hi):
                feature = features[index]
                if feature.identifier in cache.encoder_outputs:
                    continue
                pos = feature.mm_position
                left, right = pos.get_embeds_indices_in_range(
                    max(0, start - pos.offset), min(pos.length, end - pos.offset)
                )
                if left != right:
                    yield row, index, feature

    def _without_failed_media(self, batch: InputBatch) -> InputBatch:
        if not self._encoder_errors:
            return batch
        counts = batch.num_scheduled_tokens.copy()
        counts[list(self._encoder_errors)] = 0
        return replace(batch, num_scheduled_tokens=counts)

    def _recover_inputs(self, inputs, batch):
        inputs = {req: list(indices) for req, indices in inputs.items()}
        features = self.encoder_cache.mm_features
        scheduled = {
            features[req][i].identifier for req, ids in inputs.items() for i in ids if features[req][i].data is not None
        }
        for row, index, feature in self._missing_features(batch):
            if feature.data is not None and feature.identifier not in scheduled:
                inputs.setdefault(batch.req_ids[row], []).append(index)
                scheduled.add(feature.identifier)
        return inputs

    def _uncached_keys(self, inputs: dict[str, list[int]]):
        cache = self.encoder_cache
        for req_id, indices in inputs.items():
            features = cache.mm_features.get(req_id)
            if not features:
                continue
            for index in indices:
                key = features[index].identifier
                if key not in cache.encoder_outputs:
                    yield key

    def _record_missing_keys(self, inputs) -> None:
        self._recovery_idle = False
        missing = self._missing_cache_keys
        if missing is None:
            missing = self._missing_cache_keys = set()
        missing.update(self._uncached_keys(inputs))

    def _prune_missing_keys(self) -> bool:
        missing = self._missing_cache_keys
        if self._recovery_idle or missing is None:
            return False
        missing.difference_update(self.encoder_cache.encoder_outputs)
        if not missing:
            self._missing_cache_keys = None
            return False
        return True

    def execute_mm_encoder(
        self, scheduled_encoder_inputs: dict[str, list[int]], *, retry_errors: dict[str, str] | None = None
    ) -> None:
        """Publish each successful RPC before starting the next multimodal batch."""
        if not scheduled_encoder_inputs:
            return
        mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(scheduled_encoder_inputs)
        if not mm_kwargs:
            return
        scheduled = (
            (req_id, self.encoder_cache.mm_features[req_id][index])
            for req_id, indices in scheduled_encoder_inputs.items()
            for index in indices
        )
        items = [
            next(
                _EncoderInput(req_id, key, feature.mm_position.get_num_embeds(), kwargs)
                for req_id, feature in scheduled
                if feature.identifier == key and feature.modality == kwargs[0] and feature.data is not None
            )
            for key, kwargs in zip(mm_hashes, mm_kwargs, strict=True)
        ]
        items.sort(key=lambda item: item.kwargs[0])
        with self.encoder_runner.timed_encoder_operation(scheduled_encoder_inputs.keys()):
            self._encode_mm_groups(items, retry_errors)

    def _encode_mm_groups(self, items: list[_EncoderInput], retry_errors: dict[str, str] | None) -> None:
        client = self._external_encoder_client
        offset = 0
        for modality, size, kwargs in group_and_batch_mm_kwargs(
            [item.kwargs for item in items], device="cpu", pin_memory=False
        ):
            batch = items[offset : offset + size]
            offset += size
            keys = [item.key for item in batch]
            rows = [item.rows for item in batch]
            try:
                if client is None:
                    outputs = self.model.embed_multimodal(**kwargs)
                else:
                    outputs = client.encode_mm_inputs(modality, kwargs, num_tokens=sum(rows))
                validate_mm_embeddings(outputs, rows)
                owned = [detach_shared_storage(tensor) for tensor in outputs]
                del outputs
            except EncoderRequestError as exc:
                if retry_errors is None:
                    raise
                retry_errors.update(dict.fromkeys(keys, str(exc)))
                if not isinstance(exc, EncoderBatchRejectedError):
                    raise
                if size > 1:
                    self._retry_rejected_inputs(batch, retry_errors)
                continue
            self.encoder_cache.encoder_outputs.update(zip(keys, owned, strict=True))
            if client is not None and client.prefetcher is not None:
                client.prefetcher.discard_hashes(keys)

    def _retry_rejected_inputs(self, batch: list[_EncoderInput], retry_errors: dict[str, str]) -> None:
        """Split only the rejected RPC, by request first and then by distinct feature."""
        by_request: dict[str, list[_EncoderInput]] = {}
        seen: set[str] = set()
        for item in batch:
            if item.key not in seen:
                by_request.setdefault(item.req_id, []).append(item)
                seen.add(item.key)
        for subset in by_request.values():
            if len(by_request) > 1:
                self._encode_mm_groups(subset, retry_errors)
            else:
                for item in subset:
                    self._encode_mm_groups([item], retry_errors)

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        self._encoder_errors = None
        inputs = scheduled_encoder_inputs
        has_missing = self._prune_missing_keys()
        if has_missing and input_batch.has_prefill:
            inputs = self._recover_inputs(inputs, input_batch)
        elif not inputs:
            return super().prepare_inputs_embeds(inputs, input_batch, req_states)

        prefetcher = self._get_prefetcher()
        if prefetcher is not None and inputs:
            prefetcher.claim_scheduled(inputs, self.encoder_cache)

        retry_errors: dict[str, str] = {}
        if inputs:
            try:
                self.execute_mm_encoder(inputs, retry_errors=retry_errors)
            except EncoderRequestError as exc:
                for key in self._uncached_keys(inputs):
                    retry_errors.setdefault(key, str(exc))
            if retry_errors:
                self._record_missing_keys(inputs)

        if self._prune_missing_keys():
            self._encoder_errors = {}
            for row, _, feature in self._missing_features(input_batch):
                self._encoder_errors.setdefault(row, self._missing_input_reason)
                if feature.identifier in retry_errors:
                    self._encoder_errors[row] = retry_errors[feature.identifier]
        return super().prepare_inputs_embeds({}, self._without_failed_media(input_batch), req_states)

    def gather_mm_embeddings(self, input_batch, draft_lookahead=0):
        return super().gather_mm_embeddings(self._without_failed_media(input_batch), draft_lookahead)

    def run_preprocess(self, input_batch, model_inputs, *args, **kwargs):
        super().run_preprocess(input_batch, model_inputs, *args, **kwargs)
        if self._encoder_errors:
            for row, reason in self._encoder_errors.items():
                self._record_request_error(input_batch, row, reason)
