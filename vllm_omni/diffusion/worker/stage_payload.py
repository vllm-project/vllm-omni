# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, NamedTuple, cast

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.errors import DistributedExecutionError
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin

logger = init_logger(__name__)


class _MissingStagePayloadError(RuntimeError):
    """A required payload was unavailable from both input sources."""


class StagePayloadWaveError(RuntimeError):
    """The DP wave stopped together before forward because an input was missing."""


class _StagePayloadFailure(NamedTuple):
    kind: Literal["missing", "local", "transport"]
    message: str


class DPStagePayloadRoute(NamedTuple):
    """DP group ranks for one assigned request. Only its owner reads and publishes."""

    source_rank: int | None
    repeat_ranks: range
    receives_input: bool

    @contextmanager
    def bind(self) -> Iterator[None]:
        token = _dp_payload_route.set(self)
        try:
            yield
        finally:
            _dp_payload_route.reset(token)


_dp_payload_route: ContextVar[DPStagePayloadRoute | None] = ContextVar("dp_stage_payload_route", default=None)


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device) if value.device != device else value
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_to_device(item, device) for item in value]
        return moved if isinstance(value, list) else tuple(moved)
    return value


class DiffusionStagePayloadMixin(OmniConnectorModelRunnerMixin):
    """Adapt diffusion prompts and outputs to shared connector transport."""

    od_config: OmniDiffusionConfig
    device: torch.device

    @property
    def _target_device(self) -> torch.device | None:
        """Device for received stage payloads; the host runner overrides this."""
        return None

    _STAGE_PAYLOAD_HANDLE_KEY = "_stage_payload_transfer"

    def _stage_payload_broadcast_groups(self) -> tuple[Any, ...]:
        from vllm_omni.diffusion.distributed.parallel_state import get_fs_group, get_hsdp_replicate_group

        hsdp_groups = []
        for get_group in (get_fs_group, get_hsdp_replicate_group):
            try:
                group = get_group()
            except AssertionError:
                continue
            if group is not None and getattr(group, "world_size", 1) > 1:
                hsdp_groups.append(group)
        if hsdp_groups:
            return tuple(hsdp_groups)

        groups = list(super()._stage_payload_broadcast_groups())
        try:
            from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

            sp_group = get_sp_group()
        except (AssertionError, ImportError):
            sp_group = None
        if sp_group is not None and getattr(sp_group, "world_size", 1) > 1:
            groups.append(sp_group)
        return tuple(groups)

    def _maybe_recv_stage_payload(self, req: OmniDiffusionRequest) -> None:
        route = _dp_payload_route.get()
        if route is None:
            self._install_stage_payload(req, self._receive_stage_payload(req))
            return
        if not route.receives_input:
            return
        from vllm_omni.diffusion.distributed.parallel_state import get_dp_group, get_world_group

        dp = get_dp_group()
        error: _StagePayloadFailure | None = None
        payload = None
        if route.source_rank is None:
            packet: dict[str, Any] = {}
            try:
                payload = self._receive_stage_payload(req)
                if route.repeat_ranks:
                    leaves, structure = tree_flatten(payload)
                    packet["structure"] = structure
                    packet["leaves"] = {
                        str(i): value.cpu().contiguous() if isinstance(value, torch.Tensor) else value
                        for i, value in enumerate(leaves)
                    }
            except Exception as exc:
                error = _StagePayloadFailure(
                    "missing" if isinstance(exc, _MissingStagePayloadError) else "local", str(exc) or type(exc).__name__
                )
                packet = {"error": error}
        deadline = time.monotonic() + (self.od_config.dist_timeout or 30.0)
        try:
            if route.source_rank is None:
                for replica in route.repeat_ranks:
                    dp.send_tensor_dict(packet, dst=replica, deadline=deadline)
            else:
                received = dp.recv_tensor_dict(src=route.source_rank, deadline=deadline + self._STAGE_PAYLOAD_RETRY_S)
                if received is None:
                    raise RuntimeError(f"No stage payload packet from DP rank {route.source_rank}")
                error = received.get("error")
                if error is None:
                    payload = tree_unflatten(list(received["leaves"].values()), received["structure"])
                if isinstance(req.prompt, dict):
                    cast(dict[str, Any], req.prompt).pop(self._STAGE_PAYLOAD_HANDLE_KEY, None)
        except Exception as exc:
            error = _StagePayloadFailure("transport", str(exc) or type(exc).__name__)
        if error is None:
            try:
                self._install_stage_payload(req, payload)
            except Exception as exc:
                error = _StagePayloadFailure("local", str(exc) or type(exc).__name__)
        world = get_world_group()
        errors: list[_StagePayloadFailure | None] = [None] * world.world_size
        try:
            torch.distributed.all_gather_object(errors, error, group=world.cpu_group)
        except Exception as exc:
            raise DistributedExecutionError("Failed to synchronize DP stage payload results") from exc
        failures = [failure for failure in errors if failure is not None]
        for failure in failures:
            if failure.kind == "transport":
                raise DistributedExecutionError(f"DP stage payload transfer failed: {failure.message}")
        for failure in failures:
            if failure.kind == "local":
                raise RuntimeError(failure.message)
        if failures:
            message = (
                error.message if error is not None else "Stage payload unavailable for another request in the DLO wave"
            )
            raise StagePayloadWaveError(message)

    def _install_stage_payload(self, req: OmniDiffusionRequest, payload: dict[str, Any] | None) -> None:
        if payload:
            prompt = cast(dict[str, Any], req.prompt)
            prompt.setdefault("additional_information", {}).update(
                _to_device(payload, self._target_device or self.device)
            )

    def _receive_stage_payload(self, req: OmniDiffusionRequest) -> dict[str, Any] | None:
        if OmniDiffusionRequest.is_dummy_run_request_id(req.request_id):
            return None
        prompt = getattr(req, "prompt", None)
        if not isinstance(prompt, dict):
            return None
        handle = prompt.pop(self._STAGE_PAYLOAD_HANDLE_KEY, None)
        expected_keys = tuple(getattr(self.od_config, "stage_input_payload_keys", ()) or ())
        if not isinstance(handle, dict) and not expected_keys:
            return None
        from_stage, to_stage = self._kv_transfer_manager.recv_stages
        if not isinstance(handle, dict) and (from_stage is None or to_stage is None):
            raise RuntimeError(f"Stage {self.od_config.stage_id} expects a payload but has no incoming edge")
        sender_info = getattr(req, "payload_sender_info", None) or getattr(req, "kv_sender_info", None)
        if isinstance(sender_info, dict):
            sender_stage = handle.get("from_stage", from_stage) if isinstance(handle, dict) else from_stage
            sender_info = self._kv_transfer_manager._resolve_sender_info(sender_info, sender_stage)
        payload = self.recv_stage_payload(
            getattr(req, "external_req_id", None) or req.request_id,
            str(from_stage),
            str(to_stage),
            sender_info=sender_info,
            handle=handle if isinstance(handle, dict) else None,
        )
        additional = prompt.setdefault("additional_information", {})
        transferred = (
            {key: value for key, value in payload.items() if not expected_keys or key in expected_keys}
            if isinstance(payload, dict)
            else {}
        )
        required_keys = expected_keys or (handle.get("payload_keys", ()) if isinstance(handle, dict) else ())
        optional_keys = set(self.od_config.stage_input_optional_payload_keys or ())
        required_keys = tuple(name for name in required_keys if name not in optional_keys)
        missing = [name for name in required_keys if transferred.get(name, additional.get(name)) is None]
        if missing or (isinstance(handle, dict) and not required_keys and not isinstance(payload, dict)):
            raise _MissingStagePayloadError(f"Stage payload unavailable for {req.request_id}; missing keys: {missing}")
        return transferred

    def _maybe_send_stage_payload(
        self,
        reqs: list[OmniDiffusionRequest],
        outputs: list[DiffusionOutput],
    ) -> None:
        """Publish complete leader outputs; keep inline values if the put fails.

        Pipelines must gather sharded outputs before calling this adapter.
        """
        if all(OmniDiffusionRequest.is_dummy_run_request_id(req.request_id) for req in reqs):
            return
        payload_keys = tuple(getattr(self.od_config, "stage_output_payload_keys", ()) or ())
        if not payload_keys:
            return
        route = _dp_payload_route.get()
        if route is not None and route.source_rank is not None:
            for output in outputs:
                custom = getattr(output, "custom_output", None)
                if not isinstance(custom, dict):
                    continue
                for key in payload_keys:
                    custom.pop(key, None)
            return
        from_stage, to_stage = self._kv_transfer_manager.send_stages
        if not from_stage or not to_stage:
            logger.warning("Stage %s declares payload keys but has no outgoing edge", self.od_config.stage_id)
            return
        handles: dict[str, dict[str, Any]] = {}
        if self.is_data_transfer_rank():
            connector = self._stage_payload_connector()
            if connector is not None:
                for req, output in zip(reqs, outputs):
                    if OmniDiffusionRequest.is_dummy_run_request_id(req.request_id):
                        continue
                    custom = getattr(output, "custom_output", None)
                    if not isinstance(custom, dict):
                        continue
                    payload = {key: custom[key] for key in payload_keys if custom.get(key) is not None}
                    if not payload:
                        continue
                    external_req_id = getattr(req, "external_req_id", None) or req.request_id
                    _, _, put_key, _ = self._stage_payload_recv_spec(external_req_id, from_stage, to_stage)
                    try:
                        success, size, metadata = connector.put(from_stage, to_stage, put_key, payload)
                    except Exception as exc:
                        logger.warning("Stage payload put failed for %s: %s", put_key, exc)
                        continue
                    if not success:
                        logger.warning("Stage payload %s was rejected; keeping the inline payload", put_key)
                        continue
                    handles[req.request_id] = {
                        "key": put_key,
                        "from_stage": from_stage,
                        "to_stage": to_stage,
                        "size_bytes": int(size),
                        "metadata": metadata,
                        "payload_keys": list(payload),
                    }
                    logger.debug("Stage payload put %s size=%s keys=%s", put_key, size, list(payload))
        handles = self._broadcast_tp_payload_packet(handles) or {}
        for req, output in zip(reqs, outputs):
            handle = handles.get(req.request_id)
            custom = getattr(output, "custom_output", None)
            if handle is None or not isinstance(custom, dict):
                continue
            custom[self._STAGE_PAYLOAD_HANDLE_KEY] = handle
            for name in handle["payload_keys"]:
                custom.pop(name, None)
