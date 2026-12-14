# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import fcntl
import os
from functools import partial
from pathlib import Path
from typing import Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (
    ExampleHiddenStatesConnector,
    PendingSave,
)
from vllm.logger import init_logger
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


def get_trajectory_mode(kv_transfer_config: Any) -> str:
    if kv_transfer_config is None:
        return "replay"
    mode = kv_transfer_config.get_from_extra_config("trajectory_mode", "replay")
    if mode not in ("rollout", "replay"):
        raise ValueError(f"Invalid CosyVoice3 trajectory_mode: {mode!r}")
    return mode


class CosyVoice3TrajectoryConnector(ExampleHiddenStatesConnector):
    """Export CosyVoice3 rollout trajectories or replay hidden states."""

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any):
        self.trajectory_mode = get_trajectory_mode(vllm_config.kv_transfer_config)
        super().__init__(vllm_config, role, kv_cache_config)
        self.prefix_embeddings: dict[str, torch.Tensor] = {}

    def retain_prefix_embeddings(self, req_id: str, prefix: torch.Tensor) -> None:
        self.prefix_embeddings.setdefault(req_id, prefix)

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        if self.trajectory_mode == "replay":
            return super().request_finished(request, block_ids)
        req_id = request.request_id
        filename = self._request_filenames.pop(req_id, None)
        if filename is None or request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ):
            return False, None

        self._pending_saves[req_id] = PendingSave(
            req_id=req_id,
            filename=filename,
            token_ids=torch.tensor(list(request.output_token_ids), dtype=torch.long, device="cpu"),
            block_ids=[],
        )
        return False, {"trajectory_path": filename}

    def _submit_async_write(self, pending: PendingSave) -> None:
        if self.trajectory_mode == "replay":
            super()._submit_async_write(pending)
            return
        if not self._is_tp_rank_zero:
            return
        prefix = self.prefix_embeddings.get(pending.req_id)
        if prefix is None:
            logger.error("Missing CosyVoice3 rollout prefix for request %s", pending.req_id)
            return

        lock_fd = self._lock_fds.pop(pending.req_id, None)
        try:
            Path(pending.filename).parent.mkdir(parents=True, exist_ok=True)
            if lock_fd is None and self.use_lock:
                lock_fd = os.open(pending.filename + ".lock", os.O_CREAT | os.O_WRONLY, 0o644)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            copy_stream = self._get_copy_stream()
            copy_stream.wait_stream(torch.cuda.current_stream(prefix.device))
            pinned_prefix = torch.empty_like(prefix, device="cpu", pin_memory=True)
            with torch.cuda.stream(copy_stream):
                pinned_prefix.copy_(prefix, non_blocking=True)
                prefix.record_stream(copy_stream)
            copy_done = torch.cuda.Event()
            copy_done.record(copy_stream)

            tensors = {"prefix_embeddings": pinned_prefix, "generated_token_ids": pending.token_ids}
            future = self._executor.submit(self._write_tensors, tensors, copy_done, pending.filename, lock_fd)
        except BaseException:
            if lock_fd is not None:
                os.close(lock_fd)
            raise
        self._req_futures[pending.req_id] = future
        future.add_done_callback(partial(self._on_write_done, pending.req_id))
        # The scheduler already released this request's blocks. Leave the
        # copy event with the writer so get_finished never reports finished_sending.

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        try:
            return super().get_finished(finished_req_ids)
        finally:
            for req_id in finished_req_ids:
                self.prefix_embeddings.pop(req_id, None)
