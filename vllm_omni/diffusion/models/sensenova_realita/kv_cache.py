# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Ported verbatim from OpenSenseNova/SenseNova-Realita (Apache-2.0) at a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
# sensenova_realita/models/kv_cache.py; only the imports differ.
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_omni.diffusion.models.sensenova_realita.streaming import audio_chunk_key

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.sensenova_realita.streaming import CacheKey, StreamingPlan


class KVCache:
    """Cache conditions, one motion prompt, and clean history.

    All blocks share the key and value workspaces. Use returned views on the
    same CUDA stream before the next cache call, even for a different block.
    Run attention calls sequentially.
    """

    def __init__(self, *, num_blocks: int, plan: "StreamingPlan") -> None:
        self.plan = plan
        self.num_blocks = num_blocks
        self._buffers: list[dict["CacheKey", tuple[torch.Tensor, torch.Tensor]]] = [
            {} for _ in range(num_blocks)
        ]
        self._prefix_keys: tuple["CacheKey", ...] = ()
        self._entry_key: "CacheKey" | None = None
        self._persist = False
        self._key_workspace: torch.Tensor | None = None
        self._value_workspace: torch.Tensor | None = None

    def prepare(
        self,
        entry_key: "CacheKey",
        prefix_keys: tuple["CacheKey", ...],
        *,
        persist: bool,
    ) -> None:
        if len(set(prefix_keys)) != len(prefix_keys):
            raise ValueError("cache prefix contains duplicate entries")
        if entry_key in prefix_keys:
            raise ValueError("cache entry cannot appear in its own prefix")
        is_prompt = entry_key[0] == "prompt"
        if is_prompt and any(key[0] == "prompt" for key in prefix_keys):
            raise ValueError("motion prompts cannot attend another motion prompt")
        missing = [key for key in prefix_keys if key not in self._buffers[0]]
        if missing:
            raise RuntimeError(f"cache prefix is missing entries: {missing}")
        if persist:
            if is_prompt:
                for block in self._buffers:
                    for key in tuple(block):
                        if key[0] == "prompt":
                            del block[key]
            elif entry_key in self._buffers[0]:
                raise RuntimeError(f"cache entry already exists: {entry_key}")
        self._prefix_keys = prefix_keys
        self._entry_key = entry_key
        self._persist = persist

    def begin_condition(self) -> None:
        if self._entry_key is None:
            raise RuntimeError("cache was not prepared for condition input")

    def begin_chunk(self, chunk_index: int) -> None:
        if self._entry_key is None:
            raise RuntimeError("cache was not prepared for chunk input")

    def prefix_position_ids(self, current_chunk_index: int) -> torch.Tensor:
        return self.plan.prefix_position_ids(self._prefix_keys, current_chunk_index)

    def condition_prefix_position_ids(self) -> torch.Tensor:
        positions = [self.plan.entry_position_ids(key) for key in self._prefix_keys]
        return (
            torch.cat(positions)
            if positions
            else self.plan.global_position_ids.new_empty((0, 3))
        )

    def get_and_update_kv_cache(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        block_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Return the prefix followed by current KV, with current entry offsets.

        With an empty prefix, return the inputs directly. For a nonempty prefix,
        clone the returned workspace views if needed after the next call.
        Persisted entries have storage independent of the workspaces.
        """
        if key.ndim != 4 or key.shape != value.shape:
            raise ValueError("KV tensors must have matching [B,L,H,D] shapes")
        if not 0 <= block_idx < self.num_blocks:
            raise IndexError(f"invalid transformer block {block_idx}")
        if self._entry_key is None:
            raise RuntimeError("cache was not prepared")
        block = self._buffers[block_idx]
        prefix_key = [block[item][0] for item in self._prefix_keys]
        prefix_value = [block[item][1] for item in self._prefix_keys]
        start = sum(item.shape[1] for item in prefix_key)

        # Copy workspace-backed inputs before reusing either workspace, so a
        # stored slice holds only its own allocation.
        stable_key = self._independent_input(key)
        stable_value = self._independent_input(value)
        if self._persist:
            block[self._entry_key] = (stable_key.detach(), stable_value.detach())
        end = start + key.shape[1]
        if not self._prefix_keys:
            return key, value, start, end
        self._key_workspace, joined_key = self._concatenate(
            [*prefix_key, stable_key], self._key_workspace
        )
        self._value_workspace, joined_value = self._concatenate(
            [*prefix_value, stable_value], self._value_workspace
        )
        return joined_key, joined_value, start, end

    def _independent_input(self, tensor: torch.Tensor) -> torch.Tensor:
        for workspace in (self._key_workspace, self._value_workspace):
            if (
                workspace is not None
                and tensor.device == workspace.device
                and tensor.untyped_storage().data_ptr()
                == workspace.untyped_storage().data_ptr()
            ):
                return tensor.clone()
        return tensor

    @staticmethod
    def _concatenate(
        tensors: list[torch.Tensor], workspace: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        current = tensors[-1]
        batch, _, heads, channels = current.shape
        dtype = current.dtype
        length = 0
        for tensor in tensors:
            if (tensor.shape[0], *tensor.shape[2:]) != (batch, heads, channels):
                raise ValueError("cached KV batch/head dimensions do not match")
            dtype = torch.promote_types(dtype, tensor.dtype)
            length += tensor.shape[1]
        compatible = (
            workspace is not None
            and workspace.device == current.device
            and workspace.dtype == dtype
            and (workspace.shape[0], *workspace.shape[2:]) == (batch, heads, channels)
        )
        if workspace is None or not compatible or workspace.shape[1] < length:
            capacity = (
                max(length, workspace.shape[1] * 2)
                if compatible and workspace is not None
                else length
            )
            workspace = torch.empty(
                (batch, capacity, heads, channels), device=current.device, dtype=dtype
            )
        offset = 0
        for tensor in tensors:
            end = offset + tensor.shape[1]
            workspace[:, offset:end].copy_(tensor)
            offset = end
        return workspace, workspace[:, :length]

    def finalize_condition(self) -> None:
        keep = set(self.plan.fixed_keys())
        for block in self._buffers:
            for key in tuple(block):
                if key[0] in {"global", "reference"} and key not in keep:
                    del block[key]
        self._reset_operation()

    def finish_chunk(self, chunk_index: int) -> None:
        next_chunk = chunk_index + 1
        keep_full = set()
        keep_audio = set()
        if next_chunk < self.plan.num_chunks:
            keep_full = set(self.plan.cached_history_indices(next_chunk))
            keep_audio = set(self.plan.recent_audio_indices(next_chunk)) - keep_full

        for entry in tuple(self._buffers[0]):
            kind, index = entry
            if kind == "chunk" and index not in keep_full:
                if index in keep_audio:
                    rows = self.plan.chunk_audio_row_slice(index)
                    for block in self._buffers:
                        key, value = block.pop(entry)
                        block[audio_chunk_key(index)] = (
                            key[:, rows].clone(),
                            value[:, rows].clone(),
                        )
                else:
                    for block in self._buffers:
                        del block[entry]
            elif kind == "audio_chunk" and index not in keep_audio:
                for block in self._buffers:
                    del block[entry]
        self._reset_operation()

    def _reset_operation(self) -> None:
        self._prefix_keys = ()
        self._entry_key = None
        self._persist = False

    def clear(self) -> None:
        self._buffers.clear()
        self._key_workspace = None
        self._value_workspace = None
        self._reset_operation()
