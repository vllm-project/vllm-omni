# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Omni lifecycle for hybrid attention + Mamba / linear-attention models.

Upstream MRv2 gives hybrid models ``MambaHybridModelState`` for their
recurrent-state bookkeeping, while the Omni runner drives preprocess,
postprocess and intermediate buffers through ``OmniModelState``. Both extend
``DefaultModelState`` and chain their overrides through ``super()``, so the
method resolution order runs the Omni hooks around the hybrid state ones.

Also hosts ``HybridCheckpointPool`` for 15 us single-stream D2D snapshots and
rollbacks of Gated DeltaNet / Mamba recurrent states (``C_floor`` / ``C_turn``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
from vllm.logger import init_logger
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_omni.core.sched.hybrid_checkpoint import HybridCheckpointOp
from vllm_omni.worker.model_states.omni_model_state import OmniModelState

logger = init_logger(__name__)


class HybridCheckpointPool:
    """Device-resident D2D snapshot pool for per-layer Mamba/GDN recurrent states.

    Each checkpoint slot holds a shallow copy of the recurrent state tensors
    (e.g. ``conv_state`` and ``ssm_state`` across all 30 GDN layers of
    Realtime1-Mini-Thinker: ~30 MB/slot in BF16, ~15 us D2D copy on H200/B200).
    Audio Encoder ring KV caches are intentionally excluded because ``C_floor``
    eager-end tails run with ``advance_cache=False``.
    """

    def __init__(self, max_slots: int) -> None:
        if max_slots < 0:
            raise ValueError(f"max_slots must be >= 0, got {max_slots}")
        self.max_slots = int(max_slots)
        self._buffers: list[torch.Tensor] | None = None
        self._active_slots: set[int] = set()

    def ensure_allocated(self, live_state_tensors: Sequence[torch.Tensor]) -> None:
        """Lazily allocate ``[max_slots, *per_slot_shape]`` matching ``live_state_tensors``."""
        if self._buffers is not None:
            return
        if self.max_slots == 0 or not live_state_tensors:
            self._buffers = []
            return
        self._buffers = [
            torch.empty(
                (self.max_slots, *tensor.shape[1:]),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            for tensor in live_state_tensors
        ]

    def save_slot(
        self,
        slot_id: int,
        live_state_tensors: Sequence[torch.Tensor],
        src_block_idx: int | Sequence[int],
    ) -> None:
        """Non-blocking single-stream D2D copy: ``live[src_block_idx] -> pool[slot_id]``."""
        if not 0 <= slot_id < self.max_slots:
            raise IndexError(f"slot_id {slot_id} out of bounds [0, {self.max_slots})")
        self.ensure_allocated(live_state_tensors)
        assert self._buffers is not None
        if isinstance(src_block_idx, int):
            indices = [src_block_idx] * len(live_state_tensors)
        else:
            indices = list(src_block_idx)
        for buf, live, idx in zip(self._buffers, live_state_tensors, indices, strict=True):
            buf[slot_id].copy_(live[idx], non_blocking=True)
        self._active_slots.add(slot_id)

    def restore_slot(
        self,
        slot_id: int,
        live_state_tensors: Sequence[torch.Tensor],
        dst_block_idx: int | Sequence[int],
    ) -> None:
        """Non-blocking single-stream D2D copy: ``pool[slot_id] -> live[dst_block_idx]``."""
        if slot_id not in self._active_slots or self._buffers is None:
            raise RuntimeError(f"Cannot restore unpopulated hybrid checkpoint slot {slot_id}")
        if isinstance(dst_block_idx, int):
            indices = [dst_block_idx] * len(live_state_tensors)
        else:
            indices = list(dst_block_idx)
        for buf, live, idx in zip(self._buffers, live_state_tensors, indices, strict=True):
            live[idx].copy_(buf[slot_id], non_blocking=True)

    def release_slot(self, slot_id: int) -> None:
        self._active_slots.discard(slot_id)

    def has_slot(self, slot_id: int) -> bool:
        return slot_id in self._active_slots


def apply_hybrid_checkpoint_ops(
    pool: HybridCheckpointPool,
    ops: Sequence[HybridCheckpointOp],
    *,
    phase: Literal["pre_update_requests", "pre_forward", "post_forward"],
    live_state_tensors: Sequence[torch.Tensor],
    mamba_block_idx_for_req: Callable[[str], int | Sequence[int] | None],
    req_states: Any | None = None,
    full_attn_block_tables: Sequence[Any] = (),
    apply_block_table_writes: Callable[[], None] | None = None,
    mtp_state: Any | None = None,
    data_plane: Any | None = None,
    truncate_block_tables: bool = True,
) -> int:
    """Apply scheduler-emitted ``HybridCheckpointOp``s on the worker CUDA stream.

    - ``phase="pre_update_requests"`` (before ``GPUModelRunner.update_requests``):
      truncates Full-Attention block tables to ``keep_num_blocks`` so upstream
      ``append_block_ids(..., overwrite=False)`` appends newly allocated suffix
      blocks at the exact truncated boundary.
    - ``phase="pre_forward"`` (after ``GPUModelRunner.update_requests``, before
      model forward): executes ``restore`` (D2D GDN state restore + MRv2
      ``req_states`` token/length/counter sync, MTP cache clear, and
      ``OmniRunnerDataPlane`` reset) and ``release`` ops.
    - ``phase="post_forward"`` (right after model forward on the same stream):
      executes ``save`` ops (D2D GDN state capture).

    Returns the number of ops applied in this phase.
    """
    applied = 0
    touched_req_states = False
    touched_block_tables = False

    def _truncate_bt(req_idx: int, keep_num_blocks: int) -> None:
        nonlocal touched_block_tables
        for bt in full_attn_block_tables:
            if hasattr(bt, "num_blocks_per_row"):
                bt.num_blocks_per_row[req_idx] = keep_num_blocks
            if hasattr(bt, "block_table_np"):
                bt.block_table_np[req_idx, keep_num_blocks:] = 0
            if hasattr(bt, "stage_write_row"):
                bt.stage_write_row(req_idx)
            touched_block_tables = True

    for op in ops:
        if phase == "pre_update_requests":
            if op.op != "restore" or req_states is None:
                continue
            req_idx = req_states.req_id_to_index.get(op.request_id)
            if req_idx is not None:
                _truncate_bt(req_idx, op.keep_num_blocks)
                applied += 1
            continue

        if phase == "pre_forward":
            if op.op == "release":
                pool.release_slot(op.slot_id)
                applied += 1
                continue
            if op.op != "restore":
                continue

            block_idx = mamba_block_idx_for_req(op.request_id)
            if block_idx is not None and live_state_tensors:
                pool.restore_slot(op.slot_id, live_state_tensors, block_idx)

            # Sync MRv2 request state tables if the request is currently resident.
            if req_states is not None:
                req_idx = req_states.req_id_to_index.get(op.request_id)
                if req_idx is not None:
                    new_total_len = op.target_tokens + len(op.append_token_ids)
                    if op.append_token_ids and hasattr(req_states, "all_token_ids"):
                        req_states.all_token_ids.stage_write(req_idx, op.target_tokens, list(op.append_token_ids))
                    if hasattr(req_states, "prompt_len") and hasattr(req_states.prompt_len, "np"):
                        req_states.prompt_len.np[req_idx] = new_total_len
                    if hasattr(req_states, "prefill_len") and hasattr(req_states.prefill_len, "np"):
                        req_states.prefill_len.np[req_idx] = new_total_len
                    if hasattr(req_states, "total_len"):
                        req_states.total_len.stage_write_elem(req_idx, new_total_len)
                    if op.max_tokens > 0 and hasattr(req_states, "max_seq_len"):
                        req_states.max_seq_len[req_idx] = new_total_len + op.max_tokens
                    req_states.num_computed_tokens.stage_write_elem(req_idx, op.target_tokens)
                    if hasattr(req_states, "num_computed_tokens_np"):
                        req_states.num_computed_tokens_np[req_idx] = op.target_tokens
                    if hasattr(req_states, "num_computed_prefill_tokens"):
                        req_states.num_computed_prefill_tokens[req_idx] = op.target_tokens
                    if hasattr(req_states, "draft_tokens") and req_states.draft_tokens is not None:
                        req_states.draft_tokens[req_idx].zero_()
                    touched_req_states = True

                    if truncate_block_tables:
                        _truncate_bt(req_idx, op.keep_num_blocks)

                    # Drop any residual MTP draft/hidden state for this request slot.
                    if mtp_state is not None:
                        clear_req = getattr(mtp_state, "clear_request", None) or getattr(
                            mtp_state, "remove_request", None
                        )
                        if callable(clear_req):
                            clear_req(req_idx)

            # Sync native data-plane tracking and discard uncommitted draft payloads.
            if data_plane is not None:
                reset_fn = getattr(data_plane, "reset_request_checkpoint", None)
                if callable(reset_fn):
                    reset_fn(op.request_id, op.target_tokens)
            applied += 1

        elif phase == "post_forward":
            if op.op != "save":
                continue
            block_idx = mamba_block_idx_for_req(op.request_id)
            if block_idx is not None and live_state_tensors:
                pool.save_slot(op.slot_id, live_state_tensors, block_idx)
            applied += 1

    if touched_req_states and req_states is not None and hasattr(req_states, "apply_staged_writes"):
        req_states.apply_staged_writes()
    if touched_block_tables and callable(apply_block_table_writes):
        apply_block_table_writes()
    return applied


class OmniMambaHybridModelState(OmniModelState, MambaHybridModelState):
    """Omni MRv2 model state for hybrid attention + GDN/Mamba models with checkpoint pool."""

    def __init__(self, vllm_config: Any, model: Any, encoder_cache: Any, device: torch.device) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        max_slots = int(getattr(vllm_config.scheduler_config, "max_num_seqs", 64)) * 2
        self.hybrid_checkpoint_pool = HybridCheckpointPool(max_slots=max_slots)
        self._mamba_live_state_tensors: list[torch.Tensor] = []
        self._mamba_tensor_group_ids: list[int] = []
        self._mamba_kv_group_ids: list[int] = []
        # MambaHybridModelState initializes num_accepted_tokens_gpu to all ones.
        # Without speculative decoding or prefix-cache/ReplaySSM/RecoverSSM
        # updates, every admission/step only rewrites 1 -> skip redundant launches.
        self._num_accepted_all_ones: bool = True

    def _super_add_request(self, req_index: int, new_req_data: Any) -> None:
        can_skip_fill = (
            getattr(self, "_num_accepted_all_ones", False)
            and getattr(self, "num_speculative_tokens", 1) == 0
            and not getattr(self, "prefix_caching", True)
            and not getattr(self, "_use_replayssm_trackers", True)
            and getattr(self, "recoverssm", None) is None
        )
        if can_skip_fill:
            super(MambaHybridModelState, self).add_request(req_index, new_req_data)
            return
        self._num_accepted_all_ones = False
        super()._super_add_request(req_index, new_req_data)

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        # When speculative decoding is disabled (num_speculative_tokens == 0),
        # upstream MambaHybridModelState clamps num_sampled via max(n, 1) == 1
        # for both int (dummy_run) and 1D Tensor (postprocess_sampled) inputs.
        can_skip_fill = (
            getattr(self, "_num_accepted_all_ones", False)
            and getattr(self, "num_speculative_tokens", 1) == 0
            and (isinstance(num_sampled, torch.Tensor) or (type(num_sampled) is int and num_sampled <= 1))
            and not getattr(self, "prefix_caching", True)
            and not getattr(self, "_use_replayssm_trackers", True)
            and getattr(self, "recoverssm", None) is None
        )
        if can_skip_fill:
            return
        self._num_accepted_all_ones = False
        super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)

    def initialize_kv_cache(self, kv_cache_config: Any, block_tables: Any) -> None:
        """Bind all live Mamba/GDN KV cache tensors automatically for checkpoint D2D ops."""
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self._discover_and_bind_mamba_state_tensors(kv_cache_config)

    @staticmethod
    def _flatten_state_tensors(obj: Any) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        if isinstance(obj, torch.Tensor):
            out.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                out.extend(OmniMambaHybridModelState._flatten_state_tensors(item))
        return out

    def _discover_and_bind_mamba_state_tensors(self, kv_cache_config: Any) -> int:
        """Extract all live Mamba/GDN state tensors (conv + ssm) from ``static_forward_context``."""
        groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
        fwd_ctx = getattr(getattr(self.vllm_config, "compilation_config", None), "static_forward_context", None)
        if not groups or not isinstance(fwd_ctx, dict):
            return 0
        mamba_group_ids: list[int] = []
        live_tensors: list[torch.Tensor] = []
        tensor_group_ids: list[int] = []
        seen_ids: set[int] = set()
        for gid, group in enumerate(groups):
            # Upstream vLLM #61452 stores per-layer specs in ``kv_cache_specs: dict[str, KVCacheSpec]``;
            # keep a fallback for legacy/test fakes exposing scalar ``kv_cache_spec`` + ``layer_names``.
            specs = getattr(group, "kv_cache_specs", None)
            if isinstance(specs, Mapping):
                layer_names = [
                    layer_name
                    for layer_name, spec in specs.items()
                    if spec is not None and "Mamba" in type(spec).__name__
                ]
            else:
                spec = getattr(group, "kv_cache_spec", None)
                layer_names = (
                    list(getattr(group, "layer_names", ()))
                    if spec is not None and "Mamba" in type(spec).__name__
                    else []
                )
            if not layer_names:
                continue
            mamba_group_ids.append(gid)
            for layer_name in layer_names:
                layer = fwd_ctx.get(layer_name)
                if layer is None:
                    continue
                kv_cache = getattr(layer, "kv_cache", None)
                if kv_cache is None:
                    continue
                for tensor in self._flatten_state_tensors(kv_cache):
                    if id(tensor) not in seen_ids:
                        seen_ids.add(id(tensor))
                        live_tensors.append(tensor)
                        tensor_group_ids.append(gid)
        if mamba_group_ids:
            self.bind_mamba_state_tensors(
                live_tensors,
                mamba_group_ids=mamba_group_ids,
                tensor_group_ids=tensor_group_ids,
            )
            logger.info(
                "HybridCheckpointPool bound %d live Mamba/GDN state tensors across %d group(s) (max_slots=%d)",
                len(live_tensors),
                len(mamba_group_ids),
                self.hybrid_checkpoint_pool.max_slots,
            )
        return len(live_tensors)

    def bind_mamba_state_tensors(
        self,
        live_state_tensors: Sequence[torch.Tensor],
        *,
        mamba_group_ids: Sequence[int] = (),
        tensor_group_ids: Sequence[int] | None = None,
    ) -> None:
        """Register live per-layer Mamba/GDN KV cache tensors for checkpoint D2D copies."""
        self._mamba_live_state_tensors = list(live_state_tensors)
        self._mamba_kv_group_ids = list(mamba_group_ids)
        if tensor_group_ids is not None:
            self._mamba_tensor_group_ids = list(tensor_group_ids)
        else:
            default_gid = mamba_group_ids[0] if mamba_group_ids else 0
            self._mamba_tensor_group_ids = [default_gid] * len(self._mamba_live_state_tensors)

    def apply_checkpoint_ops(
        self,
        ops: Sequence[HybridCheckpointOp],
        *,
        phase: Literal["pre_update_requests", "pre_forward", "post_forward"],
        mamba_block_idx_for_req: Callable[[str], int | Sequence[int] | None],
        req_states: Any | None = None,
        full_attn_block_tables: Sequence[Any] = (),
        apply_block_table_writes: Callable[[], None] | None = None,
        mtp_state: Any | None = None,
        data_plane: Any | None = None,
        truncate_block_tables: bool = True,
    ) -> int:
        if not ops:
            return 0
        applied = apply_hybrid_checkpoint_ops(
            self.hybrid_checkpoint_pool,
            ops,
            phase=phase,
            live_state_tensors=self._mamba_live_state_tensors,
            mamba_block_idx_for_req=mamba_block_idx_for_req,
            req_states=req_states,
            full_attn_block_tables=full_attn_block_tables,
            apply_block_table_writes=apply_block_table_writes,
            mtp_state=mtp_state,
            data_plane=data_plane,
            truncate_block_tables=truncate_block_tables,
        )
        # Keep align-mode GPU state index aligned when prefix caching is active.
        if (
            applied
            and phase == "pre_forward"
            and getattr(self, "_align_mode", False)
            and hasattr(self, "_mamba_state_idx_gpu")
            and req_states is not None
        ):
            mamba_bs = getattr(getattr(self, "cache_config", None), "mamba_block_size", None)
            if mamba_bs:
                for op in ops:
                    if op.op == "restore":
                        req_idx = req_states.req_id_to_index.get(op.request_id)
                        if req_idx is not None:
                            self._mamba_state_idx_gpu[req_idx].fill_(max(0, (op.target_tokens - 1) // int(mamba_bs)))
        return applied


__all__ = [
    "HybridCheckpointPool",
    "OmniMambaHybridModelState",
    "apply_hybrid_checkpoint_ops",
]
