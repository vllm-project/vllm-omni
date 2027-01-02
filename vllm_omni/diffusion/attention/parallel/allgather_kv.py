# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm_omni.diffusion.attention.backends.abstract import QueryRange
from vllm_omni.diffusion.attention.parallel.base import ParallelAttentionContext
from vllm_omni.diffusion.distributed.group_coordinator import (
    SequenceParallelGroupCoordinator,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata


# Models that all-gather K/V themselves (to overlap the collective with later
# projections) set this key in ``AttentionMetadata.extra`` so the strategy does
# not gather a second time. The joint handling and query-range slicing still run.
ALLGATHER_KV_PRE_GATHERED = "allgather_kv_gathered"


@dataclass(slots=True)
class AsyncSequenceAllGather:
    """An in-flight all-gather whose result is concatenated on the sequence dim."""

    output: torch.Tensor
    work: dist.Work
    batch_size: int
    local_seq_len: int

    def wait(self) -> torch.Tensor:
        """Block on the collective and return the ``(B, world * S_local, ...)`` tensor."""
        self.work.wait()
        world_size = self.output.shape[0] // self.batch_size
        return (
            self.output.view(
                world_size,
                self.batch_size,
                self.local_seq_len,
                *self.output.shape[2:],
            )
            .permute(1, 0, 2, *range(3, self.output.ndim + 1))
            .reshape(
                self.batch_size,
                world_size * self.local_seq_len,
                *self.output.shape[2:],
            )
        )


def async_all_gather_sequence(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
) -> AsyncSequenceAllGather:
    """Start an equal-shape all-gather for a ``(B, S_local, ...)`` tensor.

    The result matches ``SequenceParallelGroupCoordinator.all_gather(tensor, dim=1)``
    but returns immediately; call :meth:`AsyncSequenceAllGather.wait` to collect.
    """
    if tensor.ndim < 2:
        raise ValueError(f"AllGather-KV async all-gather expects at least 2 dimensions, got {tensor.shape}.")
    tensor = tensor.contiguous()
    world_size = dist.get_world_size(group)
    output = torch.empty(
        (world_size * tensor.shape[0], *tensor.shape[1:]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    work = dist.all_gather_into_tensor(output, tensor, group=group, async_op=True)
    return AsyncSequenceAllGather(
        output=output,
        work=work,
        batch_size=int(tensor.shape[0]),
        local_seq_len=int(tensor.shape[1]),
    )


@dataclass(frozen=True, slots=True)
class _AllGatherKVCtx(ParallelAttentionContext):
    pass


class AllGatherKVParallelAttention:
    """Compute local Q against AllGathered K/V."""

    _strict_mask_validation = False

    def __init__(
        self,
        sp_group: SequenceParallelGroupCoordinator,
    ) -> None:
        self._sp_group = sp_group
        self._allgather_group = sp_group.allgather_group
        self._sp_size = sp_group.allgather_world_size
        self._sp_rank = sp_group.allgather_rank

    @property
    def enabled(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return "allgather_kv"

    def pre_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ):
        joint_q = joint_k = joint_v = None
        joint_strategy = "front"
        if attn_metadata is not None:
            joint_q = attn_metadata.joint_query
            joint_k = attn_metadata.joint_key
            joint_v = attn_metadata.joint_value
            joint_strategy = attn_metadata.joint_strategy or "front"
        if joint_strategy not in {"front", "rear"}:
            raise ValueError(f"Unsupported joint_strategy: {joint_strategy!r}")

        extra = attn_metadata.extra if attn_metadata is not None else {}
        if extra.get(ALLGATHER_KV_PRE_GATHERED, False):
            # The model already holds the full K/V (e.g. BAGEL's overlapped
            # K -> V -> Q projection path); only the joint cat and query-range
            # slicing remain. The flag is ours, so it does not reach the kernel.
            k_img_full, v_img_full = key, value
            attn_metadata = replace(
                attn_metadata, extra={k: v for k, v in extra.items() if k != ALLGATHER_KV_PRE_GATHERED}
            )
        else:
            k_img_full = self._sp_group.all_gather(key, dim=1, group=self._allgather_group)
            v_img_full = self._sp_group.all_gather(value, dim=1, group=self._allgather_group)

        if joint_k is not None:
            if joint_k.shape[2] != key.shape[2]:
                raise ValueError(
                    "AllGather-KV SP expects joint_k to be GQA-compressed with the "
                    f"same num_kv_heads as the image shard, got joint_k.heads="
                    f"{joint_k.shape[2]} vs key.heads={key.shape[2]}."
                )
            if joint_strategy == "front":
                k_full = torch.cat([joint_k, k_img_full], dim=1)
                v_full = torch.cat([joint_v, v_img_full], dim=1)
            else:
                k_full = torch.cat([k_img_full, joint_k], dim=1)
                v_full = torch.cat([v_img_full, joint_v], dim=1)
        else:
            k_full, v_full = k_img_full, v_img_full

        joint_len = joint_q.shape[1] if joint_q is not None else 0
        logical_q_full_len = joint_len + k_img_full.shape[1]
        query_global_offset = k_full.shape[1] - logical_q_full_len
        if query_global_offset < 0:
            raise ValueError(
                "AllGather-KV SP global K length is shorter than the logical Q length: "
                f"k_len={k_full.shape[1]}, logical_q_len={logical_q_full_len}."
            )

        if joint_q is not None:
            if joint_strategy == "front":
                q_local = torch.cat([joint_q, query], dim=1)
            else:
                q_local = torch.cat([query, joint_q], dim=1)
        else:
            q_local = query

        attn_metadata = self._slice_attn_metadata_for_local_query(
            attn_metadata,
            q_local_len=q_local.shape[1],
            img_seq_local=query.shape[1],
            img_seq_full=k_img_full.shape[1],
            joint_len=joint_len,
            joint_strategy=joint_strategy,
            query_global_offset=query_global_offset,
        )

        attn_metadata = self._merge_joint_attn_mask(attn_metadata, k_full)

        return q_local, k_full, v_full, attn_metadata, _AllGatherKVCtx(name=self.name)

    @classmethod
    def _merge_joint_attn_mask(
        cls, attn_metadata: AttentionMetadata | None, key: torch.Tensor
    ) -> AttentionMetadata | None:
        """Own all 2D key-mask handling against the final, post-gather keys.

        For 2D key masks, True-fill the missing side and concatenate in
        ``joint_strategy`` order. Size the joint side from ``joint_key``
        because ``joint_query`` can be empty during cached-KV reuse. A provided
        image mask must cover the gathered global image keys. Without a
        separate joint mask, plain AllGather also accepts full key and
        pair masks unchanged.

        4D masks are handled by AllGather query-range slicing; combining one
        with a 2D joint mask fails closed instead of merging the two.
        """
        if attn_metadata is None:
            return attn_metadata
        joint_mask = attn_metadata.joint_attn_mask
        img_mask = attn_metadata.attn_mask
        if joint_mask is None and img_mask is None:
            return attn_metadata

        joint_k = attn_metadata.joint_key
        batch = key.shape[0]
        joint_len = joint_k.shape[1] if joint_k is not None else 0
        img_len = key.shape[1] - joint_len
        if not cls._strict_mask_validation and joint_mask is None:
            if joint_k is None or img_mask is None or tuple(img_mask.shape) != (batch, img_len):
                return attn_metadata

        joint_rank = joint_mask.ndim if joint_mask is not None else 2
        img_rank = img_mask.ndim if img_mask is not None else 2
        if joint_rank != 2:
            raise NotImplementedError(f"{cls.__name__} only supports a 2D joint_attn_mask (got ndim={joint_rank}).")
        if img_rank == 4:
            if joint_mask is not None:
                raise NotImplementedError(
                    f"{cls.__name__} cannot merge a 2D joint_attn_mask with a 4D "
                    "attn_mask: move the padding into a single mask, or set allgather_degree=1."
                )
            return attn_metadata
        if img_rank != 2:
            raise NotImplementedError(f"{cls.__name__} only supports 2D or 4D attn_mask (got ndim={img_rank}).")

        if joint_mask is not None and joint_k is None:
            raise ValueError(
                f"{cls.__name__} got a joint_attn_mask without joint K/V: "
                "the mask describes joint keys that would never be gathered."
            )

        if img_mask is not None and tuple(img_mask.shape) != (batch, img_len):
            raise ValueError(
                f"{cls.__name__} expects a 2D attn_mask covering the gathered "
                f"global image keys [batch={batch}, keys={img_len}], got {tuple(img_mask.shape)}."
            )
        if joint_mask is not None and tuple(joint_mask.shape) != (batch, joint_len):
            raise ValueError(
                f"{cls.__name__} got a joint_attn_mask inconsistent with the joint "
                f"keys: expected [batch={batch}, keys={joint_len}], got {tuple(joint_mask.shape)}."
            )

        if joint_len == 0:
            if img_mask is not None:
                attn_metadata.attn_mask = img_mask.bool().contiguous()
            return attn_metadata

        if joint_mask is None:
            joint_mask = torch.ones(batch, joint_len, dtype=torch.bool, device=key.device)
        if img_mask is None:
            img_mask = torch.ones(batch, img_len, dtype=torch.bool, device=key.device)
        joint_strategy = attn_metadata.joint_strategy or "front"
        merged = (
            torch.cat([joint_mask, img_mask], dim=1)
            if joint_strategy == "front"
            else torch.cat([img_mask, joint_mask], dim=1)
        )
        attn_metadata.attn_mask = merged.bool().contiguous()
        return attn_metadata

    def _remap_packed_query_metadata(
        self,
        attn_metadata: AttentionMetadata,
        *,
        img_start: int,
        img_seq_local: int,
        img_seq_full: int,
        joint_len: int,
    ) -> dict[str, Any]:
        """Rebuild packed query boundaries for this rank's local query shard.

        The producer's ``extra["cu_seqlens_q"]`` / ``max_seqlen_q`` describe
        the *global* packed layout, but after the gather this rank's Q holds
        only the image rows ``[img_start, img_start + img_seq_local)``. A
        packed backend (e.g. CUDA FlashAttention varlen) consumes those
        boundaries directly and never reads ``query_ranges``, so they must be
        intersected with the local span here. Every global document keeps
        exactly one -- possibly zero-length -- local entry: dropping empty
        entries would break the one-to-one pairing with the global key
        documents in ``cu_seqlens_k``.

        The intersection runs as device tensor ops, so no attention layer
        pays a ``.item()`` host sync. Key-side metadata stays global (K/V are
        gathered); ``max_seqlen_q`` keeps the producer value, which remains a
        safe upper bound of every local segment (kernels only use it for
        scheduling). ``packed_padding`` (the canonical single-document
        ``[0, total]`` view) narrows to the local valid query prefix while
        its key length keeps the global valid prefix, so consumers slice Q
        correctly and Q≠KV-length consumers fall back instead of truncating
        the gathered K/V.

        Packed metadata combined with joint attention is not defined yet (no
        producer emits both, and joint K/V would shift the key document
        boundaries); it fails closed.
        """
        extra = attn_metadata.extra
        if not extra or "cu_seqlens_q" not in extra:
            return {}
        if joint_len or attn_metadata.joint_key is not None:
            raise NotImplementedError(
                "AllGather-KV SP does not yet support packed cu_seqlens_q combined with joint "
                "attention. Run one request per forward, or set allgather_degree=1."
            )
        cu_q = extra["cu_seqlens_q"]
        span_lo, span_hi = img_start, img_start + img_seq_local
        local_lens = torch.clamp(torch.clamp(cu_q[1:], max=span_hi) - torch.clamp(cu_q[:-1], min=span_lo), min=0)
        local_cu = torch.zeros_like(cu_q)
        local_cu[1:] = torch.cumsum(local_lens, dim=0).to(cu_q.dtype)

        updates: dict[str, Any] = {"extra": {**extra, "cu_seqlens_q": local_cu}}
        packed_padding = attn_metadata.packed_padding
        if packed_padding is not None:
            valid_kv = int(extra.get("valid_kv_length") or img_seq_full)
            local_valid = max(min(valid_kv, span_hi) - span_lo, 0)
            updates["packed_padding"] = replace(
                packed_padding,
                q_length=local_valid,
                cu_seqlens_q=local_cu[:2].clone(),
            )
        return updates

    def _slice_attn_metadata_for_local_query(
        self,
        attn_metadata: AttentionMetadata | None,
        *,
        q_local_len: int,
        img_seq_local: int,
        img_seq_full: int,
        joint_len: int,
        joint_strategy: str,
        query_global_offset: int,
    ) -> AttentionMetadata | None:
        """Slice global query metadata for the local query shard."""
        if attn_metadata is None:
            return None

        img_start = self._sp_rank * img_seq_local
        img_end = img_start + img_seq_local
        if img_end > img_seq_full:
            raise ValueError(
                "AllGather-KV SP local image query range exceeds gathered image length: "
                f"rank={self._sp_rank}, img_start={img_start}, img_end={img_end}, img_seq_full={img_seq_full}."
            )

        if joint_strategy == "front":
            ranges = (
                *((QueryRange(0, joint_len, query_global_offset),) if joint_len else ()),
                QueryRange(joint_len, q_local_len, query_global_offset + joint_len + img_start),
            )
        else:
            ranges = (
                QueryRange(0, img_seq_local, query_global_offset + img_start),
                *((QueryRange(img_seq_local, q_local_len, query_global_offset + img_seq_full),) if joint_len else ()),
            )

        packed_updates = self._remap_packed_query_metadata(
            attn_metadata,
            img_start=img_start,
            img_seq_local=img_seq_local,
            img_seq_full=img_seq_full,
            joint_len=joint_len,
        )

        if attn_metadata.attn_mask is None:
            return replace(attn_metadata, query_ranges=ranges, **packed_updates)

        mask = attn_metadata.attn_mask
        if mask.ndim != 4:
            return replace(attn_metadata, query_ranges=ranges, **packed_updates)

        if mask.shape[-2] == q_local_len:
            local_mask = mask
        else:
            q_full_len = joint_len + img_seq_full
            if mask.shape[-2] != q_full_len:
                raise ValueError(
                    "AllGather-KV SP received an attention mask with incompatible Q length: "
                    f"mask_q={mask.shape[-2]}, expected local_q={q_local_len} or full_q={q_full_len} "
                    f"(joint_len={joint_len}, img_seq_local={img_seq_local}, img_seq_full={img_seq_full}."
                )

            parts = [
                mask[..., local_start : local_start + (r.local_end - r.local_start), :]
                for r in ranges
                for local_start in (r.global_start - query_global_offset,)
            ]
            local_mask = torch.cat(parts, dim=-2)

        if local_mask.shape[-2] != q_local_len:
            raise ValueError(
                "AllGather-KV SP produced an attention mask with incompatible local Q length: "
                f"mask_q={local_mask.shape[-2]}, q_local={q_local_len}."
            )
        return replace(attn_metadata, attn_mask=local_mask.contiguous(), query_ranges=ranges, **packed_updates)

    def post_attention(
        self,
        attn_output: torch.Tensor,
        ctx: ParallelAttentionContext | None,
    ) -> torch.Tensor:
        return attn_output
