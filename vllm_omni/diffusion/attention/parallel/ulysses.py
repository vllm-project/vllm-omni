# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion import envs
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.parallel.base import ParallelAttentionContext
from vllm_omni.diffusion.distributed.comm import SeqAllToAll4D
from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator
from vllm_omni.diffusion.distributed.packed_qkv import (
    packed_output_all_to_all,
    packed_qkv_all_to_all,
    packed_qkv_eligible,
)
from vllm_omni.diffusion.forward_context import (
    get_forward_context,
    get_ulysses_mode,
    is_forward_context_available,
)
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

# When advanced_uaa pads Q by the GQA ratio, MQA/very-uneven-GQA shapes can
# inflate the query-head count substantially (worst case: MQA @ U=N pads Q from
# H to N*H, an N x blow-up in Q attention work and temporary VRAM). Warn once
# per (Q, KV, world_size) tuple when the ratio crosses this threshold so users
# can pick a friendlier ulysses_degree if the overhead is unacceptable.
_UAA_PAD_RATIO_WARN_THRESHOLD = 1.5
_uaa_pad_ratio_warned: set[tuple[int, int, int, str]] = set()


def _maybe_warn_uaa_pad_ratio(
    query_head_cnt: int,
    kv_head_cnt: int,
    padded_query_head_cnt: int,
    ulysses_world_size: int,
    tensor_label: str,
) -> None:
    """Emit a one-shot warning when advanced_uaa padding materially inflates Q.

    The padding itself is mandatory for correctness (Ulysses splits along the
    head dim, so KV must be a multiple of ulysses_world_size and Q must stay a
    multiple of KV to remain a valid GQA shape). There is no cheap fallback,
    but the caller may want to know when the inflation is large enough to
    justify picking a different ulysses_degree.
    """
    if query_head_cnt <= 0 or padded_query_head_cnt <= query_head_cnt:
        return
    ratio = padded_query_head_cnt / query_head_cnt
    if ratio < _UAA_PAD_RATIO_WARN_THRESHOLD:
        return
    key = (query_head_cnt, kv_head_cnt, ulysses_world_size, tensor_label)
    if key in _uaa_pad_ratio_warned:
        return
    _uaa_pad_ratio_warned.add(key)
    logger.warning(
        "Ulysses advanced_uaa GQA padding inflates %s heads %.2fx "
        "(Q=%d, KV=%d, ulysses_degree=%d -> padded Q=%d). "
        "Attention FLOPs and temporary VRAM for this tensor grow by the same "
        "factor. If this is unacceptable, choose a ulysses_degree that divides "
        "KV_heads (or the GCD of Q/KV) to reduce or eliminate padding.",
        tensor_label,
        ratio,
        query_head_cnt,
        kv_head_cnt,
        ulysses_world_size,
        padded_query_head_cnt,
    )


def _a2a_permute_enabled(enabled: bool, scatter_idx: int, gather_idx: int, world_size: int) -> bool:
    """Whether the fused permute-free all-to-all applies (strict layout only)."""
    return enabled and world_size > 1 and scatter_idx == 2 and gather_idx == 1


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def _positive_divisors(n: int) -> list[int]:
    if n <= 0:
        return []
    divs = set()
    i = 1
    while i * i <= n:
        if n % i == 0:
            divs.add(i)
            divs.add(n // i)
        i += 1
    return sorted(divs)


@torch.compiler.disable
def _all_gather_int(pg: dist.ProcessGroup, value: int, *, device: torch.device) -> list[int]:
    """All-gather a scalar int across pg.

    Note: we use a device tensor so this works for NCCL subgroups (e.g. Ulysses/Ring).
    """
    world_size = dist.get_world_size(pg)
    if world_size == 1:
        return [int(value)]

    t = torch.tensor([int(value)], dtype=torch.int64, device=device)
    gathered = [torch.empty_like(t) for _ in range(world_size)]
    dist.all_gather(gathered, t, group=pg)
    return [int(x.item()) for x in gathered]


def _ulysses_all_to_all_any_qkv(
    pg: dist.ProcessGroup,
    x: torch.Tensor,  # (B, S_local, H, D)
    *,
    seq_lens: list[int],
    use_sync: bool,
    padded_head_cnt: int | None = None,
) -> tuple[torch.Tensor, int]:
    """UAA forward all-to-all: (B, S_local, H, D) -> (B, S_global, H_local, D).

    Returns:
        (resharded, orig_head_cnt)
    """
    world_size = dist.get_world_size(pg)
    if world_size == 1:
        return x, int(x.shape[2])

    bsz, s_local, head_cnt, head_dim = x.shape
    orig_head_cnt = int(head_cnt)
    if padded_head_cnt is None:
        padded_head_cnt = _ceil_div(orig_head_cnt, world_size) * world_size
    if padded_head_cnt < orig_head_cnt or padded_head_cnt % world_size != 0:
        raise ValueError(
            f"Invalid padded head count {padded_head_cnt} for original heads={orig_head_cnt}, world_size={world_size}."
        )
    head_pad = padded_head_cnt - orig_head_cnt
    if head_pad:
        x = F.pad(x, (0, 0, 0, head_pad))

    head_cnt_local = padded_head_cnt // world_size

    # (B, S_local, H, D) -> (world_size, S_local, B, H_local, D)
    x_t = x.reshape(bsz, s_local, world_size, head_cnt_local, head_dim).permute(2, 1, 0, 3, 4).contiguous()
    # (world_size, S_local, B, H_local, D) -> (world_size * S_local, B, H_local, D)
    x_t = x_t.flatten(0, 1)

    input_split_sizes = [s_local] * world_size
    output_split_sizes = seq_lens
    s_global = sum(output_split_sizes)

    out = torch.empty((s_global, bsz, head_cnt_local, head_dim), device=x.device, dtype=x.dtype)
    dist.all_to_all_single(
        out,
        x_t,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=pg,
    )
    if use_sync:
        current_omni_platform.synchronize()

    # (S_global, B, H_local, D) -> (B, S_global, H_local, D)
    out = out.permute(1, 0, 2, 3).contiguous()
    return out, orig_head_cnt


def _ulysses_all_to_all_any_o(
    pg: dist.ProcessGroup,
    x: torch.Tensor,  # (B, S_global, H_local, D)
    *,
    seq_lens: list[int],
    local_seq_len: int,
    orig_head_cnt: int,
    use_sync: bool,
) -> torch.Tensor:
    """UAA reverse all-to-all: (B, S_global, H_local, D) -> (B, S_local, H, D)."""
    world_size = dist.get_world_size(pg)
    if world_size == 1:
        return x

    bsz, s_global, head_cnt_local, head_dim = x.shape
    s_local = local_seq_len

    # (B, S_global, H_local, D) -> (S_global, B, H_local, D)
    x_t = x.permute(1, 0, 2, 3).contiguous()

    input_split_sizes = seq_lens
    output_split_sizes = [s_local] * world_size

    out = torch.empty((world_size * s_local, bsz, head_cnt_local, head_dim), device=x.device, dtype=x.dtype)
    dist.all_to_all_single(
        out,
        x_t,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=pg,
    )
    if use_sync:
        current_omni_platform.synchronize()

    # (world_size * S_local, B, H_local, D) -> (B, S_local, H, D)
    out = out.reshape(world_size, s_local, bsz, head_cnt_local, head_dim).permute(2, 1, 0, 3, 4).contiguous()
    out = out.reshape(bsz, s_local, world_size * head_cnt_local, head_dim)

    if out.shape[2] != orig_head_cnt:
        out = out[:, :, :orig_head_cnt, :].contiguous()
    return out


@dataclass(frozen=True, slots=True)
class _UlyssesCtx(ParallelAttentionContext):
    """Per-forward context for Ulysses sequence-parallel attention."""

    ulysses_pg: dist.ProcessGroup
    scatter_idx: int
    gather_idx: int
    use_sync: bool
    joint_len: int = 0
    joint_strategy: str = "front"
    # Joint q/k/v were sequence-sharded instead of replicated: the joint output must take the
    # reverse all-to-all back to this rank's rows, not an all-gather over heads.
    joint_sharded: bool = False
    # True joint length vs. the padded chunk total the seq->head exchange returns, when a
    # sequence-sharded joint pads its rows to an equal per-rank chunk.
    joint_valid_len: int = 0
    joint_padded_len: int = 0
    # UAA (Ulysses Anything Attention) metadata
    use_uaa: bool = False
    uaa_seq_lens: tuple[int, ...] = ()
    uaa_local_seq_len: int = 0
    orig_head_cnt: int = 0
    joint_orig_head_cnt: int = 0
    use_packed_qkv: bool = False


class UlyssesParallelAttention:
    """Ulysses sequence-parallel strategy (all-to-all over seq/head dims).

    This preserves the semantics previously implemented in
    `Attention._forward_ulysses`:
    - If `AttentionMetadata.joint_*` is provided, joint_query/key/value are
      concatenated *after* all-to-all.
    - joint_key/value are assumed to be replicated across SP ranks and are sliced
      by ulysses head rank before concatenation. With
      `AttentionMetadata.joint_sharded` they are instead sequence-sharded (this
      rank owns its rows) and travel through the same seq->head all-to-all as the
      query, which yields the full joint sequence on every rank; the joint output
      then takes the reverse all-to-all back to this rank's rows.
    """

    def __init__(
        self,
        sp_group: SequenceParallelGroupCoordinator,
        scatter_idx: int,
        gather_idx: int,
        use_sync: bool,
        ulysses_a2a_permute: bool = False,
        ce_overlap_chunks: int = 0,
        strict_pure: bool = False,
        ce_overlap_chunk_sizes: tuple[int, ...] | None = None,
    ) -> None:
        self._sp_group = sp_group
        self.ce_overlap_chunks = int(ce_overlap_chunks)
        self.ce_overlap_chunk_sizes = ce_overlap_chunk_sizes
        self._ulysses_pg = sp_group.ulysses_group
        self._scatter_idx = scatter_idx
        self._gather_idx = gather_idx
        self._use_sync = use_sync
        self._ulysses_a2a_permute = ulysses_a2a_permute
        # Every rank must use the same setting. Unsupported layouts keep their
        # existing exchange, and explicit symmetric memory takes precedence.
        # The head-chunk overlap owns its exchange, so it is mutually exclusive with
        # the packed QKV exchange (on CUDA the two already exclude each other through
        # the copy-engine requirement).
        self._packed_qkv = not ulysses_a2a_permute and self.ce_overlap_chunks == 0 and envs.VLLM_OMNI_PACKED_QKV
        self.qkv_head_partitions = (
            sp_group.ulysses_world_size * max(1, self.ce_overlap_chunks)
            if strict_pure and ce_overlap_chunk_sizes is None and not (ulysses_a2a_permute or self._packed_qkv)
            else 1
        )
        if ulysses_a2a_permute:
            from vllm_omni.diffusion.distributed.a2a_permute import (
                ensure_a2a_permute_available,
                validate_a2a_permute_config,
            )

            validate_a2a_permute_config(
                ulysses_degree=sp_group.ulysses_world_size,
                ring_degree=sp_group.ring_world_size,
                allgather_degree=sp_group.allgather_world_size,
                scatter_idx=scatter_idx,
                gather_idx=gather_idx,
            )
            if _a2a_permute_enabled(ulysses_a2a_permute, scatter_idx, gather_idx, sp_group.ulysses_world_size):
                ensure_a2a_permute_available()

    @property
    def enabled(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return "ulysses"

    def _exchange_head_partitions(self, x: torch.Tensor) -> torch.Tensor:
        """Send rank-major QKV directly, rejoining split groups only for the standard fallback."""
        world_size = self._sp_group.ulysses_world_size
        if x.shape[0] != world_size:
            by_rank = x.unflatten(0, (world_size, self.ce_overlap_chunks))
            x = by_rank.transpose(1, 2).flatten(2, 3)
        received = torch.empty_like(x)
        dist.all_to_all_single(received, x, group=self._ulysses_pg)
        if self._use_sync:
            current_omni_platform.synchronize()
        return received.flatten(0, 1).unsqueeze(0)

    def pre_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
        defer_joint: bool = False,
    ):
        """Reshard Q/K/V for Ulysses.

        Args:
            defer_joint: Leave joint q/k/v out of the resharded tensors and
                only record this rank's head-sliced joint tensors (and any 2D
                key mask, untouched) in ``attn_metadata``. The composed
                Ulysses x AllGather-KV strategy re-attaches them after its own
                K/V gather; attaching them earlier would replicate the joint
                K/V once per AllGather rank.
        """
        mode = get_ulysses_mode(default="strict")
        if self._ulysses_a2a_permute:
            from vllm_omni.diffusion.distributed.a2a_permute import validate_a2a_permute_config

            validate_a2a_permute_config(ulysses_mode=mode)
        ulysses_world_size = self._sp_group.ulysses_world_size
        use_packed_qkv = False
        gate_compress = None
        if attn_metadata is not None:
            candidate = attn_metadata.extra.get("gate_compress")
            if isinstance(candidate, torch.Tensor):
                if candidate.shape != query.shape:
                    raise ValueError(
                        f"gate_compress must match pre-Ulysses query shape, got {candidate.shape} vs {query.shape}"
                    )
                gate_compress = candidate

        # advanced_uaa pads non-divisible head counts before the Ulysses
        # all-to-all. This also holds in hybrid Ulysses+Ring: Q is derived
        # from the padded K/V count by the GQA ratio (see below), so padded
        # heads pair with padded heads; non-GQA layouts are rejected below.

        joint_tensor_query = joint_tensor_key = joint_tensor_value = None
        joint_strategy = "front"
        joint_sharded = False
        joint_valid_len = 0
        joint_padded_len = 0
        joint_len = 0
        joint_orig_head_cnt = 0

        if attn_metadata is not None:
            joint_tensor_query = attn_metadata.joint_query
            joint_tensor_key = attn_metadata.joint_key
            joint_tensor_value = attn_metadata.joint_value
            joint_strategy = attn_metadata.joint_strategy
            joint_sharded = attn_metadata.joint_sharded
            joint_valid_len = attn_metadata.joint_valid_len

        is_joint = False
        if joint_tensor_query is not None and joint_tensor_key is not None and joint_tensor_value is not None:
            supported_joint_strategy = ["front", "rear"]
            if joint_strategy not in supported_joint_strategy:
                raise ValueError(
                    f"joint_strategy: {joint_strategy} not supported."
                    f" supported joint strategy: {supported_joint_strategy}"
                )

            # Slice joint_query for this Ulysses rank
            # joint_query is (B, S, H, D). We split H (dim 2).
            ulysses_rank = self._sp_group.ulysses_rank
            joint_q_head_cnt = int(joint_tensor_query.shape[-2])
            joint_k_head_cnt = int(joint_tensor_key.shape[-2])
            joint_v_head_cnt = int(joint_tensor_value.shape[-2])
            joint_orig_head_cnt = joint_q_head_cnt

            if joint_sharded and (
                mode == "advanced_uaa" or self._ulysses_a2a_permute or self._sp_group.ring_world_size > 1
            ):
                # Only the plain strict-mode exchange is implemented for a sequence-sharded joint:
                # the padded/permuted layouts have no matching reverse path here.
                raise NotImplementedError(
                    "joint_sharded (sequence-sharded joint q/k/v) requires ulysses_mode='strict', "
                    "ulysses_degree-only SP and no permute-free all-to-all."
                )

            if joint_k_head_cnt != joint_v_head_cnt or joint_q_head_cnt % joint_k_head_cnt != 0:
                raise ValueError(
                    "Ulysses joint attention requires equal K/V head counts and joint query "
                    "heads to be a multiple of joint KV heads, got "
                    f"joint_Q={joint_q_head_cnt}, joint_K={joint_k_head_cnt}, joint_V={joint_v_head_cnt}."
                )

            if mode == "advanced_uaa":
                # Pad joint KV to a world_size multiple, then derive joint Q by the
                # GQA ratio so the ratio survives the head-dim split (mirrors the
                # main-tensor path below; e.g. 28Q/7KV at SP2 becomes 32/8).
                padded_joint_kv_head_cnt = _ceil_div(joint_k_head_cnt, ulysses_world_size) * ulysses_world_size
                gqa_ratio = joint_q_head_cnt // joint_k_head_cnt
                padded_joint_q_head_cnt = padded_joint_kv_head_cnt * gqa_ratio
                _maybe_warn_uaa_pad_ratio(
                    joint_q_head_cnt,
                    joint_k_head_cnt,
                    padded_joint_q_head_cnt,
                    ulysses_world_size,
                    "joint_query",
                )

                joint_q_pad = padded_joint_q_head_cnt - joint_q_head_cnt
                joint_kv_pad = padded_joint_kv_head_cnt - joint_k_head_cnt
                if joint_q_pad:
                    joint_tensor_query = F.pad(joint_tensor_query, (0, 0, 0, joint_q_pad))
                if joint_kv_pad:
                    joint_tensor_key = F.pad(joint_tensor_key, (0, 0, 0, joint_kv_pad))
                    joint_tensor_value = F.pad(joint_tensor_value, (0, 0, 0, joint_kv_pad))
                joint_q_head_cnt = padded_joint_q_head_cnt
                joint_k_head_cnt = padded_joint_kv_head_cnt
            else:
                for name, cnt in (
                    ("joint_query", joint_q_head_cnt),
                    ("joint_key", joint_k_head_cnt),
                    ("joint_value", joint_v_head_cnt),
                ):
                    if cnt % ulysses_world_size != 0:
                        supported = _positive_divisors(cnt)
                        raise ValueError(
                            "Ulysses-SP strict mode requires joint head_cnt divisible by ulysses_degree. "
                            f"{name}_head_cnt={cnt}, ulysses_degree={ulysses_world_size}. "
                            f"Try ulysses_degree in {supported}, or set ulysses_mode='advanced_uaa'."
                        )

            if joint_sharded:
                # This rank owns its rows of the joint sequence, so the joint tensors take the same
                # seq->head all-to-all as the main query: every rank ends up with the full joint
                # sequence for its own head slice, which is what the concatenation below expects.
                joint_tensor_query, joint_tensor_key, joint_tensor_value = self._sequence_sharded_joint_all_to_all(
                    joint_tensor_query,
                    joint_tensor_key,
                    joint_tensor_value,
                    ulysses_world_size,
                )
                joint_padded_len = joint_tensor_query.shape[1]
                if 0 < joint_valid_len < joint_padded_len:
                    # Each rank padded its rows to an equal chunk, so the exchange returns
                    # `chunk_len * SP` rows with the padding at the global tail. Drop it: the
                    # attention then sees exactly the real joint sequence.
                    joint_tensor_query = joint_tensor_query[:, :joint_valid_len]
                    joint_tensor_key = joint_tensor_key[:, :joint_valid_len]
                    joint_tensor_value = joint_tensor_value[:, :joint_valid_len]
                joint_len = joint_tensor_query.shape[1]
            else:
                attn_heads_per_ulysses_rank_q = joint_q_head_cnt // ulysses_world_size

                joint_tensor_query = joint_tensor_query[
                    ...,
                    attn_heads_per_ulysses_rank_q * ulysses_rank : attn_heads_per_ulysses_rank_q * (ulysses_rank + 1),
                    :,
                ]

                joint_len = joint_tensor_query.shape[1]

            is_joint = True
        elif joint_tensor_query is None and joint_tensor_key is None and joint_tensor_value is None:
            pass
        else:
            raise ValueError("joint_query, joint_key, and joint_value should be None or not None simultaneously.")

        if is_joint:
            if not joint_sharded:
                # Slice joint key/value heads for this ulysses rank.
                # Using the KV head count (post-pad in advanced_uaa) so the per-rank
                # KV shape matches the main K/V slice and preserves the GQA ratio.
                attn_heads_per_ulysses_rank_kv = joint_k_head_cnt // ulysses_world_size

                joint_tensor_key = joint_tensor_key[
                    ...,
                    attn_heads_per_ulysses_rank_kv * ulysses_rank : attn_heads_per_ulysses_rank_kv * (ulysses_rank + 1),
                    :,
                ]
                joint_tensor_value = joint_tensor_value[
                    ...,
                    attn_heads_per_ulysses_rank_kv * ulysses_rank : attn_heads_per_ulysses_rank_kv * (ulysses_rank + 1),
                    :,
                ]

                # Update metadata with sliced tensors so Ring attention can use them if needed
                if attn_metadata is not None:
                    attn_metadata.joint_key = joint_tensor_key
                    attn_metadata.joint_value = joint_tensor_value
                    # Also expose the head-sliced joint query unconditionally so the
                    # metadata stays q/k/v-consistent; the non-defer paths below
                    # concatenate the joint tensors into Q/K/V and never read this
                    # field back, so writing it is harmless there.
                    attn_metadata.joint_query = joint_tensor_query

        ulysses_world_size = self._sp_group.ulysses_world_size
        if mode == "advanced_uaa":
            if self._scatter_idx != 2 or self._gather_idx != 1:
                raise ValueError(
                    "ulysses_mode='advanced_uaa' currently only supports scatter_idx=2, gather_idx=1 "
                    f"(got scatter_idx={self._scatter_idx}, gather_idx={self._gather_idx})."
                )

            if is_forward_context_available() and get_forward_context().sp_rank_local_seq_lens_equal:
                # auto_pad already made every rank's shard the same length, so
                # the lengths are known without a collective. Keep local_seq_len
                # as a SymInt (no int()) so torch.compile(dynamic=True) does not
                # specialize on it, and skip the host sync + graph break that
                # _all_gather_int would introduce in every attention call.
                local_seq_len = query.shape[1]
                seq_lens = [local_seq_len] * ulysses_world_size
            else:
                local_seq_len = int(query.shape[1])
                seq_lens = _all_gather_int(
                    self._ulysses_pg,
                    local_seq_len,
                    device=query.device,
                )
            s_global = sum(seq_lens)

            # In hybrid Ulysses+Ring, Ring attention uses P2P send/recv with fixed-shape
            # buffers. This requires all ring ranks to have the same seq_len after the
            # Ulysses all-to-all (i.e. per-ring-rank S_global must match).
            if self._sp_group.ring_world_size > 1:
                ring_s_globals = _all_gather_int(self._sp_group.ring_group, s_global, device=query.device)
                if len(set(ring_s_globals)) != 1:
                    raise ValueError(
                        "ulysses_mode='advanced_uaa' with hybrid Ulysses+Ring requires the "
                        "post-Ulysses seq_len to be equal across ring ranks, but got "
                        f"{ring_s_globals} (ring_degree={self._sp_group.ring_world_size}). "
                        "This typically means the input sequence was not evenly shardable across the ring. "
                        "Try setting ring_degree=1, or choose a sequence length divisible by ring_degree."
                    )

            # Pad KV to a world_size multiple, then scale Q by the GQA ratio so
            # the ratio survives the head-dim split (e.g. 28Q/7KV at SP2 becomes
            # 32/8, i.e. 16/4 per rank -- padding each independently would give
            # 14/4, which is not a valid GQA shape).
            #
            # Overhead: padded_Q = ceil(KV/U)*U * (Q/KV). This is exact for
            # well-aligned shapes (0% overhead when U divides KV) but can be
            # substantial for uneven GQA/MQA: 28Q/7KV @ U=2 pads to 32Q (+14%),
            # 32Q/1KV @ U=8 pads to 256Q (8x). _maybe_warn_uaa_pad_ratio()
            # surfaces a one-shot warning once the blow-up crosses
            # _UAA_PAD_RATIO_WARN_THRESHOLD so callers can adjust
            # ulysses_degree if the extra work / VRAM is unacceptable.
            query_head_cnt = int(query.shape[2])
            kv_head_cnt = int(key.shape[2])
            if key.shape[2] != value.shape[2] or query_head_cnt % kv_head_cnt != 0:
                raise ValueError(
                    "Ulysses GQA requires equal K/V head counts and query heads "
                    f"to be a multiple of KV heads, got Q={query_head_cnt}, "
                    f"K={kv_head_cnt}, V={int(value.shape[2])}."
                )
            padded_kv_head_cnt = _ceil_div(kv_head_cnt, ulysses_world_size) * ulysses_world_size
            padded_query_head_cnt = padded_kv_head_cnt * (query_head_cnt // kv_head_cnt)
            _maybe_warn_uaa_pad_ratio(
                query_head_cnt,
                kv_head_cnt,
                padded_query_head_cnt,
                ulysses_world_size,
                "query",
            )

            query, orig_head_cnt = _ulysses_all_to_all_any_qkv(
                self._ulysses_pg,
                query,
                seq_lens=seq_lens,
                use_sync=self._use_sync,
                padded_head_cnt=padded_query_head_cnt,
            )
            key, _ = _ulysses_all_to_all_any_qkv(
                self._ulysses_pg,
                key,
                seq_lens=seq_lens,
                use_sync=self._use_sync,
                padded_head_cnt=padded_kv_head_cnt,
            )
            value, _ = _ulysses_all_to_all_any_qkv(
                self._ulysses_pg,
                value,
                seq_lens=seq_lens,
                use_sync=self._use_sync,
                padded_head_cnt=padded_kv_head_cnt,
            )
            if gate_compress is not None:
                # gate_compress mirrors the query layout, so it must follow the
                # same GQA-derived head padding as the query all-to-all.
                gate_compress, _ = _ulysses_all_to_all_any_qkv(
                    self._ulysses_pg,
                    gate_compress,
                    seq_lens=seq_lens,
                    use_sync=self._use_sync,
                    padded_head_cnt=padded_query_head_cnt,
                )
        elif attn_metadata is not None and attn_metadata.extra.get("qkv_head_partitions", 1) > 1:
            partitions = attn_metadata.extra.pop("qkv_head_partitions")
            if partitions != self.qkv_head_partitions or any(
                t.shape[0] != partitions or not t.is_contiguous() for t in (query, key, value)
            ):
                raise ValueError("Expected contiguous Q/K/V grouped by Ulysses destination rank")
            query = self._exchange_head_partitions(query)
            key = self._exchange_head_partitions(key)
            value = self._exchange_head_partitions(value)
        else:
            # Strict mode: fail fast with actionable errors for head divisibility.
            for name, t in (("query", query), ("key", key), ("value", value)):
                head_cnt = int(t.shape[2])
                if head_cnt % ulysses_world_size != 0:
                    supported = _positive_divisors(head_cnt)
                    raise ValueError(
                        "Ulysses-SP strict mode requires head_cnt divisible by ulysses_degree. "
                        f"{name}_head_cnt={head_cnt}, ulysses_degree={ulysses_world_size}. "
                        f"Try ulysses_degree in {supported}, or set ulysses_mode='advanced_uaa'."
                    )

            # (bs, seq_len/P, head_cnt, head_size) -> (bs, seq_len, head_cnt/P, head_size)
            if _a2a_permute_enabled(
                self._ulysses_a2a_permute,
                self._scatter_idx,
                self._gather_idx,
                ulysses_world_size,
            ):
                # Keep optional transports lazy so default Ulysses does not
                # require the CUDA symmetric-memory or Triton backends.
                from vllm_omni.diffusion.distributed.a2a_permute import ulysses_qkv_fwd, ulysses_qkv_fwd_group

                group_name = self._ulysses_pg.group_name
                # Q/K/V come back as views of the shared workspace; attention
                # consumes them before the output exchange reuses it. Exchange
                # the gate first, since it is copied out and stored in metadata.
                if gate_compress is not None:
                    gate_compress = ulysses_qkv_fwd(gate_compress, group_name, ulysses_world_size)
                query, key, value = ulysses_qkv_fwd_group(
                    query, key, value, group_name, ulysses_world_size, zero_copy=True
                )
                if self._use_sync:
                    current_omni_platform.synchronize()
            elif (
                self._packed_qkv
                and self._scatter_idx == 2
                and self._gather_idx == 1
                and gate_compress is None
                and packed_qkv_eligible(query, key, value, ulysses_world_size)
            ):
                query, key, value = packed_qkv_all_to_all(self._ulysses_pg, query, key, value, self._use_sync)
                use_packed_qkv = True
            else:
                query = SeqAllToAll4D.apply(
                    self._ulysses_pg, query, self._scatter_idx, self._gather_idx, self._use_sync
                )
                key = SeqAllToAll4D.apply(self._ulysses_pg, key, self._scatter_idx, self._gather_idx, self._use_sync)
                value = SeqAllToAll4D.apply(
                    self._ulysses_pg, value, self._scatter_idx, self._gather_idx, self._use_sync
                )
                if gate_compress is not None:
                    gate_compress = SeqAllToAll4D.apply(
                        self._ulysses_pg, gate_compress, self._scatter_idx, self._gather_idx, self._use_sync
                    )
            seq_lens = []
            local_seq_len = 0
            orig_head_cnt = 0

        if is_joint and not defer_joint:
            # Concatenate joint query AFTER AllToAll
            # Image query is now (B, S, H/P, D). Joint query is (B, S_txt, H/P, D).
            # This is dimensionally consistent.
            if joint_strategy == "rear":
                query = torch.cat([query, joint_tensor_query], dim=1)
            else:
                query = torch.cat([joint_tensor_query, query], dim=1)

        # Check if Ring Attention is also active (Hybrid mode)
        # If Ring is active, we should NOT concatenate joint_key/value to k/v here.
        # Instead, they should remain in attn_metadata and be passed to the Ring kernel.
        use_ring = self._sp_group.ring_world_size > 1

        if is_joint and not use_ring and not defer_joint:
            # Concatenate joint key/value after all-to-all ONLY for pure Ulysses (Local Attention).
            if joint_strategy == "front":
                key = torch.cat([joint_tensor_key, key], dim=1)
                value = torch.cat([joint_tensor_value, value], dim=1)
            else:  # "rear"
                key = torch.cat([key, joint_tensor_key], dim=1)
                value = torch.cat([value, joint_tensor_value], dim=1)

        if gate_compress is not None and attn_metadata is not None:
            # The VSA compression gate follows the same S<->H all-to-all as
            # Q/K/V so every rank sees the full packed sequence for its local
            # head shard, matching FastVideo's DistributedAttention_VSA.
            attn_metadata.extra["gate_compress"] = gate_compress

        ctx = _UlyssesCtx(
            name=self.name,
            ulysses_pg=self._ulysses_pg,
            scatter_idx=self._scatter_idx,
            gather_idx=self._gather_idx,
            use_sync=self._use_sync,
            joint_len=joint_len,
            joint_strategy=joint_strategy,
            joint_sharded=joint_sharded,
            joint_valid_len=joint_len if joint_sharded else 0,
            joint_padded_len=joint_padded_len,
            use_uaa=(mode == "advanced_uaa"),
            uaa_seq_lens=tuple(seq_lens) if mode == "advanced_uaa" else (),
            uaa_local_seq_len=local_seq_len if mode == "advanced_uaa" else 0,
            orig_head_cnt=int(orig_head_cnt) if mode == "advanced_uaa" else 0,
            joint_orig_head_cnt=int(joint_orig_head_cnt) if mode == "advanced_uaa" else 0,
            use_packed_qkv=use_packed_qkv,
        )
        use_2d_mask = False
        if attn_metadata is not None:
            if attn_metadata.attn_mask is not None and attn_metadata.attn_mask.ndim == 2:
                use_2d_mask = True
            if attn_metadata.joint_attn_mask is not None and attn_metadata.joint_attn_mask.ndim == 2:
                use_2d_mask = True

        if attn_metadata is not None and use_2d_mask and not defer_joint:
            if is_joint:
                if attn_metadata.joint_attn_mask is None and attn_metadata.attn_mask is None:
                    attn_metadata.attn_mask = None
                else:
                    if attn_metadata.attn_mask is None:
                        assert attn_metadata.joint_attn_mask is not None
                        attn_metadata.attn_mask = torch.ones(
                            [key.shape[0], key.shape[1] - attn_metadata.joint_attn_mask.shape[1]],
                            dtype=torch.bool,
                            device=key.device,
                        )
                    elif attn_metadata.joint_attn_mask is None:
                        attn_metadata.joint_attn_mask = torch.ones(
                            [key.shape[0], key.shape[1] - attn_metadata.attn_mask.shape[1]],
                            dtype=torch.bool,
                            device=key.device,
                        )
                    attn_metadata.attn_mask = (
                        torch.cat([attn_metadata.joint_attn_mask, attn_metadata.attn_mask], dim=1)
                        if joint_strategy == "front"
                        else torch.cat([attn_metadata.attn_mask, attn_metadata.joint_attn_mask], dim=1)
                    )

            if attn_metadata.attn_mask is not None:
                # A 2D mask describes keys. Joint attention may provide K/V-only
                # context, so key and query lengths are not necessarily equal.
                assert attn_metadata.attn_mask.shape[1] == key.shape[1], (
                    f"attn_mask length: {attn_metadata.attn_mask.shape[1]} != key length: {key.shape[1]}"
                )
                attn_metadata.attn_mask = attn_metadata.attn_mask.bool().contiguous()
        return query, key, value, attn_metadata, ctx

    def _sequence_sharded_joint_all_to_all(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        ulysses_world_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward exchange for sequence-sharded joint q/k/v.

        The joint tensors hold this rank's own rows, so they need the same seq->head
        all-to-all as the query to become (B, S_joint_global, H/P, D) on every rank.
        """
        if (
            self._packed_qkv
            and self._scatter_idx == 2
            and self._gather_idx == 1
            and packed_qkv_eligible(query, key, value, ulysses_world_size)
        ):
            return packed_qkv_all_to_all(self._ulysses_pg, query, key, value, self._use_sync)
        return tuple(
            SeqAllToAll4D.apply(self._ulysses_pg, tensor, self._scatter_idx, self._gather_idx, self._use_sync)
            for tensor in (query, key, value)
        )

    def _reverse_seq_all_to_all(self, tensor: torch.Tensor, ctx: _UlyssesCtx) -> torch.Tensor:
        """Ulysses reverse exchange: (B, S, H/P, D) -> (B, S/P, H, D).

        SeqAllToAll4D handles: Scatter gather_idx, Gather scatter_idx.
        Forward: Scatter 2 (H), Gather 1 (S). Reverse: Scatter 1 (S), Gather 2 (H).
        """
        if ctx.use_uaa:
            return _ulysses_all_to_all_any_o(
                ctx.ulysses_pg,
                tensor,
                seq_lens=list(ctx.uaa_seq_lens),
                local_seq_len=ctx.uaa_local_seq_len,
                orig_head_cnt=ctx.orig_head_cnt,
                use_sync=ctx.use_sync,
            )
        if ctx.use_packed_qkv:
            return packed_output_all_to_all(ctx.ulysses_pg, tensor, ctx.use_sync)
        if _a2a_permute_enabled(
            self._ulysses_a2a_permute,
            ctx.scatter_idx,
            ctx.gather_idx,
            dist.get_world_size(ctx.ulysses_pg),
        ):
            from vllm_omni.diffusion.distributed.a2a_permute import ulysses_o_rev

            output = ulysses_o_rev(
                tensor,
                ctx.ulysses_pg.group_name,
                dist.get_world_size(ctx.ulysses_pg),
            )
            if ctx.use_sync:
                current_omni_platform.synchronize()
            return output
        return SeqAllToAll4D.apply(ctx.ulysses_pg, tensor, ctx.gather_idx, ctx.scatter_idx, ctx.use_sync)

    def post_attention(self, attn_output: torch.Tensor, ctx: ParallelAttentionContext | None) -> torch.Tensor:
        assert isinstance(ctx, _UlyssesCtx), f"Unexpected ctx type: {type(ctx)!r}"

        if ctx.joint_len > 0:
            joint_len = ctx.joint_len

            if ctx.joint_strategy == "front":
                output_joint = attn_output[:, :joint_len]
                output_img = attn_output[:, joint_len:]
            else:
                output_img = attn_output[:, :-joint_len]
                output_joint = attn_output[:, -joint_len:]

            # 1. Process Image part: Standard Ulysses Reverse (AllToAll)
            # (bs, seq_len, head_cnt/P, head_size) -> (bs, seq_len/P, head_cnt, head_size)
            output_img = self._reverse_seq_all_to_all(output_img, ctx)

            if ctx.joint_sharded:
                # 2. Sequence-sharded joint part: the same reverse exchange brings the joint
                # rows this rank owns back to (B, JointLen/P, H, D).
                if 0 < ctx.joint_valid_len < ctx.joint_padded_len:
                    # Restore the equal chunk length the reverse exchange expects; the trailing
                    # padding rows are handed back to their owner, which never reads them.
                    output_joint = F.pad(
                        output_joint, (0, 0, 0, 0, 0, ctx.joint_padded_len - ctx.joint_valid_len)
                    ).contiguous()
                output_joint = self._reverse_seq_all_to_all(output_joint.contiguous(), ctx)
            else:
                # 2. Process replicated joint part: AllGather on Heads
                # Input: (B, JointLen, H/P, D). Output: (B, JointLen, H, D).
                # AllGather along dim 2.
                # Ensure tensor is contiguous for all_gather (slicing may create non-contiguous views)
                output_joint = output_joint.contiguous()
                gathered_joint = [torch.zeros_like(output_joint) for _ in range(dist.get_world_size(ctx.ulysses_pg))]
                dist.all_gather(gathered_joint, output_joint, group=ctx.ulysses_pg)
                output_joint = torch.cat(gathered_joint, dim=2)
                if ctx.use_uaa and ctx.joint_orig_head_cnt > 0 and output_joint.shape[2] != ctx.joint_orig_head_cnt:
                    output_joint = output_joint[:, :, : ctx.joint_orig_head_cnt, :].contiguous()

            # 3. Recombine
            if ctx.joint_strategy == "front":
                return torch.cat([output_joint, output_img], dim=1)
            else:
                return torch.cat([output_img, output_joint], dim=1)

        # Standard Ulysses Reverse
        from vllm_omni.diffusion.h3_usp4 import ACTIVE

        state = ACTIVE.get()
        if state is not None and state.weight is not None:
            from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import try_fused_output

            result = try_fused_output(attn_output, ctx.ulysses_pg, state)
            if result is not None:
                state.fused = True
                return result
        return self._reverse_seq_all_to_all(attn_output, ctx)
